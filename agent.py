import os
import json
import re
import time
import html
from datetime import datetime, timezone
import requests
import feedparser
from pydantic import BaseModel, Field
from google import genai
from google.genai import types
from google.genai.errors import ServerError, ClientError

# 1. Configuration & Secrets
CH_API_KEY = os.environ["COMPANIES_HOUSE_API_KEY"]
GEMINI_API_KEY = os.environ["GEMINI_API_KEY"]
RESEND_API_KEY = os.environ["RESEND_API_KEY"]
ALERT_EMAIL = os.environ["ALERT_EMAIL"]

STATE_FILE = "state/seen_notices.json"
DASHBOARD_DATA_FILE = "docs/assets.json"
MODELS_TO_TRY = ["gemini-3.8-flash", "gemini-3.7-flash", "gemini-3.6-flash"]

client = genai.Client(api_key=GEMINI_API_KEY)


# 2. Structured LLM Output Schema (Sector-Agnostic)
class AssetAssessment(BaseModel):
    is_viable_opportunity: bool = Field(
        description="True if the company likely holds transferable commercial value (IP, brand, customer contracts, stock, plant/machinery, property, or going-concern value) rather than an empty shell."
    )
    sector: str = Field(
        description="Clean 2-3 word industry label (e.g., Manufacturing, SaaS & IT, Logistics, Hospitality, Construction, E-Commerce)."
    )
    asset_classes: list[str] = Field(
        description="List 1-4 likely distressed assets (e.g., Customer Book, Brand & IP, Plant & Machinery, Inventory, Property Lease)."
    )
    fit_score: int = Field(
        description="Score from 1 to 10 based on commercial/M&A/asset acquisition attractiveness."
    )
    asset_summary: str = Field(
        description="Concise 2-sentence summary of what the business does, the insolvency event, and the key recoverable assets."
    )
    administrator_firm: str = Field(
        description="Name of Insolvency Practitioner firm and contact email/phone if present in the notice."
    )
    draft_eoi_email: str = Field(
        description="Short, sharp Expression of Interest email requesting the NDA and Information Memorandum."
    )


def load_json(path: str, default):
    if os.path.exists(path):
        with open(path, "r") as f:
            return json.load(f)
    return default


def save_json(path: str, data):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(data, f, indent=2)


def fetch_gazette_notices(page_size: int = 50):
    # Official Gazette Corporate Insolvency feed expanded to 50 notices per run
    feed_url = f"https://www.thegazette.co.uk/insolvency/notice/data.feed?categorycode=G405010002&results-page-size={page_size}"
    return feedparser.parse(feed_url).entries


def normalize_company_number(raw_num: str) -> str:
    raw_num = raw_num.strip().upper()
    if raw_num.isdigit():
        return raw_num.zfill(8)
    return raw_num


def get_company_profile(company_number: str) -> dict:
    url = f"https://api.company-information.service.gov.uk/company/{company_number}"
    resp = requests.get(url, auth=(CH_API_KEY, ""))
    return resp.json() if resp.status_code == 200 else {}


def format_ch_metadata(ch_profile: dict) -> dict:
    status = ch_profile.get("company_status", "unknown").replace("-", " ").title()
    incorporated = ch_profile.get("date_of_creation", "Unknown")
    address = ch_profile.get("registered_office_address", {})
    locality = address.get("locality") or address.get("region") or address.get("postal_code") or "UK"

    last_accounts = ch_profile.get("accounts", {}).get("last_accounts", {})
    acc_date = last_accounts.get("period_end_on") or last_accounts.get("made_up_to") or "None filed"
    acc_type = (last_accounts.get("type") or "").replace("-", " ")

    accounts_summary = f"{acc_date} ({acc_type})" if acc_type and acc_date != "None filed" else acc_date

    return {
        "status": status,
        "incorporated": incorporated,
        "location": locality,
        "last_accounts": accounts_summary,
    }


def evaluate_target(notice_text: str, ch_data: dict) -> AssetAssessment:
    prompt = (
        "Analyze this UK insolvency notice and Companies House profile for distressed M&A or asset acquisition potential across ANY UK industry.\n"
        "Factor in company age (incorporation date), last filed accounts type (e.g., full/medium/small vs dormant/micro), and notice type.\n"
        "Evaluate whether there are valuable recoverable assets (customer contracts, intellectual property, software, brand equity, plant & machinery, stock, or going-concern operations) versus a dormant/zero-asset shell.\n\n"
        f"NOTICE TEXT:\n{notice_text}\n\n"
        f"COMPANIES HOUSE DATA:\n{json.dumps(ch_data)}"
    )

    last_error = None
    for model_name in MODELS_TO_TRY:
        for _ in range(2):
            try:
                response = client.models.generate_content(
                    model=model_name,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        response_mime_type="application/json",
                        response_schema=AssetAssessment,
                        thinking_config=types.ThinkingConfig(thinking_level="low"),
                    ),
                )
                return AssetAssessment.model_validate_json(response.text)
            except (ServerError, ClientError) as e:
                last_error = e
                print(f"Model {model_name} busy/unavailable ({e}), retrying/falling back...")
                time.sleep(3)

    raise last_error


def send_email_briefing(alerts: list[dict]):
    html_cards = []
    for item in alerts:
        tags = ", ".join(item.get("asset_classes", []))
        card = (
            '<div style="border: 1px solid #e2e8f0; border-radius: 8px; padding: 16px; margin-bottom: 20px; font-family: Arial, sans-serif;">'
            f'<h2 style="margin: 0 0 6px 0; color: #0f172a;">🚨 {html.escape(item["company_name"])} ({html.escape(item["company_number"])}) — Score: {item["score"]}/10</h2>'
            f'<p style="margin: 0 0 6px 0; font-size: 13px; color: #2563eb;"><strong>Sector:</strong> {html.escape(item["sector"])} &nbsp;|&nbsp; <strong>Assets:</strong> {html.escape(tags)}</p>'
            f'<p style="margin: 0 0 10px 0; font-size: 12px; color: #475569;"><strong>Status:</strong> {html.escape(item["ch_status"])} &bull; <strong>Inc:</strong> {html.escape(item["incorporated"])} &bull; <strong>Loc:</strong> {html.escape(item["location"])} &bull; <strong>Last Accounts:</strong> {html.escape(item["last_accounts"])}</p>'
            f'<p style="margin: 4px 0;"><strong>Summary:</strong> {html.escape(item["summary"])}</p>'
            f'<p style="margin: 4px 0;"><strong>Administrator:</strong> {html.escape(item["administrator"])}</p>'
            f'<p style="margin: 4px 0 12px 0;"><a href="{html.escape(item["link"])}" style="color: #2563eb;">View Official Gazette Notice →</a></p>'
            '<div style="background-color: #f8fafc; border-left: 4px solid #3b82f6; padding: 12px; white-space: pre-wrap; font-size: 13px; color: #334155;">'
            f'<strong>Draft Expression of Interest (Ready to Forward):</strong><br><br>{html.escape(item["draft_eoi"])}'
            '</div>'
            '</div>'
        )
        html_cards.append(card)

    html_body = (
        '<div style="max-width: 700px; margin: 0 auto; font-family: Arial, sans-serif; color: #1e293b;">'
        '<h1 style="border-bottom: 2px solid #0f172a; padding-bottom: 8px;">Daily Distressed Asset Briefing</h1>'
        f'<p style="color: #64748b;">Found {len(alerts)} high-priority target(s) across all UK sectors today.</p>'
        f'{"".join(html_cards)}'
        '</div>'
    )

    resp = requests.post(
        "https://api.resend.com/emails",
        headers={
            "Authorization": f"Bearer {RESEND_API_KEY}",
            "Content-Type": "application/json",
        },
        json={
            "from": "onboarding@resend.dev",
            "to": [ALERT_EMAIL],
            "subject": f"🚨 Distressed Asset Briefing ({len(alerts)} Target{'s' if len(alerts) > 1 else ''})",
            "html": html_body,
        },
    )
    resp.raise_for_status()


def run():
    test_mode = os.environ.get("TEST_MODE", "false").lower() == "true"
    seen = set(load_json(STATE_FILE, []))
    dashboard_records = load_json(DASHBOARD_DATA_FILE, [])
    entries = fetch_gazette_notices(page_size=50)
    email_alerts = []
    today_str = datetime.now(timezone.utc).strftime("%Y-%m-%d")

    print(f"Fetched {len(entries)} notices from The Gazette. Test mode: {test_mode}")

    for entry in entries:
        notice_id = entry.get("id", entry.get("link"))
        if not test_mode and notice_id in seen:
            continue

        if not test_mode:
            seen.add(notice_id)

        summary_text = f"{entry.get('title', '')}\n{entry.get('summary', '')}"

        # Extract UK Company Number (6-8 digits or 2-letter prefix + 6 digits)
        match = re.search(r"\b([0-9]{6,8}|[A-Z]{2}[0-9]{6})\b", summary_text)
        if not match:
            continue

        company_number = normalize_company_number(match.group(1))
        ch_profile = get_company_profile(company_number)
        company_name = ch_profile.get("company_name", "Unknown Entity")
        ch_meta = format_ch_metadata(ch_profile)

        print(f"Evaluating {company_name} ({company_number})...")
        assessment = evaluate_target(summary_text, ch_profile)

        record = {
            "id": notice_id,
            "date": today_str,
            "company_name": company_name,
            "company_number": company_number,
            "ch_status": ch_meta["status"],
            "incorporated": ch_meta["incorporated"],
            "location": ch_meta["location"],
            "last_accounts": ch_meta["last_accounts"],
            "sector": assessment.sector,
            "asset_classes": assessment.asset_classes,
            "score": assessment.fit_score,
            "viable": assessment.is_viable_opportunity,
            "summary": assessment.asset_summary,
            "administrator": assessment.administrator_firm,
            "link": entry.get("link", ""),
            "draft_eoi": assessment.draft_eoi_email,
        }

        # Add to dashboard feed if viable (or in test mode)
        if test_mode or assessment.is_viable_opportunity:
            dashboard_records = [r for r in dashboard_records if r.get("id") != notice_id]
            dashboard_records.insert(0, record)

        # Send email alert for top-scoring deals (or force 1 in test mode)
        if test_mode or (assessment.is_viable_opportunity and assessment.fit_score >= 7):
            email_alerts.append(record)
            if test_mode:
                break

        # Brief pause to stay well inside free-tier RPM limits across 50 notices
        time.sleep(1.5)

    if email_alerts:
        print(f"Sending email briefing for {len(email_alerts)} target(s)...")
        send_email_briefing(email_alerts)
        print("Email sent successfully.")

    # Keep the latest 500 assets in the dashboard feed
    save_json(DASHBOARD_DATA_FILE, dashboard_records[:500])

    if not test_mode:
        save_json(STATE_FILE, list(seen)[-5000:])


if __name__ == "__main__":
    run()
