import os
import json
import time
import html
from datetime import datetime, timezone, timedelta
import requests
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


# 2. Structured LLM Output Schema
class AssetAssessment(BaseModel):
    is_viable_opportunity: bool = Field(
        description="True if the company holds transferable commercial value (IP, brand, customer contracts, stock, plant/machinery, or going-concern value) rather than a dormant/zero-asset shell."
    )
    deal_type: str = Field(
        description="Classify as 'Pre-Pack / Going Concern', 'Early Rescue / Director Approach', 'Accelerated M&A', 'IP & Customer Book', 'Tangible Assets / Stock', or 'Liquidation / Shell'."
    )
    sector: str = Field(
        description="Clean 2-3 word industry label based on SIC codes and company name (e.g., Telecoms & MSP, SaaS & IT, Manufacturing, Logistics, Hospitality, Construction, E-Commerce)."
    )
    asset_classes: list[str] = Field(
        description="List 1-4 likely distressed assets (e.g., Customer Book, Brand & IP, Plant & Machinery, Inventory, Property Lease)."
    )
    fit_score: int = Field(
        description="Score from 1 to 10 based on commercial value, company age, and recoverability."
    )
    asset_summary: str = Field(
        description="Concise 2-sentence summary of what the business does, its insolvency status, and key recoverable assets."
    )
    administrator_firm: str = Field(
        description="Appointed Administrator/Liquidator firm or practitioner details extracted from the filing history or insolvency record."
    )
    draft_eoi_email: str = Field(
        description="Short, urgent Expression of Interest email to the Administrator/Liquidator requesting the NDA and Information Memorandum."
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


def fetch_distressed_companies() -> list[dict]:
    """
    Queries the official Companies House Advanced Search API directly for:
    1. Companies in Administration (highest priority going-concern / pre-pack deals)
    2. Companies in Liquidation (asset & IP carve-outs)
    """
    combined = []
    seen_numbers = set()

    queries = [
        {"tier": "admin", "label": "Administration", "status": "administration", "priority_rank": 3, "size": 40},
        {"tier": "general", "label": "Liquidation", "status": "liquidation", "priority_rank": 2, "size": 40},
    ]

    for q in queries:
        url = "https://api.company-information.service.gov.uk/advanced-search/companies"
        params = {
            "company_status": q["status"],
            "size": q["size"],
        }
        resp = requests.get(url, auth=(CH_API_KEY, ""), params=params, timeout=20)
        print(f"[Companies House {q['label']}] HTTP {resp.status_code}")
        if resp.status_code != 200:
            print(f"CH API Error: {resp.text[:300]}")
            continue

        items = resp.json().get("items", [])
        print(f"Fetched {len(items)} companies in {q['label']}.")

        for item in items:
            co_num = item.get("company_number")
            if not co_num or co_num in seen_numbers:
                continue
            seen_numbers.add(co_num)
            combined.append(
                {
                    "search_item": item,
                    "company_number": co_num,
                    "tier": q["tier"],
                    "feed_label": q["label"],
                    "priority_rank": q["priority_rank"],
                }
            )

    return combined


def get_company_full_context(company_number: str) -> tuple[dict, list[dict]]:
    base = f"https://api.company-information.service.gov.uk/company/{company_number}"
    profile_resp = requests.get(base, auth=(CH_API_KEY, ""), timeout=15)
    profile = profile_resp.json() if profile_resp.status_code == 200 else {}

    filings_resp = requests.get(
        f"{base}/filing-history",
        auth=(CH_API_KEY, ""),
        params={"category": "insolvency", "items_per_page": 5},
        timeout=15,
    )
    filings = filings_resp.json().get("items", []) if filings_resp.status_code == 200 else []
    return profile, filings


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


def evaluate_target(ch_profile: dict, filings: list[dict], tier: str) -> AssetAssessment:
    filings_summary = [
        {
            "date": f.get("date"),
            "type": f.get("type"),
            "description": f.get("description"),
            "description_values": f.get("description_values"),
        }
        for f in filings
    ]

    tier_context = (
        "PRIORITY TARGET: Company is in formal Administration. Prioritize going-concern, pre-pack, and accelerated M&A value.\n"
        if tier == "admin"
        else "LIQUIDATION TARGET: Company is in Liquidation. Assess transferable IP, brand, customer contracts, or plant/machinery versus an empty shell.\n"
    )

    prompt = (
        "Analyze this UK company's Companies House profile and insolvency filing history for distressed M&A or asset acquisition potential across ANY UK industry.\n"
        f"{tier_context}"
        "Use the SIC codes, company age (date_of_creation), last filed accounts type (full/medium/small vs dormant/micro), and insolvency filings to assess commercial value.\n\n"
        f"COMPANIES HOUSE PROFILE:\n{json.dumps(ch_profile)}\n\n"
        f"INSOLVENCY FILINGS:\n{json.dumps(filings_summary)}"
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
    alerts.sort(key=lambda x: (x.get("priority_rank", 1), x.get("score", 0)), reverse=True)

    html_cards = []
    for item in alerts:
        tags = ", ".join(item.get("asset_classes", []))
        tier = item.get("tier", "general")
        badge = (
            '<span style="background-color: #7e22ce; color: #ffffff; padding: 2px 8px; border-radius: 4px; font-size: 11px; font-weight: bold; margin-right: 6px;">ADMINISTRATION</span>'
            if tier == "admin"
            else ""
        )
        border_color = "#9333ea" if tier == "admin" else "#e2e8f0"

        card = (
            f'<div style="border: 2px solid {border_color}; border-radius: 8px; padding: 16px; margin-bottom: 20px; font-family: Arial, sans-serif;">'
            f'<div style="margin-bottom: 6px;">{badge}<span style="font-size: 12px; color: #64748b; font-weight: bold;">{html.escape(item.get("deal_type", ""))}</span></div>'
            f'<h2 style="margin: 0 0 6px 0; color: #0f172a;">🚨 {html.escape(item["company_name"])} ({html.escape(item["company_number"])}) — Score: {item["score"]}/10</h2>'
            f'<p style="margin: 0 0 6px 0; font-size: 13px; color: #2563eb;"><strong>Sector:</strong> {html.escape(item["sector"])} &nbsp;|&nbsp; <strong>Assets:</strong> {html.escape(tags)}</p>'
            f'<p style="margin: 0 0 10px 0; font-size: 12px; color: #475569;"><strong>Status:</strong> {html.escape(item["ch_status"])} &bull; <strong>Inc:</strong> {html.escape(item["incorporated"])} &bull; <strong>Loc:</strong> {html.escape(item["location"])} &bull; <strong>Last Accounts:</strong> {html.escape(item["last_accounts"])}</p>'
            f'<p style="margin: 4px 0;"><strong>Summary:</strong> {html.escape(item["summary"])}</p>'
            f'<p style="margin: 4px 0;"><strong>Administrator / Liquidator:</strong> {html.escape(item["administrator"])}</p>'
            f'<p style="margin: 4px 0 12px 0;"><a href="{html.escape(item["link"])}" style="color: #2563eb;">View Companies House Filing History →</a></p>'
            '<div style="background-color: #f8fafc; border-left: 4px solid #3b82f6; padding: 12px; white-space: pre-wrap; font-size: 13px; color: #334155;">'
            f'<strong>Draft Expression of Interest (Ready to Forward):</strong><br><br>{html.escape(item["draft_eoi"])}'
            '</div>'
            '</div>'
        )
        html_cards.append(card)

    html_body = (
        '<div style="max-width: 700px; margin: 0 auto; font-family: Arial, sans-serif; color: #1e293b;">'
        '<h1 style="border-bottom: 2px solid #0f172a; padding-bottom: 8px;">Daily Distressed Asset Briefing</h1>'
        f'<p style="color: #64748b;">Found {len(alerts)} actionable target(s) today.</p>'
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
    seen = set(load_json(STATE_FILE, []))
    dashboard_records = load_json(DASHBOARD_DATA_FILE, [])
    batch = fetch_distressed_companies()
    email_alerts = []
    today_str = datetime.now(timezone.utc).strftime("%Y-%m-%d")

    print(f"Total unique distressed companies queued: {len(batch)}. Already seen: {len(seen)}")

    # Cap at 35 new evaluations per run so workflow completes in ~90 seconds
    evaluated_count = 0
    for item in batch:
        if evaluated_count >= 35:
            break

        company_number = item["company_number"]
        tier = item["tier"]
        record_key = f"{company_number}_{tier}"

        if record_key in seen:
            continue

        seen.add(record_key)
        ch_profile, filings = get_company_full_context(company_number)
        if not ch_profile:
            continue

        company_name = ch_profile.get("company_name", "Unknown Entity")
        ch_meta = format_ch_metadata(ch_profile)
        filing_date = filings[0].get("date", today_str) if filings else today_str

        print(f"Evaluating [{item['feed_label']}] {company_name} ({company_number})...")
        assessment = evaluate_target(ch_profile, filings, tier)
        evaluated_count += 1

        ch_link = f"https://find-and-update.company-information.service.gov.uk/company/{company_number}/filing-history"

        record = {
            "id": record_key,
            "date": filing_date,
            "tier": tier,
            "priority_rank": item["priority_rank"],
            "is_priority_admin": tier == "admin",
            "feed_label": item["feed_label"],
            "deal_type": assessment.deal_type,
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
            "link": ch_link,
            "draft_eoi": assessment.draft_eoi_email,
        }

        dashboard_records = [r for r in dashboard_records if r.get("id") != record_key]
        dashboard_records.insert(0, record)

        threshold = 6 if tier == "admin" else 7
        if assessment.is_viable_opportunity and assessment.fit_score >= threshold:
            email_alerts.append(record)

        time.sleep(1.5)

    if email_alerts:
        print(f"Sending email briefing for {len(email_alerts)} target(s)...")
        send_email_briefing(email_alerts)
        print("Email sent successfully.")

    dashboard_records.sort(
        key=lambda r: (r.get("date", ""), r.get("priority_rank", 1), r.get("score", 0)),
        reverse=True,
    )
    print(f"Total dashboard records saved: {len(dashboard_records)}")
    save_json(DASHBOARD_DATA_FILE, dashboard_records[:500])
    save_json(STATE_FILE, list(seen)[-5000:])


if __name__ == "__main__":
    run()
