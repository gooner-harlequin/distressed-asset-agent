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

# 3-Tier Gazette Insolvency Feeds (Ordered by priority)
GAZETTE_FEEDS = [
    {
        "tier": "admin",
        "name": "Administration Appointment",
        "url": "https://www.thegazette.co.uk/insolvency/notice/data.feed?categorycode=G405010101&results-page-size=50",
        "priority_rank": 3,
    },
    {
        "tier": "petition",
        "name": "Winding-Up Petition",
        "url": "https://www.thegazette.co.uk/insolvency/notice/data.feed?categorycode=G405010301&results-page-size=50",
        "priority_rank": 2,
    },
    {
        "tier": "general",
        "name": "General Corporate Insolvency",
        "url": "https://www.thegazette.co.uk/insolvency/notice/data.feed?categorycode=G405010002&results-page-size=50",
        "priority_rank": 1,
    },
]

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
        description="Clean 2-3 word industry label (e.g., Telecoms & MSP, SaaS & IT, Manufacturing, Logistics, Hospitality, Construction, E-Commerce)."
    )
    asset_classes: list[str] = Field(
        description="List 1-4 likely distressed assets (e.g., Customer Book, Brand & IP, Plant & Machinery, Inventory, Property Lease)."
    )
    fit_score: int = Field(
        description="Score from 1 to 10 based on commercial value and recoverability."
    )
    asset_summary: str = Field(
        description="Concise 2-sentence summary of what the business does, the petitioning creditor or insolvency event, and key recoverable assets."
    )
    administrator_firm: str = Field(
        description="For Administrations/Liquidations: Insolvency Practitioner firm & contact. For Winding-Up Petitions: Petitioner name, petitioner's solicitors, and court hearing date if listed."
    )
    draft_eoi_email: str = Field(
        description="For Administrations: urgent EOI to the IP requesting NDA/IM. For Winding-Up Petitions: discreet, constructive principal-to-director outreach offering rapid rescue capital or accelerated trade acquisition ahead of the court hearing."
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


def fetch_all_gazette_notices() -> list[dict]:
    combined = []
    seen_in_batch = set()
    headers = {"User-Agent": "Mozilla/5.0 (compatible; DistressedAssetRadar/1.0)"}

    for feed_cfg in GAZETTE_FEEDS:
        resp = requests.get(feed_cfg["url"], headers=headers, timeout=20)
        entries = feedparser.parse(resp.content).entries
        print(f"Fetched {len(entries)} entries from {feed_cfg['name']} feed.")
        for entry in entries:
            notice_id = entry.get("id", entry.get("link"))
            if notice_id in seen_in_batch:
                continue
            seen_in_batch.add(notice_id)
            combined.append(
                {
                    "entry": entry,
                    "notice_id": notice_id,
                    "tier": feed_cfg["tier"],
                    "feed_label": feed_cfg["name"],
                    "priority_rank": feed_cfg["priority_rank"],
                }
            )
    return combined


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


def evaluate_target(notice_text: str, ch_data: dict, tier: str) -> AssetAssessment:
    if tier == "admin":
        tier_context = (
            "NOTICE TIER: Formal Appointment of Administrators. Prioritize going-concern, pre-pack, and accelerated M&A value. Draft an urgent EOI to the appointed Administrator requesting the NDA and IM.\n"
        )
    elif tier == "petition":
        tier_context = (
            "NOTICE TIER: Winding-Up Petition (Early Warning — 2 to 6 weeks pre-administration). Note the petitioning creditor (e.g., HMRC vs trade creditor) and hearing date. Because no administrator is appointed yet, draft a discreet, constructive direct outreach message to the company's Directors offering rapid turnaround support or an accelerated solvent/pre-insolvency acquisition ahead of the court hearing.\n"
        )
    else:
        tier_context = (
            "NOTICE TIER: General Corporate Insolvency (likely CVL or liquidation). Check carefully whether transferable IP, customer contracts, or plant/machinery remain.\n"
        )

    prompt = (
        "Analyze this UK insolvency notice and Companies House profile for distressed M&A or asset acquisition potential across ANY UK industry.\n"
        f"{tier_context}"
        "Factor in company age (incorporation date), last filed accounts type (full/medium/small vs dormant/micro), and SIC codes.\n\n"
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
    alerts.sort(key=lambda x: (x.get("priority_rank", 1), x.get("score", 0)), reverse=True)

    html_cards = []
    for item in alerts:
        tags = ", ".join(item.get("asset_classes", []))
        tier = item.get("tier", "general")

        if tier == "admin":
            badge = '<span style="background-color: #7e22ce; color: #ffffff; padding: 2px 8px; border-radius: 4px; font-size: 11px; font-weight: bold; margin-right: 6px;">ADMIN APPOINTMENT</span>'
            border_color = "#9333ea"
            draft_label = "Draft EOI to Administrator (Ready to Forward):"
        elif tier == "petition":
            badge = '<span style="background-color: #d97706; color: #ffffff; padding: 2px 8px; border-radius: 4px; font-size: 11px; font-weight: bold; margin-right: 6px;">EARLY WARNING: WINDING-UP PETITION</span>'
            border_color = "#f59e0b"
            draft_label = "Draft Direct Outreach to Directors (Pre-Hearing):"
        else:
            badge = ""
            border_color = "#e2e8f0"
            draft_label = "Draft Expression of Interest:"

        card = (
            f'<div style="border: 2px solid {border_color}; border-radius: 8px; padding: 16px; margin-bottom: 20px; font-family: Arial, sans-serif;">'
            f'<div style="margin-bottom: 6px;">{badge}<span style="font-size: 12px; color: #64748b; font-weight: bold;">{html.escape(item.get("deal_type", ""))}</span></div>'
            f'<h2 style="margin: 0 0 6px 0; color: #0f172a;">🚨 {html.escape(item["company_name"])} ({html.escape(item["company_number"])}) — Score: {item["score"]}/10</h2>'
            f'<p style="margin: 0 0 6px 0; font-size: 13px; color: #2563eb;"><strong>Sector:</strong> {html.escape(item["sector"])} &nbsp;|&nbsp; <strong>Assets:</strong> {html.escape(tags)}</p>'
            f'<p style="margin: 0 0 10px 0; font-size: 12px; color: #475569;"><strong>Status:</strong> {html.escape(item["ch_status"])} &bull; <strong>Inc:</strong> {html.escape(item["incorporated"])} &bull; <strong>Loc:</strong> {html.escape(item["location"])} &bull; <strong>Last Accounts:</strong> {html.escape(item["last_accounts"])}</p>'
            f'<p style="margin: 4px 0;"><strong>Summary:</strong> {html.escape(item["summary"])}</p>'
            f'<p style="margin: 4px 0;"><strong>IP / Petitioner Details:</strong> {html.escape(item["administrator"])}</p>'
            f'<p style="margin: 4px 0 12px 0;"><a href="{html.escape(item["link"])}" style="color: #2563eb;">View Official Gazette Notice →</a></p>'
            '<div style="background-color: #f8fafc; border-left: 4px solid #3b82f6; padding: 12px; white-space: pre-wrap; font-size: 13px; color: #334155;">'
            f'<strong>{draft_label}</strong><br><br>{html.escape(item["draft_eoi"])}'
            '</div>'
            '</div>'
        )
        html_cards.append(card)

    html_body = (
        '<div style="max-width: 700px; margin: 0 auto; font-family: Arial, sans-serif; color: #1e293b;">'
        '<h1 style="border-bottom: 2px solid #0f172a; padding-bottom: 8px;">Daily Distressed Asset Briefing</h1>'
        f'<p style="color: #64748b;">Found {len(alerts)} actionable target(s) across Administrations, Winding-Up Petitions, and General Insolvencies.</p>'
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
    batch = fetch_all_gazette_notices()
    email_alerts = []
    today_str = datetime.now(timezone.utc).strftime("%Y-%m-%d")

    print(f"Total unique notices queued: {len(batch)}. Test mode: {test_mode}")

    for item in batch:
        entry = item["entry"]
        notice_id = item["notice_id"]
        tier = item["tier"]

        if not test_mode and notice_id in seen:
            continue

        if not test_mode:
            seen.add(notice_id)

        summary_text = f"{entry.get('title', '')}\n{entry.get('summary', '')}"

        # Extract UK Company Number
        match = re.search(r"\b([0-9]{6,8}|[A-Z]{2}[0-9]{6})\b", summary_text)
        if not match:
            continue

        company_number = normalize_company_number(match.group(1))
        ch_profile = get_company_profile(company_number)
        company_name = ch_profile.get("company_name", "Unknown Entity")
        ch_meta = format_ch_metadata(ch_profile)

        print(f"Evaluating [{item['feed_label']}] {company_name} ({company_number})...")
        assessment = evaluate_target(summary_text, ch_profile, tier)

        record = {
            "id": notice_id,
            "date": today_str,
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
            "link": entry.get("link", ""),
            "draft_eoi": assessment.draft_eoi_email,
        }

        if test_mode or assessment.is_viable_opportunity:
# Save ALL evaluated notices to the dashboard so you can filter by score in the UI
        dashboard_records = [r for r in dashboard_records if r.get("id") != notice_id]
        dashboard_records.insert(0, record)

        # Alert thresholds: Admin >= 6, Winding-Up Petition >= 7, General >= 7
        threshold = 6 if tier == "admin" else 7
        if test_mode or (assessment.is_viable_opportunity and assessment.fit_score >= threshold):
            email_alerts.append(record)
            if test_mode:
                break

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

    if not test_mode:
        save_json(STATE_FILE, list(seen)[-5000:])


if __name__ == "__main__":
    run()
