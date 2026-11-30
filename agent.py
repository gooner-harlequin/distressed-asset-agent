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
            badge = '<span style="background-color: #7e22ce; color: #ffffff; padding: 2px 8px; border-radius: 4px; font-size: 11px; font-weight: bold; margin-
