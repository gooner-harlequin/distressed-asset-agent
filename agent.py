import os
import json
import re
import requests
import feedparser
from pydantic import BaseModel, Field
from google import genai

# 1. Configuration & Secrets
CH_API_KEY = os.environ["COMPANIES_HOUSE_API_KEY"]
GEMINI_API_KEY = os.environ["GEMINI_API_KEY"]
WEBHOOK_URL = os.environ["SLACK_WEBHOOK_URL"]
STATE_FILE = "state/seen_notices.json"

# Target SIC codes (Example: Telecoms, IT Consultancy, Software, Managed Services)
TARGET_SIC_PREFIXES = ("61", "62", "63")

client = genai.Client(api_key=GEMINI_API_KEY)

# 2. Structured LLM Output Schema
class AssetAssessment(BaseModel):
    is_relevant: bool = Field(description="True if B2B tech, telecoms, MSP, or high-value recurring asset")
    fit_score: int = Field(description="Score from 1 to 10 based on commercial/M&A potential")
    asset_summary: str = Field(description="Concise summary of business model and distressed event")
    administrator_firm: str = Field(description="Name of Insolvency Practitioner firm and contact email if present")
    draft_eoi_email: str = Field(description="Short, sharp Expression of Interest email requesting NDA and IM")

def load_seen() -> set:
    if os.path.exists(STATE_FILE):
        with open(STATE_FILE, "r") as f:
            return set(json.load(f))
    return set()

def save_seen(seen_ids: set):
    with open(STATE_FILE, "w") as f:
        json.dump(list(seen_ids)[-5000:], f, indent=2)

def fetch_gazette_notices():
    # Official Gazette Corporate Insolvency RSS feed (Administrations & Liquidations)
    feed_url = "https://www.thegazette.co.uk/insolvency/notice/data.feed?categorycode=G405010002"
    return feedparser.parse(feed_url).entries

def get_company_profile(company_number: str) -> dict:
    url = f"https://api.company-information.service.gov.uk/company/{company_number}"
    resp = requests.get(url, auth=(CH_API_KEY, ""))
    return resp.json() if resp.status_code == 200 else {}

def evaluate_target(notice_text: str, ch_data: dict) -> AssetAssessment:
    prompt = f"""
    Analyze this UK insolvency notice and Companies House profile for distressed M&A / asset acquisition potential.
    Focus on B2B telecoms, IT managed services (MSPs), software/SaaS, and recurring-contract businesses.

    NOTICE TEXT:
    {notice_text}

    COMPANIES HOUSE DATA:
    {json.dumps(ch_data)}
    """
    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=prompt,
        config={
            "response_mime_type": "application/json",
            "response_schema": AssetAssessment,
        },
    )
    return AssetAssessment.model_validate_json(response.text)

def run():
    seen = load_seen()
    entries = fetch_gazette_notices()
    high_priority_alerts = []

    for entry in entries:
        notice_id = entry.get("id", entry.get("link"))
        if notice_id in seen:
            continue

        seen.add(notice_id)
        summary_text = f"{entry.get('title', '')}\n{entry.get('summary', '')}"

        # Extract 8-character UK Company Number
        match = re.search(r"\b([0-9]{8}|[A-Z]{2}[0-9]{6})\b", summary_text)
        if not match:
            continue

        company_number = match.group(1)
        ch_profile = get_company_profile(company_number)
        sic_codes = ch_profile.get("sic_codes", [])

        # Fast pre-filter on SIC codes (remove this check if you want the LLM to evaluate all sectors)
        if sic_codes and not any(code.startswith(TARGET_SIC_PREFIXES) for code in sic_codes):
            continue

        assessment = evaluate_target(summary_text, ch_profile)

        if assessment.is_relevant and assessment.fit_score >= 7:
            company_name = ch_profile.get("company_name", "Unknown Entity")
            high_priority_alerts.append(
                f"*🚨 {company_name} ({company_number}) — Score: {assessment.fit_score}/10*\n"
                f"*Summary:* {assessment.asset_summary}\n"
                f"*Administrator:* {assessment.administrator_firm}\n"
                f"*Notice Link:* {entry.get('link')}\n"
                f"```Draft EOI:\n{assessment.draft_eoi_email}```"
            )

    if high_priority_alerts:
        payload = {"text": "*Daily Distressed Asset Briefing*\n\n" + "\n\n---\n\n".join(high_priority_alerts)}
        requests.post(WEBHOOK_URL, json=payload)

    save_seen(seen)

if __name__ == "__main__":
    run()
