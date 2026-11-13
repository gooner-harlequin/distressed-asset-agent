import os
import time
from google.genai import types
from google.genai.errors import ServerError, ClientError
# Add gemini-3.8-flash first, with automatic fallback models if busy
MODELS_TO_TRY = ["gemini-3.8-flash", "gemini-3.7-flash", "gemini-3.6-flash"]
import json
import re
import html
import requests
import feedparser
from pydantic import BaseModel, Field
from google import genai

# 1. Configuration & Secrets
CH_API_KEY = os.environ["COMPANIES_HOUSE_API_KEY"]
GEMINI_API_KEY = os.environ["GEMINI_API_KEY"]
RESEND_API_KEY = os.environ["RESEND_API_KEY"]
ALERT_EMAIL = os.environ["ALERT_EMAIL"]
STATE_FILE = "state/seen_notices.json"

# Target SIC codes (Telecoms, IT Consultancy, Software, Data/Hosting)
TARGET_SIC_PREFIXES = ("61", "62", "63")

client = genai.Client(api_key=GEMINI_API_KEY)


# 2. Structured LLM Output Schema
class AssetAssessment(BaseModel):
    is_relevant: bool = Field(
        description="True if B2B tech, telecoms, MSP, or high-value recurring asset"
    )
    fit_score: int = Field(
        description="Score from 1 to 10 based on commercial/M&A potential"
    )
    asset_summary: str = Field(
        description="Concise summary of business model and distressed event"
    )
    administrator_firm: str = Field(
        description="Name of Insolvency Practitioner firm and contact email if present"
    )
    draft_eoi_email: str = Field(
        description="Short, sharp Expression of Interest email requesting NDA and IM"
    )


def load_seen() -> set:
    if os.path.exists(STATE_FILE):
        with open(STATE_FILE, "r") as f:
            return set(json.load(f))
    return set()


def save_seen(seen_ids: set):
    with open(STATE_FILE, "w") as f:
        json.dump(list(seen_ids)[-5000:], f, indent=2)


def fetch_gazette_notices():
    feed_url = "https://www.thegazette.co.uk/insolvency/notice/data.feed?categorycode=G405010002"
    return feedparser.parse(feed_url).entries


def get_company_profile(company_number: str) -> dict:
    url = f"https://api.company-information.service.gov.uk/company/{company_number}"
    resp = requests.get(url, auth=(CH_API_KEY, ""))
    return resp.json() if resp.status_code == 200 else {}


def evaluate_target(notice_text: str, ch_data: dict) -> AssetAssessment:
    prompt = (
        "Analyze this UK insolvency notice and Companies House profile for distressed M&A / asset acquisition potential.\n"
        "Focus on B2B telecoms, IT managed services (MSPs), software/SaaS, and recurring-contract businesses.\n\n"
        f"NOTICE TEXT:\n{notice_text}\n\n"
        f"COMPANIES HOUSE DATA:\n{json.dumps(ch_data)}"
    )

    last_error = None
    for model_name in MODELS_TO_TRY:
        for attempt in range(2):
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
        card = (
            '<div style="border: 1px solid #e2e8f0; border-radius: 8px; padding: 16px; margin-bottom: 20px; font-family: Arial, sans-serif;">'
            f'<h2 style="margin: 0 0 8px 0; color: #0f172a;">🚨 {html.escape(item["company_name"])} ({html.escape(item["company_number"])}) — Score: {item["score"]}/10</h2>'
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
        f'<p style="color: #64748b;">Found {len(alerts)} high-priority target(s) matching your criteria today.</p>'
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
    seen = load_seen()
    entries = fetch_gazette_notices()
    high_priority_alerts = []

    print(f"Fetched {len(entries)} notices from The Gazette. Test mode: {test_mode}")

    for entry in entries:
        notice_id = entry.get("id", entry.get("link"))
        if not test_mode and notice_id in seen:
            continue

        if not test_mode:
            seen.add(notice_id)

        summary_text = f"{entry.get('title', '')}\n{entry.get('summary', '')}"

        # Extract 8-character UK Company Number
        match = re.search(r"\b([0-9]{8}|[A-Z]{2}[0-9]{6})\b", summary_text)
        if not match:
            continue

        company_number = match.group(1)
        ch_profile = get_company_profile(company_number)
        sic_codes = ch_profile.get("sic_codes", [])

        # Skip SIC filter in test_mode so we guarantee a live test company
        if not test_mode:
            if sic_codes and not any(code.startswith(TARGET_SIC_PREFIXES) for code in sic_codes):
                continue

        print(f"Evaluating {ch_profile.get('company_name', company_number)}...")
        assessment = evaluate_target(summary_text, ch_profile)

        if test_mode or (assessment.is_relevant and assessment.fit_score >= 7):
            high_priority_alerts.append(
                {
                    "company_name": ch_profile.get("company_name", "Unknown Entity"),
                    "company_number": company_number,
                    "score": assessment.fit_score,
                    "summary": f"{'[TEST RUN] ' if test_mode else ''}{assessment.asset_summary}",
                    "administrator": assessment.administrator_firm,
                    "link": entry.get("link", ""),
                    "draft_eoi": assessment.draft_eoi_email,
                }
            )
            if test_mode:
                break

    if high_priority_alerts:
        print(f"Sending email briefing for {len(high_priority_alerts)} target(s)...")
        send_email_briefing(high_priority_alerts)
        print("Email sent successfully.")
    else:
        print("No matching targets found today.")

    if not test_mode:
        save_seen(seen)


if __name__ == "__main__":
    run()
