import os
import json
import re
import html
import requests
import feedparser
from pydantic import BaseModel, Field
from google import genai
from google.genai import types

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
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=AssetAssessment,
        ),
    )
    return AssetAssessment.model_validate_json(response.text)


def send_email_briefing(alerts: list[dict]):
    html_cards = []
    for item in alerts:
        html_cards.append(
            f"""
            <div style="border: 1px solid #e2e8f0; border-radius: 8px; padding: 16px; margin-bottom: 20px; font-family: Arial, sans-serif;">
                <h2 style="margin: 0 0 8px 0; color: #0f172a;">
                    🚨 {html.escape(item['company_name'])} ({html.escape(item['company_number'])}) — Score: {item['score']}/10
                </h2>
                <p style="margin: 4px 0;"><strong>Summary:</strong> {html.escape(item['summary'])}</p>
                <p style="margin: 4px 0;"><strong>Administrator:</strong> {html.escape(item['administrator'])}</p>
                <p style="margin: 4px 0 12px 0;">
                    <a href="{html.escape(item['link'])}" style="color: #2563eb;">View Official Gazette Notice →</a>
                </p>
                <div style="background-color: #f8fafc; border-left: 4px solid #3b82f6; padding: 12px; white-space: pre-wrap; font-size: 13px
