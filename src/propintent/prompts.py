"""Prompts shared by every system (A–E). The same labelling rules are given to all of them."""
from __future__ import annotations

import json

from .schema import SCHEMA_TEXT

SYSTEM_PROMPT = f"""You extract structured data from UK property enquiries (WhatsApp / email style).
Return ONLY one JSON object, no prose, matching this schema:
{SCHEMA_TEXT}

Labelling rules:
- intent = the main action. If several apply, pick the first in this order:
  cancel_viewing > make_offer > book_viewing > request_callback > ask_question > general_enquiry.
- listing_type: "rent" if renting / letting / pcm / per month; "sale" if buying / offer / purchase price; else "unknown".
- Budgets are plain integers in pounds ("1.2k" -> 1200, "400k" -> 400000).
  "between A and B" -> budget_min A, budget_max B. "under/up to/max/around/about X" or just "X" -> budget_max X only.
  "at least / from X" -> budget_min X only. An offer amount -> budget_min = budget_max = amount.
  budget_period: "month" for rent per month (weekly rents are converted: pw x 52 / 12, rounded), "total" for purchase prices; null if no budget.
- location: the area / town / postcode exactly as named (canonical capitalisation), else null.
- bedrooms_min: minimum bedrooms; "studio" -> 0.
- move_in_date: resolve relative dates against the "Today" line. "next <weekday>" = that weekday in the following week
  (Mon-Sun weeks); "this <weekday>" = that weekday in the current week; "in N weeks" = today + 7N days;
  "beginning/start of <month>" = the 1st; "end of <month>" = last day; dd/mm dates are UK format. Vague ("asap", "soon") -> null.
- pets: true if they have/bring a pet, false if they say no pets, else null.
- viewing_windows: each requested viewing slot. day null if no specific day; time_of_day "any" if not stated.
  "weekend" -> Saturday and Sunday. A viewing that is being cancelled is NOT a viewing window.
- questions: every question the sender asks, copied verbatim from the message (keep their wording, end with "?").
- Missing information -> null (or [] for lists). Never invent values.
"""


def user_message(text: str, today: str, weekday: str) -> str:
    return f"Today: {today} ({weekday})\nMessage:\n{text}"


def build_messages(text: str, today: str, weekday: str, shots: list[dict] | None = None) -> list[dict]:
    """Chat messages for inference. `shots` are dataset rows used as few-shot examples."""
    msgs = [{"role": "system", "content": SYSTEM_PROMPT}]
    for s in shots or []:
        msgs.append({"role": "user", "content": user_message(s["text"], s["today"], s["weekday"])})
        msgs.append({"role": "assistant", "content": json.dumps(s["label"], ensure_ascii=False)})
    msgs.append({"role": "user", "content": user_message(text, today, weekday)})
    return msgs
