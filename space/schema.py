"""Pydantic v2 schema for a structured UK property enquiry."""
from __future__ import annotations

import json
import re
from datetime import date
from enum import Enum
from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class Intent(str, Enum):
    book_viewing = "book_viewing"
    ask_question = "ask_question"
    make_offer = "make_offer"
    request_callback = "request_callback"
    cancel_viewing = "cancel_viewing"
    general_enquiry = "general_enquiry"


INTENTS = [i.value for i in Intent]
DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
TIMES_OF_DAY = ["morning", "afternoon", "evening", "any"]


class ViewingWindow(BaseModel):
    model_config = ConfigDict(extra="forbid")
    day: Optional[Literal[
        "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"
    ]] = None
    time_of_day: Literal["morning", "afternoon", "evening", "any"] = "any"


class Enquiry(BaseModel):
    model_config = ConfigDict(extra="forbid")

    intent: Intent
    listing_type: Literal["sale", "rent", "unknown"] = "unknown"
    budget_min: Optional[int] = Field(default=None, ge=0)
    budget_max: Optional[int] = Field(default=None, ge=0)
    budget_period: Optional[Literal["month", "total"]] = None
    location: Optional[str] = None
    bedrooms_min: Optional[int] = Field(default=None, ge=0, le=10)
    move_in_date: Optional[date] = None
    pets: Optional[bool] = None
    viewing_windows: list[ViewingWindow] = Field(default_factory=list)
    questions: list[str] = Field(default_factory=list)

    @field_validator("location", mode="before")
    @classmethod
    def _blank_to_none(cls, v):
        if isinstance(v, str) and not v.strip():
            return None
        return v

    @model_validator(mode="after")
    def _check_budget(self):
        if self.budget_min is not None and self.budget_max is not None and self.budget_min > self.budget_max:
            raise ValueError("budget_min > budget_max")
        if self.budget_period is None and (self.budget_min is not None or self.budget_max is not None):
            raise ValueError("budget given without budget_period")
        return self

    def to_json_dict(self) -> dict:
        return json.loads(self.model_dump_json())


SCHEMA_TEXT = """{
  "intent": "book_viewing | ask_question | make_offer | request_callback | cancel_viewing | general_enquiry",
  "listing_type": "sale | rent | unknown",
  "budget_min": integer or null,
  "budget_max": integer or null,
  "budget_period": "month | total" or null,
  "location": string or null,
  "bedrooms_min": integer or null,
  "move_in_date": "YYYY-MM-DD" or null,
  "pets": true | false | null,
  "viewing_windows": [{"day": "Monday..Sunday" or null, "time_of_day": "morning | afternoon | evening | any"}],
  "questions": [string]
}"""


_FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.S)


def extract_json_text(text: str) -> str:
    """Pull the first JSON object out of a model response (handles code fences / chatter)."""
    m = _FENCE.search(text)
    if m:
        text = m.group(1)
    start = text.find("{")
    if start == -1:
        return text
    depth = 0
    in_str = False
    esc = False
    for i in range(start, len(text)):
        c = text[i]
        if in_str:
            if esc:
                esc = False
            elif c == "\\":
                esc = True
            elif c == '"':
                in_str = False
        elif c == '"':
            in_str = True
        elif c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                return text[start : i + 1]
    return text[start:]


def parse_output(text: str) -> tuple[Optional[Enquiry], Optional[str]]:
    """Return (Enquiry, None) on success or (None, error_kind)."""
    raw = extract_json_text(text)
    try:
        obj = json.loads(raw)
    except Exception:
        return None, "invalid_json"
    if not isinstance(obj, dict):
        return None, "invalid_json"
    try:
        return Enquiry.model_validate(obj), None
    except Exception:
        return None, "schema_violation"
