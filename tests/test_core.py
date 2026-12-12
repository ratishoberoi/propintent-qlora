import json
import random
from datetime import date

import pytest

from propintent.data_gen import check_message, next_weekday, sample_label, sample_move_in
from propintent.metrics import canon, macro_f1, score, slot_items
from propintent.prompts import build_messages
from propintent.schema import Enquiry, extract_json_text, parse_output

GOLD = {"intent": "book_viewing", "listing_type": "rent", "budget_min": 1200, "budget_max": 1500,
        "budget_period": "month", "location": "Clapham", "bedrooms_min": 2, "move_in_date": "2027-02-01",
        "pets": True, "viewing_windows": [{"day": "Saturday", "time_of_day": "morning"}],
        "questions": ["Is parking included?"]}


# ---------------- schema
def test_schema_valid():
    e = Enquiry.model_validate(GOLD)
    assert e.to_json_dict()["move_in_date"] == "2027-02-01"


@pytest.mark.parametrize("bad", [
    {**GOLD, "intent": "buy_house"},
    {**GOLD, "budget_min": 2000, "budget_max": 1000},
    {**GOLD, "budget_period": None},
    {**GOLD, "extra": 1},
    {**GOLD, "move_in_date": "next friday"},
])
def test_schema_rejects(bad):
    with pytest.raises(Exception):
        Enquiry.model_validate(bad)


def test_parse_output_handles_fences_and_chatter():
    raw = "Sure! ```json\n" + json.dumps(GOLD) + "\n``` hope that helps"
    obj, err = parse_output(raw)
    assert err is None and obj.location == "Clapham"
    assert parse_output("not json")[1] == "invalid_json"
    assert parse_output(json.dumps({**GOLD, "intent": "x"}))[1] == "schema_violation"
    assert extract_json_text('x {"a": "}"} y') == '{"a": "}"}'


# ---------------- metrics
def test_perfect_score():
    m = score([GOLD], [json.dumps(GOLD)])
    assert m["slot_micro_f1"] == 1.0 and m["exact_match"] == 1.0 and m["json_validity"] == 1.0


def test_normalisation_and_sets():
    pred = {**GOLD, "location": " clapham ", "questions": ["is parking included"],
            "viewing_windows": [{"day": "Saturday", "time_of_day": "morning"}]}
    assert canon(pred) == canon(GOLD)


def test_partial_and_invalid():
    pred = {**GOLD, "budget_max": 1600, "pets": None}
    m = score([GOLD, GOLD], [json.dumps(pred), "garbage"])
    n_items = len(slot_items(GOLD))
    tp = n_items - 2
    p = tp / (tp + 1)
    r = tp / (2 * n_items)
    assert m["slot_micro_f1"] == pytest.approx(2 * p * r / (p + r))
    assert m["json_validity"] == 0.5 and m["exact_match"] == 0.0


def test_unknown_listing_is_null():
    assert ("listing_type", "unknown") not in slot_items({**GOLD, "listing_type": "unknown"})


def test_macro_f1():
    assert macro_f1(["a", "b"], ["a", "b"], ["a", "b"]) == 1.0
    assert macro_f1(["a", "b"], ["a", "a"], ["a", "b"]) == pytest.approx((2 / 3 + 0) / 2)


# ---------------- data generation
def test_relative_dates():
    tue = date(2027, 1, 12)  # Tuesday
    assert next_weekday(tue, 4, "next") == date(2027, 1, 22)
    assert next_weekday(tue, 4, "this") == date(2027, 1, 15)


def test_sampled_labels_are_valid():
    rng = random.Random(0)
    for _ in range(500):
        s = sample_label(rng, "train")
        Enquiry.model_validate(s.label)
        assert len(set(s.phrases)) >= 0


def test_intent_precedence_in_labels():
    rng = random.Random(7)
    for _ in range(2000):
        lab = sample_label(rng, "train").label
        assert not (lab["intent"] == "general_enquiry" and lab["questions"])


def test_move_in_in_future():
    rng = random.Random(1)
    today = date(2027, 3, 3)
    for _ in range(300):
        r = sample_move_in(rng, today)
        if r:
            assert r[0] > today


def test_check_message():
    rng = random.Random(4)
    s = sample_label(rng, "train")
    s.label.update({"intent": "ask_question", "listing_type": "rent", "budget_min": None, "budget_max": None,
                    "budget_period": None, "location": "Clapham", "bedrooms_min": None, "move_in_date": None,
                    "pets": None, "viewing_windows": [], "questions": ["Is parking included?"]})
    s.phrases = ["Clapham", "Is parking included?"]
    s.extra_days = set()
    ok = "hi re the flat to rent in Clapham. Is parking included? cheers"
    assert check_message(ok, s) is None
    assert check_message("hi the flat to rent in Clapham. Is parking included? any garden?", s) == "extra_question"
    assert check_message("hi the flat to rent in Clapham for 1500. Is parking included?", s) == "extra_number"
    assert check_message("hi the flat to rent. Is parking included?", s) == "missing_phrase"
    assert check_message("flat to rent in Clapham or Brixton. Is parking included?", s) == "extra_location"


def test_prompt_shots():
    shot = {"text": "t", "today": "2027-01-01", "weekday": "Friday", "label": GOLD}
    msgs = build_messages("hello", "2027-01-12", "Tuesday", [shot])
    assert [m["role"] for m in msgs] == ["system", "user", "assistant", "user"]
    assert "Today: 2027-01-12 (Tuesday)" in msgs[-1]["content"]
