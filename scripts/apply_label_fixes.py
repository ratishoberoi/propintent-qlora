"""Re-apply label rules + manual review fixes to already-generated JSONL files in place (idempotent).

generate_data.py applies the rules itself; this script corrects data generated before a rule fix,
and applies the hand-made fixes from the manual review (see data/manual_review.md).
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from propintent.data_gen import resolve_intent  # noqa: E402

# Manual fixes after reading the message text (id -> field overrides).
MANUAL = {
    # message never makes an offer ("£550 per week ... is there a balcony?") -> question with a budget
    "test-00067": {"intent": "ask_question"},
}


def fix(label: dict, rid: str, final: bool) -> dict:
    new = dict(label)
    if final:  # ids are only stable in the final (deduplicated) files
        new.update(MANUAL.get(rid, {}))
    new["intent"] = resolve_intent(new)
    # weekly-rent offers were generated without budget_min; an offer amount is budget_min = budget_max
    if new["intent"] == "make_offer" and new["budget_max"] is not None and new["budget_min"] is None:
        new["budget_min"] = new["budget_max"]
    return new


changed_total = {}
for p in sorted((ROOT / "data").glob("*.jsonl")):
    rows = [json.loads(l) for l in open(p, encoding="utf-8")]
    changed = []
    for r in rows:
        new = fix(r["label"], r["id"], final=".raw." not in p.name)
        if new != r["label"]:
            r["label"] = new
            r["messages"][-1]["content"] = json.dumps(new, ensure_ascii=False)
            changed.append(r["id"])
    with open(p, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    changed_total[p.name] = changed if len(changed) <= 10 else len(changed)
print(json.dumps(changed_total, indent=2))
