"""Assemble the Hugging Face Space (Gradio demo) into space/ from the project sources.

Copies schema.py and the system prompt so the demo uses exactly the same prompt and validation as the
benchmark, and picks one example per intent from the held-out test set.
"""
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SPACE = ROOT / "space"
SPACE.mkdir(exist_ok=True)

(SPACE / "schema.py").write_text((ROOT / "src/propintent/schema.py").read_text(encoding="utf-8"), encoding="utf-8")
prompts = (ROOT / "src/propintent/prompts.py").read_text(encoding="utf-8")
(SPACE / "prompts.py").write_text(re.sub(r"from \.schema import", "from schema import", prompts), encoding="utf-8")

rows = [json.loads(l) for l in (ROOT / "data/test.jsonl").read_text(encoding="utf-8").splitlines()]
picked = {}
for r in rows:
    i = r["label"]["intent"]
    if i not in picked and not r["sparse"] and 70 < len(r["text"]) < 240:
        picked[i] = r
order = ["book_viewing", "make_offer", "ask_question", "cancel_viewing", "request_callback", "general_enquiry"]
examples = [[picked[i]["text"], picked[i]["today"]] for i in order if i in picked]
(SPACE / "examples.json").write_text(json.dumps(examples, indent=1, ensure_ascii=False), encoding="utf-8")
for e in examples:
    print(e)
