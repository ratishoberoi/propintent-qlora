"""Tiny template-only dataset (no LLM) used to smoke-test the training loop."""
import json, random, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from propintent.data_gen import sample_label
from propintent.prompts import SYSTEM_PROMPT, user_message
from propintent.schema import DAYS
out = ROOT / "data" / "smoke"; out.mkdir(parents=True, exist_ok=True)
rng = random.Random(0)
for name, n in [("train", 64), ("val", 16), ("test", 16)]:
    with open(out / f"{name}.jsonl", "w") as f:
        for i in range(n):
            s = sample_label(rng, name)
            text = "hi, " + ", ".join(s.phrases) + " thanks"
            t, wd = s.today.isoformat(), DAYS[s.today.weekday()]
            f.write(json.dumps({"id": f"{name}-{i}", "text": text, "today": t, "weekday": wd, "sparse": s.sparse,
                "label": s.label, "messages": [{"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_message(text, t, wd)},
                {"role": "assistant", "content": json.dumps(s.label)}]}) + "\n")
