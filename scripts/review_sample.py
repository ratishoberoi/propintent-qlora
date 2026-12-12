"""Print N random test items (fixed seed) for manual label review."""
import json
import random
import sys

n = int(sys.argv[1]) if len(sys.argv) > 1 else 50
rows = [json.loads(l) for l in open("data/test.jsonl", encoding="utf-8")]
random.seed(50)
for r in sorted(random.sample(rows, n), key=lambda r: r["id"]):
    lab = {k: v for k, v in r["label"].items() if v not in (None, [])}
    print(f"### {r['id']}  today={r['today']} ({r['weekday']})")
    print(r["text"].replace("\n", " / "))
    print("=>", json.dumps(lab, ensure_ascii=False))
    print()
