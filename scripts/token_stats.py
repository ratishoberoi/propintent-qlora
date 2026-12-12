"""Print token-length stats of a chat JSONL file (checks nothing is truncated at max_seq_len)."""
import json
import sys

from transformers import AutoTokenizer

tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-3B-Instruct")
path = sys.argv[1] if len(sys.argv) > 1 else "data/train.jsonl"
L = [len(tok(tok.apply_chat_template(json.loads(l)["messages"], tokenize=False))["input_ids"])
     for l in open(path, encoding="utf-8")]
L.sort()
print(f"{path}: n={len(L)} max={L[-1]} p95={L[int(len(L)*0.95)]} mean={sum(L)/len(L):.0f}")
