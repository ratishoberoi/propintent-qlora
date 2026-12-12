"""Score the Q4_K_M GGUF (llama.cpp server, CPU) on the test set with the same metrics as the main benchmark.

Start the server first, e.g.:
  ~/llama.cpp/build/bin/llama-server -m outputs/gguf/Llama-PropIntent-Qwen2.5-3B-Q4_K_M.gguf -c 16384 -np 8 --port 8090
Usage: python scripts/eval_gguf.py [--url http://127.0.0.1:8090] [--workers 8] [--n 400]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from propintent.metrics import score  # noqa: E402
from propintent.prompts import build_messages  # noqa: E402


def call(url: str, ex: dict) -> tuple[str, float]:
    msgs = build_messages(ex["text"], ex["today"], ex["weekday"])
    t = time.perf_counter()
    r = requests.post(f"{url}/v1/chat/completions", json={
        "messages": msgs, "temperature": 0, "max_tokens": 384}, timeout=600)
    r.raise_for_status()
    return r.json()["choices"][0]["message"]["content"], time.perf_counter() - t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8090")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--n", type=int, default=400)
    ap.add_argument("--out", default=str(ROOT / "results" / "gguf_eval.json"))
    args = ap.parse_args()
    test = [json.loads(l) for l in (ROOT / "data/test.jsonl").read_text(encoding="utf-8").splitlines()][: args.n]

    t0 = time.perf_counter()
    with ThreadPoolExecutor(args.workers) as pool:
        res = list(pool.map(lambda ex: call(args.url, ex), test))
    wall = time.perf_counter() - t0
    raws = [r[0] for r in res]
    m = score([ex["label"] for ex in test], raws)
    m.pop("top_errors")
    m.update({"model": "Llama-PropIntent-Qwen2.5-3B-Q4_K_M.gguf", "runtime": "llama.cpp server, CPU only",
              "parallel_requests": args.workers, "wall_clock_s": round(wall, 1)})
    reference = json.loads((ROOT / "results/results.json").read_text())["systems"]["D"]
    m["reference_bf16_lora_vllm"] = {k: reference[k] for k in
                                     ["json_validity", "intent_accuracy", "slot_micro_f1", "exact_match"]}
    Path(args.out).write_text(json.dumps(m, indent=2))
    with open(ROOT / "results/preds/D_gguf_q4.jsonl", "w", encoding="utf-8") as f:
        for ex, raw in zip(test, raws):
            f.write(json.dumps({"id": ex["id"], "raw": raw}) + "\n")
    print(json.dumps({k: m[k] for k in ["n", "json_validity", "intent_accuracy", "slot_micro_f1", "exact_match",
                                        "wall_clock_s"]}, indent=1))
    print("bf16 reference:", m["reference_bf16_lora_vllm"])


if __name__ == "__main__":
    main()
