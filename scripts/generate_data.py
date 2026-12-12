"""Generate train / val / test JSONL with a local LLM writer served by vLLM.

Usage: python scripts/generate_data.py [--model ...] [--out data/]
"""
from __future__ import annotations

import argparse
import collections
import json
import random
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from propintent.data_gen import add_noise, check_message, sample_label, writer_prompt  # noqa: E402
from propintent.llm import chat_batch, load_llm  # noqa: E402
from propintent.prompts import SYSTEM_PROMPT, user_message  # noqa: E402
from propintent.schema import DAYS, Enquiry  # noqa: E402

SPLITS = {"train": (3000, 13), "val": (300, 17), "test": (400, 2027)}


def clean(text: str) -> str:
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
    text = text.strip().strip('"').strip()
    text = re.sub(r"^(subject:.*\n)", "", text, flags=re.I)
    text = re.sub(r"\[(agent|recipient|estate|letting)[^\]]*\]", "Sir/Madam", text, flags=re.I)
    text = re.sub(r"\[(your |my )?name\]", "", text, flags=re.I)
    return text.strip()


def make_split(llm, name: str, target: int, seed: int, ctk: dict, log: dict) -> list[dict]:
    rng = random.Random(seed)
    rows: list[dict] = []
    rejects = collections.Counter()
    invalid = 0
    rounds = 0
    while len(rows) < target and rounds < 15:
        rounds += 1
        need = int((target - len(rows)) * 1.6) + 20
        samples = [sample_label(rng, name) for _ in range(need)]
        prompts = [[{"role": "user", "content": writer_prompt(s, rng, name)}] for s in samples]
        outs = chat_batch(llm, prompts, temperature=0.9, top_p=0.95, max_tokens=400,
                          seed=seed + rounds, chat_template_kwargs=ctk)
        for s, out in zip(samples, outs):
            msg = clean(out)
            why = check_message(msg, s)
            if why:
                rejects[why] += 1
                continue
            try:
                Enquiry.model_validate(s.label)
            except Exception:
                invalid += 1
                continue
            msg = add_noise(msg, s, rng)
            today = s.today.isoformat()
            wd = DAYS[s.today.weekday()]
            rows.append({
                "id": f"{name}-{len(rows):05d}", "split": name, "text": msg, "today": today, "weekday": wd,
                "sparse": s.sparse, "label": s.label,
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_message(msg, today, wd)},
                    {"role": "assistant", "content": json.dumps(s.label, ensure_ascii=False)},
                ],
            })
            if len(rows) >= target:
                break
        print(f"[{name}] round {rounds}: {len(rows)}/{target}  rejects={dict(rejects)}", flush=True)
    log[name] = {"kept": len(rows), "rejected_by_checks": dict(rejects), "invalid_gold_labels_dropped": invalid}
    return rows


def main():
    ap = argparse.ArgumentParser()
    # writer is deliberately from a different model family than both the 3B student and the 32B baseline
    ap.add_argument("--model", default="hugging-quants/Meta-Llama-3.1-8B-Instruct-AWQ-INT4")
    ap.add_argument("--out", default=str(ROOT / "data"))
    ap.add_argument("--scale", type=float, default=1.0, help="shrink split sizes for smoke tests")
    ap.add_argument("--splits", default="train,val,test")
    # over-generate: near-duplicate removal against train drops ~30% of val/test (short messages are similar)
    ap.add_argument("--buffer", default="train=1.15,val=1.8,test=1.8")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    buf = {k: float(v) for k, v in (x.split("=") for x in args.buffer.split(","))}

    llm = load_llm(args.model, max_model_len=4096)
    ctk = {"enable_thinking": False}
    log_path = out / "generation_log.json"
    log: dict = json.loads(log_path.read_text()) if log_path.exists() else {}
    log["writer_model"] = args.model
    for name in args.splits.split(","):
        n, seed = SPLITS[name]
        rows = make_split(llm, name, max(5, int(n * args.scale * buf[name])), seed, ctk, log)
        with open(out / f"{name}.raw.jsonl", "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    log_path.write_text(json.dumps(log, indent=2))
    print(json.dumps(log, indent=2))


if __name__ == "__main__":
    main()
