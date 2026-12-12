"""Run systems A–E on the test set with vLLM on the local GPU.

For every system we record:
  * per-request latency: requests sent one at a time (batch size 1), wall-clock end to end
    (prompt formatting + generation); these single-request outputs are the scored predictions
  * throughput + GPU power: all test prompts submitted at once (batched), power sampled via nvidia-smi
"""
from __future__ import annotations

import argparse
import json
import subprocess
import threading
import time
from pathlib import Path

import numpy as np

from .prompts import build_messages
from .schema import Enquiry

ROOT = Path(__file__).resolve().parents[2]
BASE_3B = "Qwen/Qwen2.5-3B-Instruct"
BIG = "Qwen/Qwen2.5-32B-Instruct-AWQ"
MAX_TOKENS = 384


def load_jsonl(p):
    return [json.loads(l) for l in open(p, encoding="utf-8")]


def fixed_shots(train: list[dict], k: int = 5) -> list[dict]:
    """Deterministic, diverse 5-shot set: first non-sparse example of 5 different intents."""
    order = ["book_viewing", "ask_question", "make_offer", "request_callback", "cancel_viewing"]
    shots = []
    for it in order[:k]:
        shots.append(next(r for r in train if r["label"]["intent"] == it and not r["sparse"]
                          and sum(v not in (None, [], "unknown") for v in r["label"].values()) >= 4))
    return shots


def retrieved_shots(train: list[dict], test: list[dict], k: int = 5) -> list[list[dict]]:
    from sentence_transformers import SentenceTransformer

    enc = SentenceTransformer("BAAI/bge-small-en-v1.5", device="cuda")
    tr = enc.encode([r["text"] for r in train], normalize_embeddings=True, batch_size=256)
    te = enc.encode([r["text"] for r in test], normalize_embeddings=True, batch_size=256)
    sims = te @ tr.T
    out = []
    for row in sims:
        idx = np.argsort(-row)[:k][::-1]  # most similar example last (closest to the query)
        out.append([train[i] for i in idx])
    del enc
    import torch; torch.cuda.empty_cache()
    return out


class PowerSampler:
    def __init__(self, interval=0.2):
        self.interval, self.samples, self._stop = interval, [], threading.Event()

    def _run(self):
        while not self._stop.is_set():
            try:
                o = subprocess.run(["nvidia-smi", "--query-gpu=power.draw", "--format=csv,noheader,nounits"],
                                   capture_output=True, text=True, timeout=5).stdout.strip().splitlines()[0]
                self.samples.append(float(o))
            except Exception:
                pass
            time.sleep(self.interval)

    def __enter__(self):
        self.t = threading.Thread(target=self._run, daemon=True); self.t.start(); return self

    def __exit__(self, *a):
        self._stop.set(); self.t.join()

    @property
    def mean_watts(self):
        return float(np.mean(self.samples)) if self.samples else None


def json_schema():
    return Enquiry.model_json_schema()


def sampling(structured: bool):
    from vllm import SamplingParams

    kw = dict(temperature=0.0, max_tokens=MAX_TOKENS, seed=0)
    if not structured:
        return SamplingParams(**kw)
    try:
        from vllm.sampling_params import StructuredOutputsParams
        return SamplingParams(**kw, structured_outputs=StructuredOutputsParams(json=json_schema()))
    except ImportError:
        from vllm.sampling_params import GuidedDecodingParams
        return SamplingParams(**kw, guided_decoding=GuidedDecodingParams(json=json_schema()))


def run_system(llm, name: str, convs: list[list[dict]], structured: bool, lora=None, out_dir: Path = None,
               limit_latency: int | None = None):
    sp = sampling(structured)
    # warm-up
    llm.chat(convs[:4], sp, use_tqdm=False, lora_request=lora)

    # 1) batched throughput + power
    with PowerSampler() as ps:
        t0 = time.time()
        outs_b = llm.chat(convs, sp, use_tqdm=False, lora_request=lora)
        batch_secs = time.time() - t0
    gen_tokens = sum(len(o.outputs[0].token_ids) for o in outs_b)
    prompt_tokens = sum(len(o.prompt_token_ids) for o in outs_b)

    # 2) sequential single requests -> latency + scored predictions
    preds, lats = [], []
    n = len(convs) if limit_latency is None else min(limit_latency, len(convs))
    for i, c in enumerate(convs[:n]):
        t0 = time.perf_counter()
        o = llm.chat([c], sp, use_tqdm=False, lora_request=lora)[0]
        lats.append(time.perf_counter() - t0)
        preds.append(o.outputs[0].text)
        if i % 50 == 0:
            print(f"[{name}] {i}/{n} p50 so far {np.median(lats):.3f}s", flush=True)

    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / f"{name}.jsonl", "w", encoding="utf-8") as f:
        for p, l in zip(preds, lats):
            f.write(json.dumps({"raw": p, "latency_s": l}, ensure_ascii=False) + "\n")
    perf = {
        "system": name, "n": len(convs), "batched_wall_s": batch_secs,
        "requests_per_s": len(convs) / batch_secs, "mean_gpu_power_w": ps.mean_watts,
        "power_samples": len(ps.samples), "prompt_tokens": prompt_tokens, "generated_tokens": gen_tokens,
        "latency_p50_s": float(np.percentile(lats, 50)), "latency_p95_s": float(np.percentile(lats, 95)),
    }
    (out_dir / f"{name}.perf.json").write_text(json.dumps(perf, indent=2))
    print(json.dumps(perf, indent=2), flush=True)
    return perf


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--systems", default="A,B,C,D,E")
    ap.add_argument("--adapter", default=str(ROOT / "outputs" / "adapter"))
    ap.add_argument("--data", default=str(ROOT / "data"))
    ap.add_argument("--out", default=str(ROOT / "results" / "preds"))
    ap.add_argument("--limit", type=int, default=None, help="smoke test: first N test items")
    args = ap.parse_args()
    systems = args.systems.split(",")
    out = Path(args.out)

    train = load_jsonl(f"{args.data}/train.jsonl")
    test = load_jsonl(f"{args.data}/test.jsonl")[: args.limit]
    shots = fixed_shots(train)
    (out.parent).mkdir(parents=True, exist_ok=True)
    (out.parent / "fixed_shots_ids.json").write_text(json.dumps([s["id"] for s in shots]))

    conv = {
        "A": [build_messages(r["text"], r["today"], r["weekday"]) for r in test],
        "B": [build_messages(r["text"], r["today"], r["weekday"], shots) for r in test],
        "D": [build_messages(r["text"], r["today"], r["weekday"]) for r in test],
        "E": [build_messages(r["text"], r["today"], r["weekday"], shots) for r in test],
    }
    if "C" in systems:
        rs = retrieved_shots(train, test)
        conv["C"] = [build_messages(r["text"], r["today"], r["weekday"], s) for r, s in zip(test, rs)]

    from vllm import LLM
    from vllm.lora.request import LoRARequest

    small = [s for s in systems if s in "ABCD"]
    if small:
        llm = LLM(model=BASE_3B, max_model_len=8192, gpu_memory_utilization=0.85, enable_lora=True,
                  max_lora_rank=16, enable_prefix_caching=True, seed=0)
        lora = LoRARequest("propintent", 1, args.adapter)
        for s in small:
            run_system(llm, s, conv[s], structured=False, lora=lora if s == "D" else None, out_dir=out)
        del llm
        import gc, torch
        gc.collect(); torch.cuda.empty_cache()
    if "E" in systems:
        llm = LLM(model=BIG, max_model_len=8192, gpu_memory_utilization=0.90, enable_prefix_caching=True, seed=0)
        run_system(llm, "E", conv["E"], structured=True, out_dir=out)


if __name__ == "__main__":
    main()
