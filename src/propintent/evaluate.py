"""Score every system's predictions and write results/results.{json,md} + chart."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .metrics import score

ROOT = Path(__file__).resolve().parents[2]
SYSTEMS = {
    "A": "Base Qwen2.5-3B, zero-shot",
    "B": "Base Qwen2.5-3B, 5-shot (fixed)",
    "C": "Base Qwen2.5-3B, retrieved 5-shot (RAG few-shot)",
    "D": "QLoRA fine-tuned Qwen2.5-3B, zero-shot (ours)",
    "E": "Qwen2.5-32B-Instruct-AWQ, 5-shot + JSON-schema constrained decoding",
}
TARIFF_GBP_PER_KWH = 0.25   # UK domestic electricity, approx. (stated assumption)
FALLBACK_WATTS = 575.0      # RTX 5090 board power limit, used only if nvidia-smi gives no reading


def load_jsonl(p):
    return [json.loads(l) for l in open(p, encoding="utf-8")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data"))
    ap.add_argument("--preds", default=str(ROOT / "results" / "preds"))
    ap.add_argument("--out", default=str(ROOT / "results"))
    args = ap.parse_args()
    out = Path(args.out)
    test = load_jsonl(f"{args.data}/test.jsonl")
    gold = [r["label"] for r in test]
    res = {"test_items": len(test), "cost_assumption": (
        f"Energy cost per request: mean GPU board power measured with nvidia-smi during a batched run of the "
        f"whole test set x time per request at that throughput x £{TARIFF_GBP_PER_KWH}/kWh "
        f"(GPU board power only)."),
        "systems": {}}
    train_meta = Path(out / "train_meta.json")
    if train_meta.exists():
        res["training"] = json.loads(train_meta.read_text())

    for sid, desc in SYSTEMS.items():
        pf = Path(args.preds) / f"{sid}.jsonl"
        if not pf.exists():
            print(f"skip {sid}: no predictions")
            continue
        preds = load_jsonl(pf)
        perf = json.loads((Path(args.preds) / f"{sid}.perf.json").read_text())
        g = gold[: len(preds)]
        m = score(g, [p["raw"] for p in preds])
        watts = perf["mean_gpu_power_w"] or FALLBACK_WATTS
        secs_per_1k = 1000 / perf["requests_per_s"]
        kwh = watts / 1000 * secs_per_1k / 3600
        m.update({
            "description": desc,
            "latency_p50_ms": perf["latency_p50_s"] * 1000, "latency_p95_ms": perf["latency_p95_s"] * 1000,
            "throughput_req_per_s": perf["requests_per_s"], "mean_gpu_power_w": watts,
            "power_measured": perf["mean_gpu_power_w"] is not None,
            "energy_kwh_per_1k": kwh, "cost_gbp_per_1k": kwh * TARIFF_GBP_PER_KWH,
            "avg_prompt_tokens": perf["prompt_tokens"] / perf["n"],
        })
        res["systems"][sid] = m

    (out / "results.json").write_text(json.dumps(res, indent=2, ensure_ascii=False))
    write_md(res, out / "results.md")
    chart(res, out / "chart.png")
    print((out / "results.md").read_text(encoding="utf-8"))


def write_md(res, path):
    L = ["| ID | System | JSON valid | Intent acc | Intent macro-F1 | Slot micro-F1 | Exact match | "
         "p50 ms | p95 ms | £ / 1K req |", "|---|---|---|---|---|---|---|---|---|---|"]
    for sid, m in res["systems"].items():
        L.append(f"| {sid} | {m['description']} | {m['json_validity']*100:.1f}% | {m['intent_accuracy']*100:.1f}% | "
                 f"{m['intent_macro_f1']:.3f} | {m['slot_micro_f1']:.3f} | {m['exact_match']*100:.1f}% | "
                 f"{m['latency_p50_ms']:.0f} | {m['latency_p95_ms']:.0f} | {m['cost_gbp_per_1k']:.4f} |")
    L += ["", f"Test items: {res['test_items']}. Cost: {res['cost_assumption']}", "",
          "### Per-field F1", "", "| Field | " + " | ".join(res["systems"]) + " |",
          "|---|" + "---|" * len(res["systems"])]
    fields = next(iter(res["systems"].values()))["per_field_f1"].keys() if res["systems"] else []
    for f in fields:
        L.append(f"| {f} | " + " | ".join(f"{m['per_field_f1'][f]:.3f}" for m in res["systems"].values()) + " |")
    L += ["", "### Top-3 failure types per system", ""]
    for sid, m in res["systems"].items():
        L.append(f"**{sid}** — " + ", ".join(f"`{e['type']}` ({e['count']})" for e in m["top_errors"]))
        for e in m["top_errors"]:
            for ex in e["examples"]:
                L.append(f"- `{e['type']}` test#{ex['idx']}: gold `{json.dumps(ex['gold'], ensure_ascii=False)}` "
                         f"→ pred `{ex['pred_raw'].strip()[:300].replace(chr(10), ' ').replace('|', '/')}`")
        L.append("")
    path.write_text("\n".join(L), encoding="utf-8")


def chart(res, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ids = list(res["systems"])
    ms = [res["systems"][i] for i in ids]
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.6))
    cols = ["#9aa5b1" if i != "D" else "#2f6fde" for i in ids]
    for a, key, title, fmt in [(ax[0], "slot_micro_f1", "Slot micro-F1 (higher is better)", "{:.3f}"),
                               (ax[1], "latency_p50_ms", "Latency p50, ms (lower is better)", "{:.0f}"),
                               (ax[2], "cost_gbp_per_1k", "£ electricity / 1K requests (lower is better)", "{:.4f}")]:
        vals = [m[key] for m in ms]
        b = a.bar(ids, vals, color=cols)
        a.set_title(title, fontsize=10)
        for r, v in zip(b, vals):
            a.text(r.get_x() + r.get_width() / 2, r.get_height(), fmt.format(v), ha="center", va="bottom", fontsize=8)
        a.spines[["top", "right"]].set_visible(False)
    fig.suptitle("PropIntent: A=3B zero-shot, B=3B 5-shot, C=3B RAG 5-shot, D=3B QLoRA (ours), E=32B 5-shot JSON",
                 fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=150)


if __name__ == "__main__":
    main()
