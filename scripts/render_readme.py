"""Fill the RESULTS / TRAINING sections of README.md from results/*.json (no hand-edited numbers)."""
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
res = json.loads((ROOT / "results" / "results.json").read_text(encoding="utf-8"))
S = res["systems"]

rows = ["| ID | System | JSON valid | Intent acc | Intent macro-F1 | Slot micro-F1 | Exact match | p50 latency | p95 latency | Throughput | £ electricity / 1K req |",
        "|---|---|---|---|---|---|---|---|---|---|---|"]
for sid, m in S.items():
    b = "**" if sid == "D" else ""
    rows.append(f"| {b}{sid}{b} | {b}{m['description']}{b} | {m['json_validity']*100:.1f}% | {m['intent_accuracy']*100:.1f}% | "
                f"{m['intent_macro_f1']:.3f} | {b}{m['slot_micro_f1']:.3f}{b} | {m['exact_match']*100:.1f}% | "
                f"{m['latency_p50_ms']:.0f} ms | {m['latency_p95_ms']:.0f} ms | {m['throughput_req_per_s']:.1f} req/s | "  # noqa: E501
                f"£{m['cost_gbp_per_1k']:.4f} |")
lines = rows + [""]
if "D" in S and "A" in S:
    d, a = S["D"], S["A"]
    lines.append(f"- **D vs A (same 3B model, prompted):** slot micro-F1 {a['slot_micro_f1']:.3f} → {d['slot_micro_f1']:.3f}, "
                 f"JSON validity {a['json_validity']*100:.1f}% → {d['json_validity']*100:.1f}%, "
                 f"exact match {a['exact_match']*100:.1f}% → {d['exact_match']*100:.1f}%.")
if "D" in S and "E" in S:
    d, e = S["D"], S["E"]
    lines.append(f"- **D vs E (32B, 5-shot, constrained decoding):** slot micro-F1 {d['slot_micro_f1']:.3f} vs {e['slot_micro_f1']:.3f}; "
                 f"p50 latency {d['latency_p50_ms']:.0f} ms vs {e['latency_p50_ms']:.0f} ms "
                 f"({e['latency_p50_ms']/d['latency_p50_ms']:.1f}x); "
                 f"throughput {d['throughput_req_per_s']:.1f} vs {e['throughput_req_per_s']:.1f} req/s; "
                 f"energy £{d['cost_gbp_per_1k']:.4f} vs £{e['cost_gbp_per_1k']:.4f} per 1K requests "
                 f"({e['cost_gbp_per_1k']/d['cost_gbp_per_1k']:.1f}x).")
lines += ["", "_Energy cost: mean GPU board power measured with nvidia-smi during a batched run of the full test set, "
          "× time per request at that throughput, × £0.25/kWh._"]

t = res.get("training", {})
train = (f"Trained on **{t.get('train_examples')} examples** ({t.get('val_examples')} validation) on an **{t.get('gpu')}**: "
         f"**{t.get('wall_clock_train_seconds', 0)/60:.1f} min** wall-clock, {t.get('global_steps')} steps, "
         f"peak reserved VRAM {t.get('peak_vram_gb')} GB, best validation loss {t.get('best_eval_loss', 0):.4f}.") if t else ""

head = ""
if all(k in S for k in "ADE"):
    a, d, e = S["A"], S["D"], S["E"]
    head = "\n".join([
        "| Metric | **QLoRA 3B (ours)** | Base 3B, zero-shot | 32B, 5-shot + JSON decoding |",
        "| --- | ---: | ---: | ---: |",
        f"| Slot micro-F1 | **{d['slot_micro_f1']:.3f}** | {a['slot_micro_f1']:.3f} | {e['slot_micro_f1']:.3f} |",
        f"| JSON validity | **{d['json_validity']*100:.1f}%** | {a['json_validity']*100:.1f}% | {e['json_validity']*100:.1f}% |",
        f"| Intent accuracy | **{d['intent_accuracy']*100:.1f}%** | {a['intent_accuracy']*100:.1f}% | {e['intent_accuracy']*100:.1f}% |",
        f"| Exact match (whole object) | **{d['exact_match']*100:.1f}%** | {a['exact_match']*100:.1f}% | {e['exact_match']*100:.1f}% |",
        f"| Latency p50 | **{d['latency_p50_ms']:.0f} ms** | {a['latency_p50_ms']:.0f} ms | {e['latency_p50_ms']:.0f} ms |",
        f"| Throughput | **{d['throughput_req_per_s']:.1f} req/s** | {a['throughput_req_per_s']:.1f} req/s | {e['throughput_req_per_s']:.1f} req/s |",
        f"| Energy cost / 1K requests | **£{d['cost_gbp_per_1k']:.4f}** | £{a['cost_gbp_per_1k']:.4f} | £{e['cost_gbp_per_1k']:.4f} |",
        "",
        f"Against a prompted model about 10x its size, the fine-tuned 3B is **{e['latency_p50_ms']/d['latency_p50_ms']:.1f}x faster**, "
        f"uses **{e['cost_gbp_per_1k']/d['cost_gbp_per_1k']:.0f}x less energy per request**, and is "
        f"**+{(d['slot_micro_f1']-e['slot_micro_f1'])*100:.1f} F1 points** more accurate. "
        f"Trained in **{t.get('wall_clock_train_seconds', 0)/60:.1f} minutes** on {t.get('train_examples')} examples "
        f"on a single {str(t.get('gpu', '')).replace('NVIDIA GeForce ', '')}; evaluated on {res['test_items']} held-out enquiries.",
    ])

readme = (ROOT / "README.md").read_text(encoding="utf-8")
readme = re.sub(r"<!-- HEADLINE:START -->.*?<!-- HEADLINE:END -->",
                "<!-- HEADLINE:START -->\n" + head + "\n<!-- HEADLINE:END -->", readme, flags=re.S)
readme = re.sub(r"<!-- RESULTS:START -->.*?<!-- RESULTS:END -->",
                "<!-- RESULTS:START -->\n" + "\n".join(lines) + "\n<!-- RESULTS:END -->", readme, flags=re.S)
readme = re.sub(r"<!-- TRAINING:START -->.*?<!-- TRAINING:END -->",
                "<!-- TRAINING:START -->\n" + train + "\n<!-- TRAINING:END -->", readme, flags=re.S)
(ROOT / "README.md").write_text(readme, encoding="utf-8")
print("README updated")
