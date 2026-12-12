"""Build the static showcase Space (static_space/): an explorer of the real saved predictions on the 400 test items.

Nothing is run in the browser; every output shown is read from results/preds/*.jsonl, exactly as scored.
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from propintent.metrics import SLOT_FIELDS, canon, pred_to_dict, slot_items  # noqa: E402

OUT = ROOT / "static_space"
SYSTEMS = {"D": "QLoRA 3B (ours)", "E": "32B, 5-shot + JSON decoding", "A": "Base 3B, zero-shot"}
FIELDS = ["intent"] + SLOT_FIELDS


def load(p: Path) -> list[dict]:
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


def main():
    OUT.mkdir(exist_ok=True)
    (OUT / "img").mkdir(exist_ok=True)
    test = load(ROOT / "data/test.jsonl")
    preds = {s: load(ROOT / f"results/preds/{s}.jsonl") for s in SYSTEMS}
    res = json.loads((ROOT / "results/results.json").read_text())

    items = []
    for i, ex in enumerate(test):
        g = ex["label"]
        cg = canon(g)
        row = {"id": ex["id"], "text": ex["text"], "today": ex["today"], "weekday": ex["weekday"],
               "gold": g, "sys": {}}
        for s in SYSTEMS:
            raw = preds[s][i]["raw"]
            pd, err = pred_to_dict(raw)
            if pd is None:
                row["sys"][s] = {"valid": False, "err": err, "raw": raw[:800], "ok": {}, "exact": False, "f1": 0.0}
                continue
            cp = canon(pd)
            G, P = slot_items(g), slot_items(pd)
            tp = len(G & P)
            f1 = 1.0 if not G and not P else (2 * tp / (len(G) + len(P)) if (G or P) else 0.0)
            row["sys"][s] = {"valid": True, "pred": pd, "ok": {f: cg[f] == cp[f] for f in FIELDS},
                             "exact": cg == cp, "f1": round(f1, 3)}
        items.append(row)

    metrics = {s: {k: res["systems"][s][k] for k in
                   ["json_validity", "intent_accuracy", "slot_micro_f1", "exact_match", "latency_p50_ms"]}
               for s in SYSTEMS}
    for m in metrics.values():  # format in Python so numbers match the README / results.md exactly
        m["display"] = {k: f"{m[k]*100:.1f}%" for k in ["json_validity", "intent_accuracy", "exact_match"]}
        m["display"].update(slot_micro_f1=f"{m['slot_micro_f1']:.3f}", latency_p50_ms=f"{m['latency_p50_ms']:.0f} ms")
    data = {"systems": SYSTEMS, "fields": FIELDS, "metrics": metrics, "items": items,
            "training": {k: res["training"][k] for k in ["wall_clock_train_seconds", "gpu", "train_examples"]}}
    (OUT / "data.js").write_text("window.PROPINTENT = " + json.dumps(data, ensure_ascii=False) + ";\n",
                                 encoding="utf-8")
    for f in ["hero_accuracy_vs_latency.png", "per_field_f1.png", "intent_confusion_A_vs_D.png"]:
        shutil.copy(ROOT / "showcase" / f, OUT / "img" / f)
    n_e_wrong = sum(1 for r in items if r["sys"]["D"]["exact"] and not r["sys"]["E"]["exact"])
    print(f"items={len(items)}  ours exact & 32B not: {n_e_wrong}")


if __name__ == "__main__":
    main()
