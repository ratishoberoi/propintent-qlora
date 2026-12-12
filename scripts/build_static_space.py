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
SYSTEMS = {"D": "PropIntent 3B (fine-tuned)", "E": "Qwen 32B, 5-shot + JSON mode", "A": "Base 3B, zero-shot"}
ALL_SYSTEMS = {"D": "PropIntent 3B (fine-tuned)", "E": "Qwen 32B · 5-shot + JSON mode",
               "C": "Base 3B · retrieved 5-shot", "B": "Base 3B · 5-shot", "A": "Base 3B · zero-shot"}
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
               for s in ALL_SYSTEMS}
    for m in metrics.values():  # format in Python so numbers match the README / results.md exactly
        m["display"] = {k: f"{m[k]*100:.1f}%" for k in ["json_validity", "intent_accuracy", "exact_match"]}
        m["display"].update(slot_micro_f1=f"{m['slot_micro_f1']:.3f}", latency_p50_ms=f"{m['latency_p50_ms']:.0f} ms")
    d, e = metrics["D"], metrics["E"]
    tr = res["training"]
    headline = {  # all derived from results.json; truncated (never rounded up)
        "exact_d": d["display"]["exact_match"], "exact_e": e["display"]["exact_match"],
        "exact_gain": f"{int((d['exact_match'] - e['exact_match']) * 1000) / 10:.1f}",
        "speedup": f"{int(e['latency_p50_ms'] / d['latency_p50_ms'] * 10) / 10:.1f}",
        "valid_d": d["display"]["json_validity"],
        "train_min": f"{tr['wall_clock_train_seconds'] / 60:.1f}",  # matches README
        "train_examples": f"{tr['train_examples']:,}", "gpu": tr["gpu"].replace("NVIDIA GeForce ", ""),
        "n_test": len(items),
    }

    # Hero spotlights: one per intent where ours is exactly right and the 32B is valid but not exact.
    spot, seen = [], set()
    for r in sorted(items, key=lambda r: -sum(1 for f in SLOT_FIELDS if r["gold"][f] not in (None, [], "unknown"))):
        dd, ee = r["sys"]["D"], r["sys"]["E"]
        it = r["gold"]["intent"]
        if it in seen or not (dd["exact"] and ee["valid"] and not ee["exact"]) or not 60 <= len(r["text"]) <= 240:
            continue
        seen.add(it)
        spot.append(r["id"])
    data = {"systems": SYSTEMS, "all_systems": ALL_SYSTEMS, "fields": FIELDS, "metrics": metrics, "items": items,
            "headline": headline, "spotlight": spot,
            "training": {k: res["training"][k] for k in ["wall_clock_train_seconds", "gpu", "train_examples"]}}
    (OUT / "data.js").write_text("window.PROPINTENT = " + json.dumps(data, ensure_ascii=False) + ";\n",
                                 encoding="utf-8")
    for f in ["hero_accuracy_vs_latency.png", "per_field_f1.png", "intent_confusion_A_vs_D.png"]:
        shutil.copy(ROOT / "showcase" / f, OUT / "img" / f)
    n_e_wrong = sum(1 for r in items if r["sys"]["D"]["exact"] and not r["sys"]["E"]["exact"])
    print(f"items={len(items)}  ours exact & 32B not: {n_e_wrong}")
    print("headline:", headline)
    for sid in spot:
        r = next(x for x in items if x["id"] == sid)
        print(sid, r["gold"]["intent"], "|", r["text"], "| 32B wrong:",
              [f for f in FIELDS if not r["sys"]["E"]["ok"][f]])


if __name__ == "__main__":
    main()
