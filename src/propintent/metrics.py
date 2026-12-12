"""Metrics: JSON validity, intent accuracy / macro-F1, slot micro-F1, exact match, error types."""
from __future__ import annotations

import re
from collections import Counter

from .schema import INTENTS, Enquiry, parse_output

SCALAR_FIELDS = ["listing_type", "budget_min", "budget_max", "budget_period", "location",
                 "bedrooms_min", "move_in_date", "pets"]
LIST_FIELDS = ["viewing_windows", "questions"]
SLOT_FIELDS = SCALAR_FIELDS + LIST_FIELDS


def norm_str(s: str) -> str:
    s = s.lower().replace("’", "'")
    s = re.sub(r"[^a-z0-9£ ]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def slot_items(d: dict | None) -> set[tuple]:
    """Turn a label dict into a set of (field, normalised value) items. Null / 'unknown' / [] give none."""
    if d is None:
        return set()
    items = set()
    for f in SCALAR_FIELDS:
        v = d.get(f)
        if v is None or (f == "listing_type" and v == "unknown"):
            continue
        if isinstance(v, str):
            v = norm_str(v) if f == "location" else v.strip().lower()
        items.add((f, v))
    for w in d.get("viewing_windows") or []:
        items.add(("viewing_windows", (w.get("day"), w.get("time_of_day", "any"))))
    for q in d.get("questions") or []:
        items.add(("questions", norm_str(q)))
    return items


def canon(d: dict | None) -> dict | None:
    """Canonical form for exact match."""
    if d is None:
        return None
    out = {"intent": d.get("intent")}
    its = slot_items(d)
    for f in SLOT_FIELDS:
        out[f] = sorted(v for (k, v) in its if k == f) if f in LIST_FIELDS else next(
            (v for (k, v) in its if k == f), None)
    out["viewing_windows"] = sorted(map(str, out["viewing_windows"]))
    return out


def pred_to_dict(text: str) -> tuple[dict | None, str | None]:
    obj, err = parse_output(text)
    if obj is None:
        return None, err
    return obj.to_json_dict(), None


def prf(tp: int, fp: int, fn: int) -> dict:
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return {"precision": p, "recall": r, "f1": f}


def macro_f1(gold: list[str], pred: list[str], labels: list[str] = INTENTS) -> float:
    fs = []
    for lab in labels:
        tp = sum(g == lab and p == lab for g, p in zip(gold, pred))
        fp = sum(g != lab and p == lab for g, p in zip(gold, pred))
        fn = sum(g == lab and p != lab for g, p in zip(gold, pred))
        fs.append(prf(tp, fp, fn)["f1"])
    return sum(fs) / len(fs)


def error_types(gold: dict, pred: dict | None, err: str | None) -> list[str]:
    if pred is None:
        return [err or "invalid_json"]
    out = []
    if gold["intent"] != pred.get("intent"):
        out.append("intent_wrong")
    g, p = slot_items(gold), slot_items(pred)
    for f in SLOT_FIELDS:
        gf = {x for x in g if x[0] == f}
        pf = {x for x in p if x[0] == f}
        if gf == pf:
            continue
        if gf and not pf:
            out.append(f"{f}_missed")
        elif pf and not gf:
            out.append(f"{f}_hallucinated")
        else:
            out.append(f"{f}_wrong")
    return out


def score(golds: list[dict], raw_preds: list[str]) -> dict:
    n = len(golds)
    valid = 0
    tp = fp = fn = 0
    per_field = {f: [0, 0, 0] for f in SLOT_FIELDS}
    exact = 0
    gi, pi = [], []
    errs = Counter()
    examples: dict[str, list] = {}
    for idx, (g, raw) in enumerate(zip(golds, raw_preds)):
        pd, err = pred_to_dict(raw)
        if pd is not None:
            valid += 1
        gi.append(g["intent"])
        pi.append(pd["intent"] if pd else "__invalid__")
        G, P = slot_items(g), slot_items(pd)
        tp += len(G & P); fp += len(P - G); fn += len(G - P)
        for f in SLOT_FIELDS:
            Gf = {x for x in G if x[0] == f}; Pf = {x for x in P if x[0] == f}
            per_field[f][0] += len(Gf & Pf); per_field[f][1] += len(Pf - Gf); per_field[f][2] += len(Gf - Pf)
        if pd is not None and canon(pd) == canon(g):
            exact += 1
        for e in error_types(g, pd, err):
            errs[e] += 1
            examples.setdefault(e, [])
            if len(examples[e]) < 2:
                examples[e].append({"idx": idx, "gold": g, "pred_raw": raw[:600]})
    slot = prf(tp, fp, fn)
    return {
        "n": n,
        "json_validity": valid / n,
        "intent_accuracy": sum(a == b for a, b in zip(gi, pi)) / n,
        "intent_macro_f1": macro_f1(gi, pi),
        "slot_micro_f1": slot["f1"], "slot_precision": slot["precision"], "slot_recall": slot["recall"],
        "exact_match": exact / n,
        "per_field_f1": {f: prf(*v)["f1"] for f, v in per_field.items()},
        "top_errors": [{"type": t, "count": c, "examples": examples[t]} for t, c in errs.most_common(3)],
    }


__all__ = ["score", "slot_items", "canon", "macro_f1", "prf", "error_types", "Enquiry"]
