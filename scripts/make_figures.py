"""Showcase figures for the README, generated from results/ and the test set (no hand-entered numbers)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from propintent.metrics import canon, pred_to_dict  # noqa: E402
from propintent.schema import INTENTS  # noqa: E402

OUT = ROOT / "showcase"
OUT.mkdir(exist_ok=True)
RES = json.loads((ROOT / "results" / "results.json").read_text(encoding="utf-8"))
S = RES["systems"]
IDS = list(S)
SHORT = {"A": "3B zero-shot", "B": "3B 5-shot", "C": "3B RAG 5-shot", "D": "3B QLoRA (ours)", "E": "32B 5-shot + JSON"}
BLUE, GREY, INK, MUTED = "#2f6fde", "#9aa5b1", "#1f2933", "#616e7c"

plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#cbd2d9", "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "font.family": "DejaVu Sans"})


def load_jsonl(p):
    return [json.loads(l) for l in open(p, encoding="utf-8")]


def hero():
    fig, ax = plt.subplots(figsize=(9, 5))
    costs = np.array([S[i]["cost_gbp_per_1k"] for i in IDS])
    sizes = 300 + 2600 * costs / costs.max()
    for i, s in zip(IDS, sizes):
        m = S[i]
        c = BLUE if i == "D" else GREY
        ax.scatter(m["latency_p50_ms"], m["slot_micro_f1"], s=s, color=c, alpha=0.85, edgecolor="white", lw=1.5, zorder=3)
        ax.annotate(f"{i}  {SHORT[i]}\nF1 {m['slot_micro_f1']:.3f} · {m['latency_p50_ms']:.0f} ms",
                    (m["latency_p50_ms"], m["slot_micro_f1"]), xytext=(14, -4 if i != "E" else -22),
                    textcoords="offset points", fontsize=9, color=INK if i == "D" else MUTED,
                    fontweight="bold" if i == "D" else "normal")
    ax.set_xlabel("Median latency per request (ms, lower is better)")
    ax.set_ylabel("Slot micro-F1 (higher is better)")
    ax.set_title("Accuracy vs latency on 400 held-out enquiries  (bubble size = energy cost per request)",
                 fontsize=11, color=INK, loc="left")
    ax.grid(alpha=0.25, zorder=0)
    ax.set_xlim(300, max(S[i]["latency_p50_ms"] for i in IDS) * 1.35)
    ax.set_ylim(min(S[i]["slot_micro_f1"] for i in IDS) - 0.04, 1.01)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT / "hero_accuracy_vs_latency.png", dpi=160)


def per_field():
    fields = list(next(iter(S.values()))["per_field_f1"])
    M = np.array([[S[i]["per_field_f1"][f] for f in fields] for i in IDS])
    fig, ax = plt.subplots(figsize=(10, 3.4))
    im = ax.imshow(M, cmap="Blues", vmin=0.3, vmax=1.0, aspect="auto")
    ax.set_xticks(range(len(fields)), [f.replace("_", "\n") for f in fields], fontsize=8.5)
    ax.set_yticks(range(len(IDS)), [f"{i}  {SHORT[i]}" for i in IDS])
    for r in range(M.shape[0]):
        for c in range(M.shape[1]):
            ax.text(c, r, f"{M[r, c]:.2f}", ha="center", va="center", fontsize=8.5,
                    color="white" if M[r, c] > 0.75 else INK)
    ax.set_title("Per-field F1 by system", fontsize=11, color=INK, loc="left")
    fig.colorbar(im, ax=ax, fraction=0.025, pad=0.01)
    fig.tight_layout()
    fig.savefig(OUT / "per_field_f1.png", dpi=160)


def confusion():
    test = load_jsonl(ROOT / "data" / "test.jsonl")
    gold = [r["label"]["intent"] for r in test]
    labels = INTENTS + ["invalid"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    for ax, sid in zip(axes, ["A", "D"]):
        preds = [pred_to_dict(p["raw"])[0] for p in load_jsonl(ROOT / "results" / "preds" / f"{sid}.jsonl")]
        P = [p["intent"] if p else "invalid" for p in preds]
        M = np.zeros((len(INTENTS), len(labels)))
        for g, p in zip(gold, P):
            M[INTENTS.index(g), labels.index(p)] += 1
        Mn = M / M.sum(1, keepdims=True)
        ax.imshow(Mn, cmap="Blues", vmin=0, vmax=1)
        ax.set_xticks(range(len(labels)), [l.replace("_", "\n") for l in labels], fontsize=7.5)
        ax.set_yticks(range(len(INTENTS)), INTENTS, fontsize=8)
        for r in range(Mn.shape[0]):
            for c in range(Mn.shape[1]):
                if M[r, c]:
                    ax.text(c, r, int(M[r, c]), ha="center", va="center", fontsize=8,
                            color="white" if Mn[r, c] > 0.5 else INK)
        ax.set_title(f"{sid}: {SHORT[sid]}  (intent acc {S[sid]['intent_accuracy']*100:.1f}%)", fontsize=10,
                     color=INK, loc="left")
        ax.set_xlabel("predicted"); ax.set_ylabel("gold")
    fig.tight_layout()
    fig.savefig(OUT / "intent_confusion_A_vs_D.png", dpi=160)


def example():
    """A real test item the fine-tuned model got exactly right, with many fields filled."""
    test = load_jsonl(ROOT / "data" / "test.jsonl")
    preds = load_jsonl(ROOT / "results" / "preds" / "D.jsonl")
    best = None
    for r, p in zip(test, preds):
        pd, _ = pred_to_dict(p["raw"])
        if pd is None or canon(pd) != canon(r["label"]) or len(r["text"]) > 230 or "\n" in r["text"]:
            continue
        n = sum(v not in (None, [], "unknown") for v in r["label"].values())
        if best is None or n > best[0]:
            best = (n, r, pd, p["latency_s"])
    _, r, pd, lat = best
    shown = {k: v for k, v in pd.items()}
    js = json.dumps(shown, indent=2, ensure_ascii=False)
    import textwrap
    msg = "\n".join(textwrap.wrap(r["text"], 46))
    fig = plt.figure(figsize=(11, 3.9))
    fig.patch.set_facecolor("white")
    ax1 = fig.add_axes([0.01, 0.03, 0.40, 0.94]); ax2 = fig.add_axes([0.47, 0.03, 0.52, 0.94])
    fig.text(0.44, 0.5, "→", fontsize=26, color=BLUE, ha="center", va="center")
    for ax in (ax1, ax2):
        ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_edgecolor("#cbd2d9")
    ax1.set_facecolor("#f5f7fa"); ax2.set_facecolor("#0f1720")
    ax1.text(0.05, 0.95, f"Incoming message  (today: {r['today']}, {r['weekday']})", fontsize=10, color=MUTED,
             va="top", transform=ax1.transAxes)
    ax1.text(0.05, 0.86, msg, fontsize=11, color=INK, va="top", transform=ax1.transAxes, family="DejaVu Sans",
             linespacing=1.5)
    ax2.text(0.04, 0.96, f"PropIntent (QLoRA 3B) → validated JSON   {lat*1000:.0f} ms", fontsize=10, color="#9fb3c8",
             va="top", transform=ax2.transAxes)
    ax2.text(0.04, 0.86, js, fontsize=8.6, color="#e4e7eb", va="top", transform=ax2.transAxes,
             family="DejaVu Sans Mono", linespacing=1.2)
    fig.savefig(OUT / "example_extraction.png", dpi=160)
    return r["id"]


if __name__ == "__main__":
    hero(); per_field(); confusion()
    print("example:", example())
    for p in ["chart.png", "loss_curve.png"]:
        (OUT / p).write_bytes((ROOT / "results" / p).read_bytes())
    print("figures:", sorted(x.name for x in OUT.iterdir()))
