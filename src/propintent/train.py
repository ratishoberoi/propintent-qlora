"""QLoRA fine-tuning with Unsloth + TRL SFTTrainer (completion-only loss)."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="Qwen/Qwen2.5-3B-Instruct")
    ap.add_argument("--data", default=str(ROOT / "data"))
    ap.add_argument("--out", default=str(ROOT / "outputs" / "adapter"))
    ap.add_argument("--results", default=str(ROOT / "results"))
    ap.add_argument("--epochs", type=float, default=3)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--max_seq_len", type=int, default=1024)
    ap.add_argument("--max_steps", type=int, default=-1, help="smoke tests only")
    ap.add_argument("--seed", type=int, default=3407)
    args = ap.parse_args()

    import unsloth  # noqa: F401  (must be imported before transformers / trl)
    import torch
    from datasets import load_dataset
    from transformers import EarlyStoppingCallback
    from trl import SFTConfig, SFTTrainer
    from unsloth import FastLanguageModel
    from unsloth.chat_templates import train_on_responses_only

    results = Path(args.results)
    results.mkdir(parents=True, exist_ok=True)

    model, tok = FastLanguageModel.from_pretrained(
        model_name=args.base, max_seq_length=args.max_seq_len, load_in_4bit=True, dtype=None,
        use_exact_model_name=True)  # quantise the official checkpoint to NF4 on load (no unsloth/ mirror)
    model = FastLanguageModel.get_peft_model(
        model, r=16, lora_alpha=32, lora_dropout=0.05, bias="none",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        use_gradient_checkpointing="unsloth", random_state=args.seed)

    ds = load_dataset("json", data_files={"train": f"{args.data}/train.jsonl", "val": f"{args.data}/val.jsonl"})

    def fmt(batch):
        return {"text": [tok.apply_chat_template(m, tokenize=False) for m in batch["messages"]]}

    ds = ds.map(fmt, batched=True, remove_columns=ds["train"].column_names)

    cfg = SFTConfig(
        output_dir=str(ROOT / "outputs" / "checkpoints"), dataset_text_field="text",
        # 4 x 4 = effective batch 16. (8 x 2 overflowed 32 GB VRAM on Windows/WSL -> shared-memory spill, ~10x slower)
        max_length=args.max_seq_len, per_device_train_batch_size=4, gradient_accumulation_steps=4,
        per_device_eval_batch_size=4, num_train_epochs=args.epochs, max_steps=args.max_steps,
        learning_rate=args.lr, lr_scheduler_type="cosine", warmup_ratio=0.03, weight_decay=0.0,
        optim="adamw_8bit", logging_steps=10, eval_strategy="steps", eval_steps=50,
        save_strategy="steps", save_steps=50, save_total_limit=2, load_best_model_at_end=True,
        metric_for_best_model="eval_loss", greater_is_better=False, bf16=True, seed=args.seed,
        report_to="none", packing=False)
    trainer = SFTTrainer(model=model, processing_class=tok, train_dataset=ds["train"],
                         eval_dataset=ds["val"], args=cfg,
                         callbacks=[EarlyStoppingCallback(early_stopping_patience=4)])
    # mask the prompt: loss only on the assistant JSON
    trainer = train_on_responses_only(trainer, instruction_part="<|im_start|>user\n",
                                      response_part="<|im_start|>assistant\n")

    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    trainer.train()
    wall = time.time() - t0

    model.save_pretrained(args.out)
    tok.save_pretrained(args.out)

    hist = trainer.state.log_history
    with open(results / "train_log.jsonl", "w") as f:
        for h in hist:
            f.write(json.dumps(h) + "\n")
    meta = {
        "base_model": args.base, "gpu": torch.cuda.get_device_name(0),
        "train_examples": len(ds["train"]), "val_examples": len(ds["val"]),
        "epochs_config": args.epochs, "global_steps": trainer.state.global_step,
        "best_checkpoint": Path(trainer.state.best_model_checkpoint).name if trainer.state.best_model_checkpoint else None,
        "best_eval_loss": trainer.state.best_metric,
        "wall_clock_train_seconds": round(wall, 1),
        "peak_vram_gb": round(torch.cuda.max_memory_reserved() / 1024**3, 2),
        "lora": {"r": 16, "alpha": 32, "dropout": 0.05, "quant": "4-bit NF4"},
        "lr": args.lr, "effective_batch": 16, "max_seq_len": args.max_seq_len,
    }
    (results / "train_meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))
    plot_losses(hist, results / "loss_curve.png")


def plot_losses(hist, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    tr = [(h["step"], h["loss"]) for h in hist if "loss" in h]
    ev = [(h["step"], h["eval_loss"]) for h in hist if "eval_loss" in h]
    plt.figure(figsize=(6, 3.5))
    if tr:
        plt.plot(*zip(*tr), label="train loss")
    if ev:
        plt.plot(*zip(*ev), marker="o", label="val loss")
    plt.xlabel("step"); plt.ylabel("loss"); plt.title("QLoRA training (completion-only loss)")
    plt.legend(); plt.tight_layout(); plt.savefig(path, dpi=150)


if __name__ == "__main__":
    main()
