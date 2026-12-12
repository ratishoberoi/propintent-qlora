"""Merge the LoRA adapter into the bf16 base model (input for GGUF conversion)."""
import sys
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
out = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "outputs" / "merged"
base = "Qwen/Qwen2.5-3B-Instruct"
model = AutoModelForCausalLM.from_pretrained(base, torch_dtype=torch.bfloat16, device_map="cpu")
model = PeftModel.from_pretrained(model, str(ROOT / "outputs" / "adapter")).merge_and_unload()
model.save_pretrained(out, safe_serialization=True)
# Copy the original tokenizer files: transformers 5's save_pretrained writes a tokenizer_config
# that older transformers (used by llama.cpp's converter) cannot read.
import shutil
from huggingface_hub import snapshot_download
snap = Path(snapshot_download(base, allow_patterns=["tokenizer*", "vocab.json", "merges.txt"]))
for f in ["tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt"]:
    shutil.copy(snap / f, out / f)
print("merged ->", out)
