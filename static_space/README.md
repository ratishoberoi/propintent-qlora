---
title: PropIntent
emoji: 🏠
colorFrom: blue
colorTo: indigo
sdk: static
app_file: index.html
pinned: false
license: other
short_description: Fine-tuned 3B vs 32B on property enquiry extraction
models:
- oberoi12/Llama-PropIntent-Qwen2.5-3B-QLoRA
- oberoi12/Llama-PropIntent-Qwen2.5-3B-GGUF
datasets:
- oberoi12/propintent-enquiries
---

# PropIntent showcase

Explore all 400 held-out test enquiries: the gold label next to the outputs of the fine-tuned 3B, a prompted 32B
model and the base 3B, field by field, plus the benchmark results.

The outputs are the saved predictions from the benchmark run. Code: [github.com/ratishoberoi/propintent-qlora](https://github.com/ratishoberoi/propintent-qlora).

Built with Qwen · Built with Llama.
