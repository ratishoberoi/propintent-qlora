---
title: PropIntent
emoji: 🏠
colorFrom: blue
colorTo: indigo
sdk: gradio
sdk_version: 6.33.0
python_version: "3.12"
app_file: app.py
pinned: false
license: other
short_description: UK property enquiries to validated JSON with a 3B model
models:
- oberoi12/Llama-PropIntent-Qwen2.5-3B-GGUF
- oberoi12/Llama-PropIntent-Qwen2.5-3B-QLoRA
datasets:
- oberoi12/propintent-enquiries
---

# PropIntent demo

Paste a UK property enquiry and get structured JSON (intent, budget, location, bedrooms, move-in date, pets,
viewing windows, questions), validated against a Pydantic schema.

Runs [Llama-PropIntent-Qwen2.5-3B-GGUF](https://huggingface.co/oberoi12/Llama-PropIntent-Qwen2.5-3B-GGUF) (Q4_K_M) with llama.cpp on CPU.
Code and benchmark: [github.com/ratishoberoi/propintent-qlora](https://github.com/ratishoberoi/propintent-qlora).

Built with Qwen (Qwen Research License, non-commercial) · Built with Llama.
