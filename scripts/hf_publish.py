"""Publish the adapter (model repo) and the synthetic dataset to the Hugging Face Hub.

Cards are generated from results/*.json so every number matches the GitHub results.
Usage: python scripts/hf_publish.py [--user oberoi12] [--what model,dataset] [--dry-run]
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from propintent.prompts import SYSTEM_PROMPT  # noqa: E402

GITHUB = "https://github.com/ratishoberoi/propintent-qlora"
MODEL_NAME = "Llama-PropIntent-Qwen2.5-3B-QLoRA"
GGUF_NAME = "Llama-PropIntent-Qwen2.5-3B-GGUF"
DATASET_NAME = "propintent-enquiries"
SPACE_NAME = "propintent"
QWEN_NOTICE = ('Qwen is licensed under the Qwen RESEARCH LICENSE AGREEMENT, Copyright (c) Alibaba Cloud. '
               'All Rights Reserved.')
QWEN_LICENSE = next((Path.home() / ".cache/huggingface/hub/models--Qwen--Qwen2.5-3B-Instruct/snapshots").glob("*/LICENSE"))
LLAMA_LICENSE = next((Path.home() / ".cache/huggingface/hub/models--hugging-quants--Meta-Llama-3.1-8B-Instruct-AWQ-INT4/snapshots").glob("*/LICENSE"))

RES = json.loads((ROOT / "results/results.json").read_text(encoding="utf-8"))
S = RES["systems"]
T = RES["training"]
GG = json.loads((ROOT / "results/gguf_eval.json").read_text())


def results_table() -> str:
    rows = ["| System | JSON valid | Intent acc | Slot micro-F1 | Exact match | p50 latency |",
            "|---|---:|---:|---:|---:|---:|"]
    names = {"A": "Qwen2.5-3B-Instruct, zero-shot", "B": "Qwen2.5-3B-Instruct, 5-shot",
             "C": "Qwen2.5-3B-Instruct, retrieved 5-shot", "D": "**This adapter (zero-shot)**",
             "E": "Qwen2.5-32B-Instruct-AWQ, 5-shot + JSON-schema decoding"}
    for k in "ABCDE":
        m = S[k]
        b = "**" if k == "D" else ""
        rows.append(f"| {names[k]} | {b}{m['json_validity']*100:.1f}%{b} | {b}{m['intent_accuracy']*100:.1f}%{b} | "
                    f"{b}{m['slot_micro_f1']:.3f}{b} | {b}{m['exact_match']*100:.1f}%{b} | {m['latency_p50_ms']:.0f} ms |")
    return "\n".join(rows)


NOTICE = f"""{QWEN_NOTICE}

This repository contains a LoRA adapter (a modification / derivative work) trained on top of
Qwen/Qwen2.5-3B-Instruct. The adapter weights were created by fine-tuning; the base model files were not modified.
Built with Qwen.

The training data was generated with Meta Llama 3.1 (Llama 3.1 Community License). Built with Llama.
"""


def model_card(user: str) -> str:
    d, e, a = S["D"], S["E"], S["A"]
    return f"""---
license: other
license_name: qwen-research
license_link: https://huggingface.co/Qwen/Qwen2.5-3B-Instruct/blob/main/LICENSE
base_model: Qwen/Qwen2.5-3B-Instruct
library_name: peft
pipeline_tag: text-generation
language:
- en
tags:
- lora
- qlora
- peft
- unsloth
- trl
- structured-extraction
- information-extraction
- json
- proptech
- real-estate
datasets:
- {user}/{DATASET_NAME}
---

# {MODEL_NAME}

**A QLoRA adapter for `Qwen2.5-3B-Instruct` that turns UK property enquiries (WhatsApp / email style) into strict, Pydantic-validated JSON.**

> **Built with Qwen** · **Built with Llama**. Non-commercial (research / evaluation) use only, per the Qwen Research License of the base model.

📦 Code & full benchmark: [{GITHUB}]({GITHUB}) · 🗂️ Dataset: [{user}/{DATASET_NAME}](https://huggingface.co/datasets/{user}/{DATASET_NAME}) · 🖥️ GGUF: [{user}/{GGUF_NAME}](https://huggingface.co/{user}/{GGUF_NAME}) · 🔎 Showcase: [{user}/{SPACE_NAME}](https://huggingface.co/spaces/{user}/{SPACE_NAME})

## What it does

Input:

```text
Today: 2027-03-15 (Monday)
Message:
Offer 3,550 p/m on the 1-bed in Glasgow. Looking to moove in 8 February. No pets btw. Are bills included?
```

Output:

```json
{{"intent": "make_offer", "listing_type": "rent", "budget_min": 3550, "budget_max": 3550, "budget_period": "month",
 "location": "Glasgow", "bedrooms_min": 1, "move_in_date": "2028-02-08", "pets": false,
 "viewing_windows": [], "questions": ["Are bills included?"]}}
```

Fields: `intent` (book_viewing · ask_question · make_offer · request_callback · cancel_viewing · general_enquiry), `listing_type`, `budget_min/max/period`, `location`, `bedrooms_min`, `move_in_date` (relative dates resolved against the "Today" line), `pets`, `viewing_windows`, `questions`.

## Results

Same 400 held-out test enquiries for every system, same system prompt, greedy decoding.

{results_table()}

Compared with the 32B prompted model, this adapter is **{e['latency_p50_ms']/d['latency_p50_ms']:.1f}x faster** at the median
and scores **+{(d['slot_micro_f1']-e['slot_micro_f1'])*100:.1f}** slot-F1 points higher. Compared with its own base model it adds
**+{(d['slot_micro_f1']-a['slot_micro_f1'])*100:.1f}** slot-F1 points and goes from {a['json_validity']*100:.1f}% to {d['json_validity']*100:.1f}% valid JSON.
Full per-field scores and error analysis: [results.md]({GITHUB}/blob/master/results/results.md).

## Usage

The model was trained with a fixed system prompt (schema + labelling rules), included here as `system_prompt.txt`. Always send it.

### transformers + peft

```python
import json
from huggingface_hub import hf_hub_download
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

repo = "{user}/{MODEL_NAME}"
system_prompt = open(hf_hub_download(repo, "system_prompt.txt")).read()

tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-3B-Instruct")
model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-3B-Instruct", torch_dtype="auto", device_map="auto")
model = PeftModel.from_pretrained(model, repo)

msg = "hiya can I see the 2 bed in Clapham sat morning? budget £1.2k pcm, got a dog. is parking included?"
messages = [{{"role": "system", "content": system_prompt}},
            {{"role": "user", "content": f"Today: 2027-01-12 (Tuesday)\\nMessage:\\n{{msg}}"}}]
inputs = tok.apply_chat_template(messages, add_generation_prompt=True, return_tensors="pt",
                                 return_dict=True).to(model.device)
out = model.generate(**inputs, max_new_tokens=384, do_sample=False)
print(json.loads(tok.decode(out[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True)))
```

### vLLM (OpenAI-compatible server)

```bash
vllm serve Qwen/Qwen2.5-3B-Instruct --enable-lora --max-lora-rank 16 \\
  --lora-modules propintent={user}/{MODEL_NAME}
```

Then call `/v1/chat/completions` with `"model": "propintent"` and the same two messages.

### Laptop / CPU

Use the merged 4-bit GGUF: [{user}/{GGUF_NAME}](https://huggingface.co/{user}/{GGUF_NAME}) (llama.cpp, Ollama, LM Studio).
On the same 400 test items it scores {GG['slot_micro_f1']:.3f} slot F1 with {GG['json_validity']*100:.1f}% valid JSON on CPU.

## Training

| Setting | Value |
|---|---|
| Base model | Qwen/Qwen2.5-3B-Instruct, 4-bit NF4 (QLoRA) |
| LoRA | r=16, alpha=32, dropout=0.05, q/k/v/o/gate/up/down projections |
| Data | {T['train_examples']} train / {T['val_examples']} val synthetic enquiries ([dataset](https://huggingface.co/datasets/{user}/{DATASET_NAME})) |
| Objective | SFT on completions only (prompt tokens masked), Unsloth + TRL `SFTTrainer` |
| Optimiser | AdamW 8-bit, LR 2e-4, cosine, 3% warmup, effective batch 16, 3 epochs, max length 1024 |
| Selection | best checkpoint by validation loss ({T['best_eval_loss']:.4f}) |
| Hardware | 1x {T['gpu']}, {T['wall_clock_train_seconds']/60:.1f} min wall-clock, {T['peak_vram_gb']} GB peak VRAM |

## Limitations

- Trained and evaluated on synthetic enquiries; accuracy on real inbox traffic will be lower.
- Single domain (UK property) and a single fixed schema.
- The labelling conventions (intent precedence, budget semantics, date resolution) are defined in the system prompt; the model learned these specific conventions.
- English only.

## Licence

- Base model: [Qwen Research License](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct/blob/main/LICENSE), **non-commercial use only**. See `LICENSE` and `NOTICE` in this repo. **Built with Qwen.**
- Training data generated with Meta Llama 3.1 under the [Llama 3.1 Community License](https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct/blob/main/LICENSE). See `LICENSE-LLAMA-3.1`. **Built with Llama.**

## Author

**Ratish Oberoi**
"""


def dataset_card(user: str) -> str:
    gen = json.loads((ROOT / "data/generation_log.json").read_text())
    ded = json.loads((ROOT / "data/dedupe_log.json").read_text())
    return f"""---
license: llama3.1
language:
- en
task_categories:
- text-generation
- token-classification
tags:
- synthetic
- structured-extraction
- information-extraction
- json
- proptech
- real-estate
pretty_name: PropIntent Enquiries
size_categories:
- 1K<n<10K
configs:
- config_name: default
  data_files:
  - split: train
    path: data/train.jsonl
  - split: validation
    path: data/val.jsonl
  - split: test
    path: data/test.jsonl
---

# PropIntent Enquiries

**3,700 synthetic UK property enquiries (WhatsApp / email style), each with a gold structured-JSON label.**

Used to train and evaluate [{user}/{MODEL_NAME}](https://huggingface.co/{user}/{MODEL_NAME}).
Code: [{GITHUB}]({GITHUB}). **Built with Llama.**

| Split | Rows |
|---|---:|
| train | {ded['train']['final']} |
| validation | {ded['val']['final']} |
| test | {ded['test']['final']} |

## Fields

- `text`: the enquiry message (typos, slang and emojis included)
- `today`, `weekday`: the reference date for resolving relative dates ("next Friday", "end of March")
- `label`: gold JSON with `intent`, `listing_type`, `budget_min`, `budget_max`, `budget_period`, `location`, `bedrooms_min`, `move_in_date`, `pets`, `viewing_windows`, `questions`
- `messages`: the same example in chat format (system / user / assistant), ready for SFT
- `sparse`: true for the ~20% of messages with most fields missing

## How it was built

1. **Label first.** The gold JSON is sampled programmatically, covering all 6 intents, sale and rent, budgets like "£1.2k pcm" / "under 400k" / "£550 pw", relative dates, viewing slots, pets and questions.
2. Every fact is rendered as an exact phrase, and `Llama-3.1-8B-Instruct` writes a natural message that must contain each phrase verbatim.
3. **Faithfulness checks** reject messages that drop a phrase or add an unlabelled fact: an extra number, weekday, place, pet, bedroom count, question, a leaked listing type, or an intent conflict.
   Train rejections: {sum(gen['train']['rejected_by_checks'].values())} rejected / {gen['train']['kept']} kept.
4. Typos are injected outside the protected phrases.
5. Every label is validated with Pydantic ({gen['train']['invalid_gold_labels_dropped']} invalid).
6. **Test is generated separately** (different seed, a different writer prompt, and 20 locations and 8 questions unseen in train), then de-duplicated against train and val with exact match, MinHash (Jaccard ≥ 0.8) and `bge-small` cosine > 0.92.
7. 50 random test items were **manually reviewed**; systematic issues were fixed in the generator and data ([review notes]({GITHUB}/blob/master/data/manual_review.md)).

## Limitations

- Synthetic: cleaner and more formulaic than real inbox traffic.
- Intent mix in train is imbalanced (`book_viewing` 6%, `cancel_viewing` 28%).
- English, UK property domain only.

## Licence

Messages were generated with Meta Llama 3.1 and are distributed under the [Llama 3.1 Community License](https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct/blob/main/LICENSE) terms (see `LICENSE-LLAMA-3.1`). **Built with Llama.**
Note: per that licence, an AI model trained on this data and distributed must include "Llama" at the beginning of its name.
No real person, company or customer data is included.

## Author

**Ratish Oberoi**
"""


def gguf_card(user: str) -> str:
    g = json.loads((ROOT / "results/gguf_eval.json").read_text())
    d = S["D"]
    return f"""---
license: other
license_name: qwen-research
license_link: https://huggingface.co/Qwen/Qwen2.5-3B-Instruct/blob/main/LICENSE
base_model: {user}/{MODEL_NAME}
base_model_relation: quantized
pipeline_tag: text-generation
language:
- en
tags:
- gguf
- llama.cpp
- ollama
- structured-extraction
- json
- proptech
---

# {GGUF_NAME}

4-bit **GGUF** of [{user}/{MODEL_NAME}](https://huggingface.co/{user}/{MODEL_NAME}): the PropIntent LoRA merged into
`Qwen2.5-3B-Instruct`, then quantised with llama.cpp. It runs on a laptop CPU with llama.cpp, Ollama or LM Studio.

> **Built with Qwen** · **Built with Llama**. Non-commercial (research / evaluation) use only, per the Qwen Research License.

📦 Code: [{GITHUB}]({GITHUB}) · 🔎 Showcase: [{user}/{SPACE_NAME}](https://huggingface.co/spaces/{user}/{SPACE_NAME})

| File | Quant | Size |
|---|---|---:|
| `Llama-PropIntent-Qwen2.5-3B-Q4_K_M.gguf` | Q4_K_M | 1.84 GiB |

## Accuracy after quantisation

Same {g['n']} held-out test enquiries and metrics as the main benchmark, greedy decoding, llama.cpp on CPU:

| Model | JSON valid | Intent acc | Slot micro-F1 | Exact match |
|---|---:|---:|---:|---:|
| LoRA adapter, bf16 (vLLM, GPU) | {d['json_validity']*100:.1f}% | {d['intent_accuracy']*100:.1f}% | {d['slot_micro_f1']:.3f} | {d['exact_match']*100:.1f}% |
| **This GGUF, Q4_K_M (llama.cpp, CPU)** | **{g['json_validity']*100:.1f}%** | **{g['intent_accuracy']*100:.1f}%** | **{g['slot_micro_f1']:.3f}** | **{g['exact_match']*100:.1f}%** |

## Usage

The model was trained with a fixed system prompt (schema + labelling rules): use `system_prompt.txt` from this repo,
and send the user turn as `Today: YYYY-MM-DD (Weekday)\\nMessage:\\n<enquiry>`.

### llama.cpp

```bash
llama-server -hf {user}/{GGUF_NAME}:Q4_K_M -c 4096
```

Then call the OpenAI-compatible `/v1/chat/completions` endpoint with the system prompt and the user turn.

### Ollama

```bash
ollama run hf.co/{user}/{GGUF_NAME}:Q4_K_M
```

In Ollama, set the system prompt with `/set system` (paste `system_prompt.txt`) or pass it as the `system` message through the API.

### Python (llama-cpp-python)

```python
from huggingface_hub import hf_hub_download
from llama_cpp import Llama

repo = "{user}/{GGUF_NAME}"
llm = Llama(model_path=hf_hub_download(repo, "Llama-PropIntent-Qwen2.5-3B-Q4_K_M.gguf"), n_ctx=2048)
system_prompt = open(hf_hub_download(repo, "system_prompt.txt")).read()
out = llm.create_chat_completion([
    {{"role": "system", "content": system_prompt}},
    {{"role": "user", "content": "Today: 2027-01-12 (Tuesday)\\nMessage:\\nhiya can I see the 2 bed in Clapham sat morning? budget £1.2k pcm, got a dog"}},
], temperature=0, max_tokens=384)
print(out["choices"][0]["message"]["content"])
```

## Licence

- Derived from Qwen2.5-3B-Instruct: [Qwen Research License](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct/blob/main/LICENSE), **non-commercial use only**. See `LICENSE` and `NOTICE`. **Built with Qwen.**
- Fine-tuning data generated with Meta Llama 3.1: [Llama 3.1 Community License](https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct/blob/main/LICENSE), see `LICENSE-LLAMA-3.1`. **Built with Llama.**

## Author

**Ratish Oberoi**
"""


GGUF_NOTICE = f"""{QWEN_NOTICE}

This file is a modified version of Qwen/Qwen2.5-3B-Instruct: a LoRA adapter was merged into the weights and the
result was converted to GGUF and quantised to Q4_K_M with llama.cpp. Built with Qwen.

The fine-tuning data was generated with Meta Llama 3.1 (Llama 3.1 Community License). Built with Llama.
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--user", default="oberoi12")
    ap.add_argument("--what", default="model,dataset")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    from huggingface_hub import HfApi

    api = HfApi()
    stage = ROOT / "outputs" / "hf_stage"
    shutil.rmtree(stage, ignore_errors=True)

    if "model" in args.what:
        m = stage / "model"
        m.mkdir(parents=True)
        for f in ["adapter_config.json", "adapter_model.safetensors", "tokenizer.json", "tokenizer_config.json",
                  "chat_template.jinja"]:
            shutil.copy(ROOT / "outputs/adapter" / f, m / f)
        (m / "README.md").write_text(model_card(args.user), encoding="utf-8")
        (m / "system_prompt.txt").write_text(SYSTEM_PROMPT, encoding="utf-8")
        (m / "NOTICE").write_text(NOTICE, encoding="utf-8")
        shutil.copy(QWEN_LICENSE, m / "LICENSE")
        shutil.copy(LLAMA_LICENSE, m / "LICENSE-LLAMA-3.1")
        for f in ["results.json", "train_meta.json"]:
            shutil.copy(ROOT / "results" / f, m / f)
        repo = f"{args.user}/{MODEL_NAME}"
        print("model files:", sorted(p.name for p in m.iterdir()))
        if not args.dry_run:
            api.create_repo(repo, repo_type="model", exist_ok=True, private=False)
            api.upload_folder(repo_id=repo, folder_path=str(m), repo_type="model",
                              commit_message="Add PropIntent QLoRA adapter, model card, licences")
            print("uploaded", f"https://huggingface.co/{repo}")

    if "gguf" in args.what:
        g = stage / "gguf"
        g.mkdir(parents=True)
        q4 = ROOT / "outputs/gguf/Llama-PropIntent-Qwen2.5-3B-Q4_K_M.gguf"
        (g / q4.name).symlink_to(q4)  # avoid copying 1.8 GB
        (g / "README.md").write_text(gguf_card(args.user), encoding="utf-8")
        (g / "system_prompt.txt").write_text(SYSTEM_PROMPT, encoding="utf-8")
        (g / "NOTICE").write_text(GGUF_NOTICE, encoding="utf-8")
        shutil.copy(QWEN_LICENSE, g / "LICENSE")
        shutil.copy(LLAMA_LICENSE, g / "LICENSE-LLAMA-3.1")
        shutil.copy(ROOT / "results/gguf_eval.json", g / "gguf_eval.json")
        repo = f"{args.user}/{GGUF_NAME}"
        print("gguf files:", sorted(p.name for p in g.iterdir()))
        if not args.dry_run:
            api.create_repo(repo, repo_type="model", exist_ok=True, private=False)
            api.upload_folder(repo_id=repo, folder_path=str(g), repo_type="model",
                              commit_message="Add Q4_K_M GGUF, model card, licences")
            print("uploaded", f"https://huggingface.co/{repo}")

    if "static" in args.what:  # free static showcase Space (no inference; saved benchmark predictions)
        repo = f"{args.user}/{SPACE_NAME}"
        if not args.dry_run:
            api.create_repo(repo, repo_type="space", space_sdk="static", exist_ok=True, private=False)
            api.upload_folder(repo_id=repo, folder_path=str(ROOT / "static_space"), repo_type="space",
                              commit_message="PropIntent showcase: benchmark results and test-set explorer")
            print("uploaded", f"https://huggingface.co/spaces/{repo}")

    if "space" in args.what.split(","):  # Gradio demo (needs Hugging Face PRO for CPU hosting)
        repo = f"{args.user}/{SPACE_NAME}"
        sp = ROOT / "space"
        shutil.copy(QWEN_LICENSE, sp / "LICENSE-QWEN")
        print("space files:", sorted(p.name for p in sp.iterdir() if p.is_file()))
        if not args.dry_run:
            api.create_repo(repo, repo_type="space", space_sdk="gradio", exist_ok=True, private=False)
            api.upload_folder(repo_id=repo, folder_path=str(sp), repo_type="space",
                              ignore_patterns=["__pycache__/*", "*.pyc"],
                              commit_message="PropIntent demo (Gradio + llama.cpp, CPU)")
            print("uploaded", f"https://huggingface.co/spaces/{repo}")

    if "dataset" in args.what:
        dset = stage / "dataset"
        (dset / "data").mkdir(parents=True)
        for s in ["train", "val", "test"]:
            shutil.copy(ROOT / f"data/{s}.jsonl", dset / f"data/{s}.jsonl")
        (dset / "README.md").write_text(dataset_card(args.user), encoding="utf-8")
        shutil.copy(LLAMA_LICENSE, dset / "LICENSE-LLAMA-3.1")
        for f in ["generation_log.json", "dedupe_log.json", "manual_review.md"]:
            shutil.copy(ROOT / "data" / f, dset / f)
        repo = f"{args.user}/{DATASET_NAME}"
        print("dataset files:", sorted(str(p.relative_to(dset)) for p in dset.rglob("*") if p.is_file()))
        if not args.dry_run:
            api.create_repo(repo, repo_type="dataset", exist_ok=True, private=False)
            api.upload_folder(repo_id=repo, folder_path=str(dset), repo_type="dataset",
                              commit_message="Add PropIntent synthetic enquiries dataset")
            print("uploaded", f"https://huggingface.co/datasets/{repo}")


if __name__ == "__main__":
    main()
