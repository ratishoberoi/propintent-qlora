# PropIntent-QLoRA

**A QLoRA-fine-tuned 3B model that turns messy UK property enquiries into strict, validated JSON, and beats prompted models up to 10x its size.**

PropIntent reads WhatsApp- and email-style enquiries sent to estate and letting agents and extracts intent, budget, location, bedrooms, move-in date, pets, viewing slots and questions. The output is a Pydantic-validated JSON object that a CRM, booking system or agent workflow can use directly.

This is not a prompt wrapper. It is a small, specialised extraction model, benchmarked head to head against zero-shot, few-shot, retrieval-augmented few-shot, and a 32B instruction model with constrained decoding.

![Accuracy vs latency](showcase/hero_accuracy_vs_latency.png)

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.14-EE4C2C?logo=pytorch&logoColor=white)
![Unsloth](https://img.shields.io/badge/Unsloth-QLoRA-6C47FF)
![TRL](https://img.shields.io/badge/HF%20TRL-SFTTrainer-FFD21E?logo=huggingface&logoColor=black)
![vLLM](https://img.shields.io/badge/vLLM-serving-30A2FF)
![FastAPI](https://img.shields.io/badge/FastAPI-API-009688?logo=fastapi&logoColor=white)
![Pydantic](https://img.shields.io/badge/Pydantic-v2-E92063?logo=pydantic&logoColor=white)
![MIT](https://img.shields.io/badge/License-MIT-green)

[![Model](https://img.shields.io/badge/%F0%9F%A4%97%20Model-QLoRA%20adapter-FFD21E)](https://huggingface.co/oberoi12/Llama-PropIntent-Qwen2.5-3B-QLoRA)
[![GGUF](https://img.shields.io/badge/%F0%9F%A4%97%20GGUF-Q4__K__M-FFD21E)](https://huggingface.co/oberoi12/Llama-PropIntent-Qwen2.5-3B-GGUF)
[![Dataset](https://img.shields.io/badge/%F0%9F%A4%97%20Dataset-3.7K%20enquiries-FFD21E)](https://huggingface.co/datasets/oberoi12/propintent-enquiries)
[![Showcase](https://img.shields.io/badge/%F0%9F%A4%97%20Showcase-explore%20results-FFD21E)](https://huggingface.co/spaces/oberoi12/propintent)
[![Collection](https://img.shields.io/badge/%F0%9F%A4%97%20Collection-PropIntent-FFD21E)](https://huggingface.co/collections/oberoi12/propintent-6b1cf14d6ab9f1ff8a621feb)

## Headline Results

<!-- HEADLINE:START -->
| Metric | **QLoRA 3B (ours)** | Base 3B, zero-shot | 32B, 5-shot + JSON decoding |
| --- | ---: | ---: | ---: |
| Slot micro-F1 | **0.978** | 0.754 | 0.925 |
| JSON validity | **100.0%** | 83.5% | 98.5% |
| Intent accuracy | **97.0%** | 51.7% | 86.8% |
| Exact match (whole object) | **87.2%** | 16.2% | 59.5% |
| Latency p50 | **549 ms** | 545 ms | 1289 ms |
| Throughput | **94.6 req/s** | 81.5 req/s | 9.6 req/s |
| Energy cost / 1K requests | **£0.0003** | £0.0004 | £0.0041 |

Against a prompted model about 10x its size, the fine-tuned 3B is **2.3x faster**, uses **13x less energy per request**, and is **+5.3 F1 points** more accurate. Trained in **13.4 minutes** on 3000 examples on a single RTX 5090; evaluated on 400 held-out enquiries.
<!-- HEADLINE:END -->

## Problem

Property agencies receive hundreds of enquiries a day across WhatsApp, email and portal forms:

> *"hiya can I see the 2 bed in Clapham sat morning? budget £1.2k pcm, got a dog 🐶 is parking included?"*

Before anyone can act on that message, someone has to answer:

- What does the sender want: to book a viewing, make an offer, cancel, get a callback, or just ask?
- Is it a sale or a rental, and what is the budget? ("£1.2k pcm", "under 400k", "£550 pw")
- Where, how many bedrooms, when do they want to move ("next Friday", "start of April"), and do they have pets?
- Which viewing slots work for them, and which questions need answering?

Today this is read and re-keyed by hand, or pushed through brittle regex rules, or sent to a large general-purpose LLM on every message. That is slow, inconsistent, and expensive at volume.

## Gap in Existing Approaches

| Approach | Strong at | Gap PropIntent targets |
| --- | --- | --- |
| Regex / rule-based parsers | Fast, predictable on fixed formats | Break on slang, typos, emojis, relative dates and free-form budgets. |
| Classic NER pipelines (e.g. spaCy) | Entity spans such as places and money | Don't resolve intent precedence, budget semantics or relative dates into a strict schema. |
| Prompted small LLM (zero / few-shot) | Cheap, flexible | Inconsistent labelling rules and invalid JSON; tends to invent fields. |
| Retrieval-augmented few-shot | Better examples per query | Longer prompts (lower throughput) and still not reliably schema-valid. |
| Large prompted LLM + constrained decoding | Strong general reasoning, valid JSON syntax | 2–3x slower and roughly 10x more energy per request, and still misses domain conventions. |

## Why PropIntent Exists

PropIntent is built around one belief:

> For a narrow, high-volume extraction task, a small model that has *learned the annotation rules* beats a big model that has only *read them*.

The project measures that claim instead of asserting it. All five systems answer the same 400 held-out enquiries with the same instructions, and every number in this README is produced by the evaluation pipeline.

## What Makes It Different

- **Strict, validated output.** Every prediction is parsed and checked against a Pydantic v2 schema with cross-field rules (for example, a budget must have a period). The fine-tuned model produces valid output on every test item.
- **Domain conventions learned, not prompted.** It learns intent precedence, offer amounts, weekly-to-monthly rent conversion, and relative and year-rollover dates from 3,000 supervised examples.
- **Label-first synthetic data.** The gold JSON is sampled first and the message is written around it, with automatic checks that reject any message adding or dropping a fact. Labels are correct by construction, then manually reviewed.
- **Leak-resistant evaluation.** The test set is generated with a different seed, prompt and vocabulary, then de-duplicated against train and validation (exact, MinHash and embedding similarity).
- **Production path included.** A LoRA adapter is served by vLLM behind a FastAPI `/extract` endpoint.

## Core Features

| Capability | What it answers |
| --- | --- |
| Intent classification | Book viewing, ask question, make offer, request callback, cancel viewing, or general enquiry, with a defined precedence for multi-intent messages. |
| Budget understanding | "£1.2k pcm", "1,500 a month", "between £350k and £400k", "offer £700 a week" become integer min/max values plus a period. |
| Date resolution | "next Friday", "in 3 weeks", "end of March", "15/03" become ISO dates relative to the message date. |
| Viewing slots | "Sat morning", "any afternoon", "this weekend" become structured day and time-of-day windows. |
| Question capture | Every question in the message, copied verbatim for an agent or bot to answer. |
| Schema validation | Pydantic v2 model with enums, ranges and cross-field rules; invalid output is rejected rather than passed downstream. |
| Serving API | `POST /extract` returns validated JSON and the request latency. |

## Example

A real held-out test message and the fine-tuned model's output:

![Example extraction](showcase/example_extraction.png)

## Screenshots

| Accuracy, latency, energy | Per-field F1 |
| --- | --- |
| ![Benchmark](showcase/chart.png) | ![Per-field F1](showcase/per_field_f1.png) |

| Intent confusion: base vs fine-tuned | Training curve |
| --- | --- |
| ![Intent confusion](showcase/intent_confusion_A_vs_D.png) | ![Loss curve](showcase/loss_curve.png) |

## Architecture

### End-to-end pipeline

```mermaid
flowchart LR
  Sampler["Label sampler<br/>(gold JSON first)"] --> Writer["Writer LLM<br/>Llama-3.1-8B via vLLM"]
  Writer --> Checks["Faithfulness checks<br/>phrases, numbers, days, places, ?"]
  Checks --> Noise["Typo / slang noise<br/>outside protected spans"]
  Noise --> Validate["Pydantic validation"]
  Validate --> Dedupe["De-duplication<br/>exact + MinHash + embeddings"]
  Dedupe --> Splits[("train 3,000<br/>val 300<br/>test 400")]
  Splits --> Train["QLoRA SFT<br/>Unsloth + TRL"]
  Train --> Adapter["LoRA adapter"]
  Splits --> Eval["Evaluation harness<br/>systems A–E"]
  Adapter --> Eval
  Eval --> Results["results.json<br/>tables, charts, error analysis"]
  Adapter --> Serve["vLLM + FastAPI /extract"]
```

### Synthetic data generation

```mermaid
flowchart TB
  A["Sample intent, listing type,<br/>budget, location, beds, date,<br/>pets, viewing slots, questions"] --> B["Render exact surface phrases<br/>'£1.2k pcm', 'next Friday', '2 bed'"]
  B --> C["Writer prompt: include every phrase verbatim,<br/>add no other facts, random style<br/>(WhatsApp / email / slang / emoji)"]
  C --> D{"Automatic checks"}
  D -- "missing phrase, extra number / day /<br/>place / question, intent conflict" --> R["Reject and resample"]
  D -- pass --> E["Inject typos outside protected spans"]
  E --> F["Gold JSON + message + chat format"]
  R --> A
```

### Systems under comparison

```mermaid
flowchart LR
  Msg["Enquiry + today's date"] --> Prompt["Shared system prompt<br/>schema + labelling rules"]
  Prompt --> A["A · Qwen2.5-3B<br/>zero-shot"]
  Prompt --> B["B · Qwen2.5-3B<br/>5 fixed examples"]
  Prompt --> C["C · Qwen2.5-3B<br/>5 retrieved examples (bge-small)"]
  Prompt --> D["D · Qwen2.5-3B + QLoRA<br/>zero-shot"]
  Prompt --> E["E · Qwen2.5-32B-AWQ<br/>5 examples + JSON-schema decoding"]
  A & B & C & D & E --> Score["Pydantic parse → metrics"]
```

### Serving

```mermaid
flowchart LR
  Client["CRM / chatbot / inbox"] -->|"POST /extract"| API["FastAPI"]
  API --> Prompt["Build prompt<br/>(schema + rules + date)"]
  Prompt --> VLLM["vLLM OpenAI server<br/>Qwen2.5-3B + LoRA adapter"]
  VLLM --> Parse["JSON extraction +<br/>Pydantic validation"]
  Parse -->|"valid"| Client
  Parse -->|"invalid → 422"| Client
```

## Validation Results

All five systems were evaluated on the same 400 held-out test enquiries. The table below is generated from [`results/results.json`](results/results.json).

<!-- RESULTS:START -->
| ID | System | JSON valid | Intent acc | Intent macro-F1 | Slot micro-F1 | Exact match | p50 latency | p95 latency | Throughput | £ electricity / 1K req |
|---|---|---|---|---|---|---|---|---|---|---|
| A | Base Qwen2.5-3B, zero-shot | 83.5% | 51.7% | 0.511 | 0.754 | 16.2% | 545 ms | 768 ms | 81.5 req/s | £0.0004 |
| B | Base Qwen2.5-3B, 5-shot (fixed) | 86.8% | 69.5% | 0.721 | 0.847 | 35.2% | 469 ms | 585 ms | 77.8 req/s | £0.0005 |
| C | Base Qwen2.5-3B, retrieved 5-shot (RAG few-shot) | 93.8% | 73.5% | 0.740 | 0.873 | 44.2% | 463 ms | 572 ms | 24.2 req/s | £0.0016 |
| **D** | **QLoRA fine-tuned Qwen2.5-3B, zero-shot (ours)** | 100.0% | 97.0% | 0.966 | **0.978** | 87.2% | 549 ms | 652 ms | 94.6 req/s | £0.0003 |
| E | Qwen2.5-32B-Instruct-AWQ, 5-shot + JSON-schema constrained decoding | 98.5% | 86.8% | 0.879 | 0.925 | 59.5% | 1289 ms | 1699 ms | 9.6 req/s | £0.0041 |

- **D vs A (same 3B model, prompted):** slot micro-F1 0.754 → 0.978, JSON validity 83.5% → 100.0%, exact match 16.2% → 87.2%.
- **D vs E (32B, 5-shot, constrained decoding):** slot micro-F1 0.978 vs 0.925; p50 latency 549 ms vs 1289 ms (2.3x); throughput 94.6 vs 9.6 req/s; energy £0.0003 vs £0.0041 per 1K requests (12.6x).

_Energy cost: mean GPU board power measured with nvidia-smi during a batched run of the full test set, × time per request at that throughput, × £0.25/kWh._
<!-- RESULTS:END -->

**Systems**

| ID | System |
| --- | --- |
| A | `Qwen2.5-3B-Instruct`, zero-shot, schema and labelling rules in the prompt |
| B | Same base model, 5 fixed examples (one per intent) |
| C | Same base model, 5 examples retrieved from the training set by `bge-small` similarity (RAG few-shot) |
| D | **QLoRA fine-tuned `Qwen2.5-3B-Instruct`**, zero-shot |
| E | `Qwen2.5-32B-Instruct-AWQ` (about 10x larger), 5 examples, with JSON-schema constrained decoding |

E's constrained decoding guarantees schema-shaped JSON, but not the Pydantic cross-field rules (for example, a budget needs a `budget_period`), so its validity can be below 100%.

**Metrics**

- **JSON validity:** the output parses and passes the Pydantic schema.
- **Intent:** accuracy and macro-F1 over 6 classes.
- **Slot micro-F1:** each non-null field is one item. Strings are normalised; viewing windows and questions are compared as sets.
- **Exact match:** the entire object is correct.
- **Latency:** p50 and p95 with one request at a time, end to end through the vLLM engine, on all 400 items.
- **Energy per 1K requests:** measured GPU board power during a batched run, at £0.25/kWh.

Additional evidence:

- [`results/results.md`](results/results.md): per-field F1, plus the 3 most common failure types per system with examples.
- [`data/manual_review.md`](data/manual_review.md): manual review of 50 test items and the label fixes it produced.
- [`data/generation_log.json`](data/generation_log.json) and [`data/dedupe_log.json`](data/dedupe_log.json): rejection counts from the faithfulness checks, and de-duplication statistics.
- [`results/train_meta.json`](results/train_meta.json): GPU, wall-clock training time, peak VRAM and the best checkpoint.

## Training

QLoRA with **Unsloth + Hugging Face TRL `SFTTrainer` + PEFT**:

| Setting | Value |
| --- | --- |
| Base model | `Qwen/Qwen2.5-3B-Instruct` |
| Quantisation | 4-bit NF4 (bitsandbytes) |
| LoRA | r=16, alpha=32, dropout=0.05, all attention and MLP projections |
| Optimiser | AdamW 8-bit, LR 2e-4, cosine schedule, 3% warmup |
| Batch | effective 16 (4 × 4 gradient accumulation), max length 1024 |
| Loss | completions only (prompt tokens masked) |
| Selection | best checkpoint by validation loss; adapter only saved |

<!-- TRAINING:START -->
Trained on **3000 examples** (300 validation) on an **NVIDIA GeForce RTX 5090**: **13.4 min** wall-clock, 564 steps, peak reserved VRAM 27.46 GB, best validation loss 0.0050.
<!-- TRAINING:END -->

## Tech Stack

| Layer | Stack |
| --- | --- |
| Model | Qwen2.5-3B-Instruct, QLoRA adapter (PEFT) |
| Training | Unsloth, Hugging Face TRL `SFTTrainer`, bitsandbytes 4-bit NF4, PyTorch 2.14 / CUDA 13 |
| Data generation | Llama-3.1-8B-Instruct (AWQ) via vLLM, label-first sampler, rule-based faithfulness checks |
| De-duplication | datasketch MinHash LSH, `BAAI/bge-small-en-v1.5` embeddings (sentence-transformers) |
| Baselines | Few-shot and retrieval-augmented prompting, Qwen2.5-32B-Instruct-AWQ with vLLM structured outputs |
| Serving | vLLM OpenAI-compatible server with LoRA, FastAPI, Uvicorn |
| Validation | Pydantic v2 schema with cross-field validators |
| Evaluation | Custom metrics (validity, intent macro-F1, slot micro-F1, exact match), latency and power sampling, matplotlib |
| Hardware | NVIDIA RTX 5090 (32 GB), WSL2 Ubuntu 24.04 |

## Use the Pretrained Model

The trained adapter, a 4-bit GGUF and the full dataset are on the Hugging Face Hub, so you can use the model without training it. The [**showcase Space**](https://huggingface.co/spaces/oberoi12/propintent) lets you browse all 400 test enquiries and compare the fine-tuned 3B, the 32B and the base 3B field by field.

| Artifact | Link | Slot F1 (400 test items) | JSON valid |
|---|---|---:|---:|
| LoRA adapter (bf16, GPU) | [oberoi12/Llama-PropIntent-Qwen2.5-3B-QLoRA](https://huggingface.co/oberoi12/Llama-PropIntent-Qwen2.5-3B-QLoRA) | 0.978 | 100.0% |
| GGUF Q4_K_M, 1.8 GB (CPU) | [oberoi12/Llama-PropIntent-Qwen2.5-3B-GGUF](https://huggingface.co/oberoi12/Llama-PropIntent-Qwen2.5-3B-GGUF) | 0.969 | 100.0% |
| Dataset, 3,000 / 300 / 400 | [oberoi12/propintent-enquiries](https://huggingface.co/datasets/oberoi12/propintent-enquiries) | | |

```python
from peft import PeftModel
from transformers import AutoModelForCausalLM

base = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-3B-Instruct", torch_dtype="auto", device_map="auto")
model = PeftModel.from_pretrained(base, "oberoi12/Llama-PropIntent-Qwen2.5-3B-QLoRA")
```

On a laptop, without a GPU:

```bash
llama-server -hf oberoi12/Llama-PropIntent-Qwen2.5-3B-GGUF:Q4_K_M
```

Always send the system prompt from [`src/propintent/prompts.py`](src/propintent/prompts.py) (also published as `system_prompt.txt` in both model repos). The model cards have complete examples for transformers, vLLM, llama.cpp and Ollama.

## Local Setup

Requires Linux or WSL2, an NVIDIA GPU with at least 12 GB for training (24 GB or more recommended to run the 32B baseline), and [`uv`](https://github.com/astral-sh/uv).

```bash
git clone https://github.com/ratishoberoi/propintent-qlora.git
cd propintent-qlora
make setup     # two environments: vLLM (data / eval / serve) and Unsloth (training)
```

```bash
make data      # generate, validate and de-duplicate train / val / test (3,000 / 300 / 400)
make train     # QLoRA fine-tune (~13 min on an RTX 5090)
make eval      # run systems A–E on the test set, write results/ and the README tables
```

No local GPU? [`notebooks/train_colab.ipynb`](notebooks/train_colab.ipynb) trains the same adapter on a Colab T4 or L4.

### Serve the model

```bash
make serve     # vLLM (LoRA) on :8000 + FastAPI on :8080
```

```bash
curl -s localhost:8080/extract -H 'content-type: application/json' \
  -d '{"text": "hiya can I see the 2 bed in Clapham sat morning? budget £1.2k pcm, got a dog. is parking included?", "today": "2027-01-12"}'
```

```json
{"result": {"intent": "book_viewing", "listing_type": "rent", "budget_min": null, "budget_max": 1200,
  "budget_period": "month", "location": "Clapham", "bedrooms_min": 2, "move_in_date": null, "pets": true,
  "viewing_windows": [{"day": "Saturday", "time_of_day": "morning"}], "questions": ["Is parking included?"]},
 "latency_ms": 831.0}
```

## Validation Commands

```bash
make test                               # pytest: schema, metrics, data-generation rules
python scripts/review_sample.py 50      # print 50 random test items for manual review
python scripts/token_stats.py data/train.jsonl   # verify nothing exceeds max_seq_len
python scripts/make_figures.py          # regenerate showcase figures from results/
```

## Repository Layout

```
src/propintent/   schema.py · prompts.py · data_gen.py · llm.py · train.py · infer.py · metrics.py · evaluate.py · serve.py
scripts/          setup_env.sh · generate_data.py · dedupe_data.py · apply_label_fixes.py · render_readme.py · make_figures.py
                  merge_adapter.py · build_gguf.sh · eval_gguf.py · hf_publish.py · build_static_space.py · build_space.py
data/             sample/ (20 rows per split) · generation and dedupe logs · manual_review.md
results/          results.json · results.md · gguf_eval.json · predictions per system · training log and metadata
showcase/         README figures
static_space/     showcase Space: results and test-set explorer (static HTML)
space/            interactive Gradio demo (llama.cpp on CPU)
notebooks/        train_colab.ipynb
tests/            schema, metric and data-generation tests
```

## Limitations

- **Synthetic data.** Messages are LLM-written under strict constraints, so they are cleaner than real inbox traffic. Absolute scores on real enquiries will be lower for every system.
- **Single domain and schema.** The results show specialisation on UK property enquiries, not general extraction ability.
- **Test set size.** 400 items; differences of about 1–2 points between systems are within noise.
- **Learned conventions.** Part of the fine-tuned model's lead comes from learning the labelling conventions (intent precedence, budget semantics, date resolution), which the prompted systems only read in the instructions.
- **Training intent mix.** `book_viewing` is under-represented in training (6%) relative to `cancel_viewing` (28%).

## Creator

**Ratish Oberoi**

## License

Code: MIT. See [`LICENSE`](LICENSE).

The published model weights are derived from Qwen2.5-3B-Instruct and are under the [Qwen Research License](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct/blob/main/LICENSE) (non-commercial). Built with Qwen. The dataset was generated with Meta Llama 3.1 under the Llama 3.1 Community License. Built with Llama.
