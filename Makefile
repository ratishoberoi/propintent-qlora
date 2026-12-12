VENV_SERVE ?= $(HOME)/.venvs/propintent-serve
VENV_TRAIN ?= $(HOME)/.venvs/propintent-train
PY_SERVE := $(VENV_SERVE)/bin/python
PY_TRAIN := $(VENV_TRAIN)/bin/python
export PYTHONPATH := src
export TOKENIZERS_PARALLELISM := false

.PHONY: setup data train eval infer score serve test smoke clean

setup:            ## create the two virtualenvs (vLLM / Unsloth)
	bash scripts/setup_env.sh

data:             ## generate train/val/test with a local LLM, validate, de-duplicate
	$(PY_SERVE) scripts/generate_data.py
	$(PY_SERVE) scripts/dedupe_data.py
	$(PY_SERVE) scripts/apply_label_fixes.py

train:            ## QLoRA fine-tune Qwen2.5-3B-Instruct
	$(PY_TRAIN) -m propintent.train

infer:            ## run all 5 systems on the test set (separate processes per model)
	$(PY_SERVE) -m propintent.infer --systems A,B,C,D
	$(PY_SERVE) -m propintent.infer --systems E

score:            ## compute metrics, results.md/json, chart, and fill the README results
	$(PY_SERVE) -m propintent.evaluate
	$(PY_SERVE) scripts/render_readme.py

eval: infer score

serve:            ## vLLM (OpenAI API, LoRA) on :8000 + FastAPI /extract on :8080
	$(VENV_SERVE)/bin/vllm serve Qwen/Qwen2.5-3B-Instruct --enable-lora --max-lora-rank 16 \
		--lora-modules propintent=outputs/adapter --max-model-len 4096 --gpu-memory-utilization 0.6 --port 8000 & \
	until curl -sf localhost:8000/health >/dev/null; do sleep 2; done; \
	$(VENV_SERVE)/bin/uvicorn propintent.serve:app --host 0.0.0.0 --port 8080

test:
	$(PY_SERVE) -m pytest -q

smoke:            ## tiny end-to-end run (few examples, few steps)
	$(PY_SERVE) scripts/generate_data.py --scale 0.01 --out data/smoke
	$(PY_TRAIN) -m propintent.train --data data/smoke --out outputs/smoke_adapter --results results/smoke --max_steps 5

clean:
	rm -rf outputs/checkpoints results/smoke data/smoke
