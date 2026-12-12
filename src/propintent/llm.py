"""Thin wrapper around vLLM offline inference on the local GPU."""
from __future__ import annotations

import os
from typing import Any


def load_llm(model: str, max_model_len: int = 4096, gpu_mem: float = 0.88, enable_lora: bool = False,
             max_lora_rank: int = 16, **kw: Any):
    from vllm import LLM

    return LLM(model=model, max_model_len=max_model_len, gpu_memory_utilization=gpu_mem,
               enable_lora=enable_lora, max_lora_rank=max_lora_rank, seed=int(os.environ.get("SEED", 0)),
               enable_prefix_caching=True, **kw)


def chat_batch(llm, conversations: list[list[dict]], *, temperature: float = 0.0, max_tokens: int = 512,
               seed: int | None = None, lora_request=None, chat_template_kwargs: dict | None = None,
               top_p: float = 1.0) -> list[str]:
    from vllm import SamplingParams

    sp = SamplingParams(temperature=temperature, top_p=top_p, max_tokens=max_tokens, seed=seed)
    outs = llm.chat(conversations, sp, use_tqdm=True, lora_request=lora_request,
                    chat_template_kwargs=chat_template_kwargs or {})
    return [o.outputs[0].text for o in outs]
