"""FastAPI front-end: POST /extract {"text": "..."} -> validated JSON.

Expects a vLLM OpenAI-compatible server with the LoRA adapter registered as `propintent`
(see `make serve`). Configure with VLLM_URL (default http://localhost:8000).
"""
from __future__ import annotations

import os
import time
from datetime import date
from typing import Optional

import httpx
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from .prompts import build_messages
from .schema import DAYS, parse_output

VLLM_URL = os.environ.get("VLLM_URL", "http://localhost:8000")
MODEL = os.environ.get("PROPINTENT_MODEL", "propintent")

app = FastAPI(title="PropIntent", version="0.1.0")


class ExtractRequest(BaseModel):
    text: str
    today: Optional[date] = None


@app.get("/health")
def health():
    return {"ok": True}


@app.post("/extract")
async def extract(req: ExtractRequest):
    today = req.today or date.today()
    msgs = build_messages(req.text, today.isoformat(), DAYS[today.weekday()])
    t0 = time.perf_counter()
    async with httpx.AsyncClient(timeout=60) as c:
        r = await c.post(f"{VLLM_URL}/v1/chat/completions",
                         json={"model": MODEL, "messages": msgs, "temperature": 0, "max_tokens": 384})
    if r.status_code != 200:
        raise HTTPException(502, f"vLLM error: {r.text[:300]}")
    raw = r.json()["choices"][0]["message"]["content"]
    obj, err = parse_output(raw)
    if obj is None:
        raise HTTPException(422, {"error": err, "raw": raw})
    return {"result": obj.to_json_dict(), "latency_ms": round((time.perf_counter() - t0) * 1000, 1)}
