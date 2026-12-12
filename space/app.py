"""PropIntent demo: UK property enquiry -> validated JSON, running the 4-bit GGUF on CPU."""
import json
import os
import time
from datetime import date, datetime

import gradio as gr
from huggingface_hub import hf_hub_download
from llama_cpp import Llama

from prompts import build_messages
from schema import parse_output

REPO = os.environ.get("GGUF_REPO", "oberoi12/Llama-PropIntent-Qwen2.5-3B-GGUF")
FILE = os.environ.get("GGUF_FILE", "Llama-PropIntent-Qwen2.5-3B-Q4_K_M.gguf")

MODEL_PATH = os.environ.get("GGUF_PATH") or hf_hub_download(REPO, FILE)
llm = Llama(model_path=MODEL_PATH, n_ctx=2048, n_threads=int(os.environ.get("N_THREADS", os.cpu_count() or 2)),
            n_batch=512, verbose=False)
EXAMPLES = json.load(open("examples.json", encoding="utf-8"))


def extract(text: str, today: str):
    text = (text or "").strip()
    if not text:
        return None, "Paste an enquiry first."
    try:
        d = datetime.strptime(today.strip(), "%Y-%m-%d").date()
    except ValueError:
        return None, "Date must be YYYY-MM-DD."
    t = time.perf_counter()
    out = llm.create_chat_completion(build_messages(text[:2000], d.isoformat(), d.strftime("%A")),
                                     temperature=0, max_tokens=384)
    secs = time.perf_counter() - t
    raw = out["choices"][0]["message"]["content"]
    obj, err = parse_output(raw)
    if obj is None:
        return {"raw_output": raw}, f"Model output failed validation ({err}) · {secs:.1f}s"
    return obj.to_json_dict(), f"Valid against the Pydantic schema · {secs:.1f}s on CPU"


with gr.Blocks(title="PropIntent") as demo:
    gr.Markdown(
        "# PropIntent\n"
        "A QLoRA-fine-tuned **Qwen2.5-3B** that turns messy UK property enquiries into strict, validated JSON. "
        "On 400 held-out enquiries it reaches **0.978 slot F1 and 100% valid JSON**, ahead of a prompted 32B model.\n\n"
        "This demo runs the 4-bit GGUF on a small shared CPU, so each request takes a few seconds. "
        "[Model](https://huggingface.co/oberoi12/Llama-PropIntent-Qwen2.5-3B-QLoRA) · "
        "[Dataset](https://huggingface.co/datasets/oberoi12/propintent-enquiries) · "
        "[Code](https://github.com/ratishoberoi/propintent-qlora) · Built with Qwen · Built with Llama")
    with gr.Row():
        with gr.Column():
            text = gr.Textbox(label="Enquiry (WhatsApp / email)", lines=6,
                              placeholder="hiya can I see the 2 bed in Clapham sat morning? budget £1.2k pcm, got a dog")
            today = gr.Textbox(label="Today (used to resolve 'next Friday', 'end of March')",
                               value=date.today().isoformat())
            btn = gr.Button("Extract", variant="primary")
        with gr.Column():
            result = gr.JSON(label="Structured output")
            status = gr.Markdown()
    gr.Examples(EXAMPLES, inputs=[text, today], label="Examples from the held-out test set")
    btn.click(extract, [text, today], [result, status])
    text.submit(extract, [text, today], [result, status])

if __name__ == "__main__":
    demo.queue(default_concurrency_limit=1).launch()
