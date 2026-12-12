"""Run the model card's usage snippet against the published Hub repo (fresh download)."""
import json
import tempfile

from huggingface_hub import hf_hub_download, snapshot_download
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

repo = "oberoi12/Llama-PropIntent-Qwen2.5-3B-QLoRA"
local = snapshot_download(repo, cache_dir=tempfile.mkdtemp())  # force a fresh copy
system_prompt = open(hf_hub_download(repo, "system_prompt.txt", cache_dir=tempfile.mkdtemp())).read()

tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-3B-Instruct")
model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-3B-Instruct", torch_dtype="auto", device_map="auto")
model = PeftModel.from_pretrained(model, local)

msg = "hiya can I see the 2 bed in Clapham sat morning? budget £1.2k pcm, got a dog. is parking included?"
messages = [{"role": "system", "content": system_prompt},
            {"role": "user", "content": f"Today: 2027-01-12 (Tuesday)\nMessage:\n{msg}"}]
# identical to the model card snippet
inputs = tok.apply_chat_template(messages, add_generation_prompt=True, return_tensors="pt",
                                 return_dict=True).to(model.device)
out = model.generate(**inputs, max_new_tokens=384, do_sample=False)
print(json.dumps(json.loads(tok.decode(out[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True))))
