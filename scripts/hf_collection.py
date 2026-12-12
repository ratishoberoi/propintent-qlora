"""Create (or update) the PropIntent collection on the Hugging Face Hub and add the published repos."""
import sys

from huggingface_hub import HfApi

user = sys.argv[1] if len(sys.argv) > 1 else "oberoi12"
api = HfApi()
items = [
    (f"{user}/Llama-PropIntent-Qwen2.5-3B-QLoRA", "model", "QLoRA adapter (main model)"),
    (f"{user}/propintent-enquiries", "dataset", "Synthetic training / evaluation data"),
    (f"{user}/Llama-PropIntent-Qwen2.5-3B-GGUF", "model", "4-bit GGUF for llama.cpp / Ollama / LM Studio"),
    (f"{user}/propintent", "space", "Live demo"),
]
existing = [c for c in api.list_collections(owner=user) if c.title == "PropIntent"]
col = existing[0] if existing else api.create_collection(
    title="PropIntent", namespace=user, private=False,
    description="Fine-tuned 3B model that turns UK property enquiries into validated JSON: model, data, GGUF and demo.")
have = {i.item_id for i in api.get_collection(col.slug).items}
for rid, typ, note in items:
    if rid in have:
        continue
    try:
        api.repo_info(rid, repo_type=typ)
    except Exception:
        print("skip (not published yet):", rid)
        continue
    api.add_collection_item(col.slug, item_id=rid, item_type=typ, note=note)
    print("added", rid)
print("collection:", f"https://huggingface.co/collections/{col.slug}")
