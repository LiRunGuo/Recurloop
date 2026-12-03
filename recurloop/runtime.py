from pathlib import Path
import hashlib
import json
import torch
from huggingface_hub import snapshot_download
from tokenizers import Tokenizer
from .configuration_recurloop import RecurloopConfig
from .modeling_recurloop import RecurloopForCausalLM


CHECKPOINTS = json.loads(Path(__file__).with_name("checkpoints.json").read_text())


def digest(path):
    checksum = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(8 << 20), b""):
            checksum.update(block)
    return checksum.hexdigest()


def load_model(model_id, revision=None, device="cuda"):
    folder = Path(model_id)
    entry = next((v for v in CHECKPOINTS.values() if v["repo"] == str(model_id)), None)
    if not folder.is_dir():
        revision = revision or (entry["revision"] if entry else None)
        folder = Path(snapshot_download(model_id, revision=revision, allow_patterns=[
            "config.json", "model.safetensors", "tokenizer.json", "provenance.json"]))
    provenance = json.loads((folder / "provenance.json").read_text())
    for filename, key in (("model.safetensors","model_sha256"), ("tokenizer.json","tokenizer_sha256")):
        if digest(folder / filename) != provenance[key]:
            raise ValueError(f"Integrity check failed for {filename}")
    if entry and entry["model_sha256"] != provenance["model_sha256"]:
        raise ValueError("Model parameters differ from the paper checkpoint")
    config = RecurloopConfig.from_pretrained(folder)
    model = RecurloopForCausalLM.from_pretrained(folder, config=config, torch_dtype=torch.float32).to(device).eval()
    tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json"))
    return model, tokenizer, provenance


@torch.inference_mode()
def complete(engine, tokenizer, ids, budget, update, stops=()):
    if budget < 1:
        raise ValueError("max_new_tokens must be positive")
    scores = engine.prefill(ids, max_new=budget, update_base=update)
    tokens = []
    text = ""
    reason = "length"
    for i in range(budget):
        token = scores.argmax(-1)
        token_id = token.item()
        if token_id == 1:
            reason = "eos"
            break
        tokens.append(token_id)
        text = tokenizer.decode(tokens, skip_special_tokens=False)
        hits = [(text.index(stop), stop) for stop in stops if stop and stop in text]
        if hits:
            cut, marker = min(hits, key=lambda hit: hit[0])
            text = text[:cut]
            reason = "stop:" + repr(marker)
            break
        if i + 1 < budget:
            scores = engine.step(token)
    return dict(completion=text, token_ids=tokens, completion_tokens=len(tokens), finish_reason=reason)

