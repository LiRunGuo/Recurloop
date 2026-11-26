from pathlib import Path
import json
import torch
from huggingface_hub import snapshot_download
from tokenizers import Tokenizer
from .configuration_ult import ULTConfig
from .modeling_ult import ULTForCausalLM


def load_model(model_id, revision=None, device="cuda"):
    folder = Path(model_id)
    if not folder.is_dir():
        folder = Path(snapshot_download(model_id, revision=revision,
            allow_patterns=["config.json","model*.safetensors","tokenizer.json","provenance.json"]))
    config = ULTConfig.from_pretrained(folder)
    model = ULTForCausalLM.from_pretrained(folder,config=config,torch_dtype=torch.float32).to(device).eval()
    return model, Tokenizer.from_file(str(folder / "tokenizer.json")), json.loads((folder/"provenance.json").read_text())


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

