import hashlib
import math
import re
import torch
from ult.runtime import complete

COUNTS = dict(gsm8k=1319, math500=500, humanevalplus=164, mbppplus=378,
              arc_challenge=1172, hellaswag=10042, winogrande=1267, openbookqa=500,
              bbh=6511, gsm_symbolic=5000)
MAIN = tuple(COUNTS)[:4]


@torch.inference_mode()
def predict(engine, tokenizer, request):
    if "pairs" not in request:
        prompt = request["prompt"]
        if hashlib.sha256(prompt.encode()).hexdigest() != request["prompt_sha256"]:
            raise ValueError("Frozen prompt checksum mismatch")
        ids = [0] + tokenizer.encode(prompt, add_special_tokens=False).ids
        return complete(engine, tokenizer, ids, request["max_new_tokens"],
                        request["update_base"], request["stops"])
    likelihoods = []
    for context, continuation in request["pairs"]:
        trimmed = context.rstrip()
        answer = context[len(trimmed):] + continuation
        prefix = tokenizer.encode(trimmed, add_special_tokens=False).ids
        full = tokenizer.encode(trimmed + answer, add_special_tokens=False).ids
        target = full[len(prefix):]
        if not prefix or not target:
            raise ValueError("Empty multiple-choice context or continuation")
        logits = engine.prefill(prefix, len(target), 1234 + int(request["id"]))
        scores = []
        for offset, value in enumerate(target):
            scores.append(logits[0].float().log_softmax(-1)[value])
            if offset + 1 < len(target):
                logits = engine.step(torch.tensor([value], device=logits.device))
        likelihoods.append(torch.stack(scores).sum().item())
    if not all(map(math.isfinite, likelihoods)):
        raise ValueError("Non-finite choice likelihood")
    ranks = likelihoods
    if request["metric"] == "acc_norm":
        ranks = [s/n for s,n in zip(likelihoods, request["choice_lengths"], strict=True)]
    return dict(ll=likelihoods, prediction=max(range(len(ranks)), key=ranks.__getitem__))

