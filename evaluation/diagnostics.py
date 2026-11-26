import hashlib
import json
import numpy as np
import torch
import torch.nn.functional as F


def forward(model, ids, update, **kwargs):
    with torch.autocast("cuda",dtype=torch.bfloat16,cache_enabled=False):
        return model(ids, update=update, **kwargs).logits


def validation(model, data, scale):
    protocol = json.loads(data.file(f"val/{scale}/protocol.json").read_text())
    with np.load(data.file(f"val/{scale}/heldout.npz")) as arrays:
        tokens, labels = arrays["tokens"],arrays["labels"]
    batch = protocol["batch"]
    def block(i):
        x,y = (torch.as_tensor(a[i:i+batch].astype("int64"), device="cuda") for a in (tokens,labels))
        logits = forward(model, x, protocol["seed"], rank=i//batch)
        loss = F.cross_entropy(logits.flatten(0,1),y.flatten(),reduction="sum")
        return {"loss_sum":loss.item(),"tokens":int((y!=-100).sum())}
    for i in range(0,len(tokens),batch):
        yield str(i//batch), lambda i=i: block(i)


def qa(model, data, scale):
    context = 2048 if scale in ('113M','400M') else 8192
    historical = dict(data.rows("qa/updates-113M.jsonl.gz")) if scale == "113M" else None
    for row in data.rows("qa/groups.jsonl.gz"):
        def evaluate(row=row):
            pairs = []
            for candidate in row["payload"]:
                answer = candidate["continuation_tokens"]
                tokens = (candidate["context_tokens"] + answer)[-(context+1):]
                if not 0 < len(answer) < len(tokens):
                    raise ValueError("QA continuation does not fit")
                pairs.append((tokens,answer))
            length = max(len(seq)-1 for seq,_ in pairs)
            x = torch.tensor([seq[:-1]+[2]*(length+1-len(seq)) for seq,_ in pairs],device="cuda")
            seed = int(hashlib.sha256(f"1234/{row['gid']}".encode()).hexdigest()[:8],16) % 2147483647
            update = historical[row["gid"]] if historical is not None else int(torch.randint(0,2**31-1,(),generator=torch.Generator().manual_seed(seed)))
            logits = forward(model,x,update)
            scores = {}
            for gold in row["golds"]:
                seq,answer = pairs[gold]
                segment = logits[gold,len(seq)-1-len(answer):len(seq)-1].log_softmax(-1)
                ids = torch.tensor(answer, device=logits.device).unsqueeze(-1)
                scores[str(gold)] = segment.gather(-1,ids).sum().item()
            return scores
        yield row["gid"], evaluate


def measurements(model, tokenizer, scale, data, task):
    if task == "val_ce":
        yield from validation(model,data,scale)
    elif task == "qa_bpb":
        yield from qa(model,data,scale)
    elif task == "core":
        from .core import run
        yield from run(model,tokenizer,data)
    else:
        raise ValueError(task)

