"""Nanochat-style last-span scoring with the paper's fixed demonstrations and option rotations."""
import itertools
import json
import random
from statistics import mean
import torch
from .diagnostics import forward
from .transforms import structure, transform

SEEDS = (1234, 2345, 3456)


def render(item, demos, task, delimiter):
    if task == "language_modeling":
        prefix = "".join(d["context"].strip()+delimiter+d["continuation"]+"\n\n" for d in demos)
        ctx = prefix + item["context"].strip()+delimiter
        return [ctx.strip(), ctx+item["continuation"]]
    if task == "schema":
        prefix = "".join(d["context_options"][d["gold"]]+delimiter+d["continuation"]+"\n\n" for d in demos)
        return [prefix+ctx+delimiter+item["continuation"] for ctx in item["context_options"]]
    prefix = "".join(d["query"]+delimiter+d["choices"][d["gold"]]+"\n\n" for d in demos)
    return [prefix+item["query"]+delimiter+c for c in item["choices"]]


def classify(model, tokenizer, item, demos, task, delim, update, perm=None):
    sequences = []
    for prompt in render(item, demos, task, delim):
        ids = tokenizer.encode(prompt, add_special_tokens=False).ids
        sequences.append(ids if ids[:1] == [0] else [0]+ids)
    if task == "language_modeling":
        prefix, full = sequences
        if full[:len(prefix)] != prefix:
            raise ValueError("Non-prefix language modeling span")
        sequences, starts = [full], [len(prefix)]
    else:
        items = [reversed(s) for s in sequences] if task == "schema" else sequences
        common = sum(1 for _ in itertools.takewhile(lambda x:len(set(x))==1,zip(*items)))
        starts = [len(s)-common if task=="schema" else common for s in sequences]
    starts = [i-max(0,len(s)-2048) for i,s in zip(starts,sequences)]
    sequences = [s[-2048:] for s in sequences]
    size = max(map(len,sequences))
    ids = torch.tensor([s+[2]*(size-len(s)) for s in sequences],device="cuda")
    logits = forward(model, ids, update, initial_order=perm)
    if task == "language_modeling":
        begin,end = starts[0],len(sequences[0])
        return bool((logits[0,begin-1:end-1].argmax(-1)==ids[0,begin:end]).all())
    scores = []
    for i,(s,begin) in enumerate(zip(sequences,starts)):
        end = len(s)
        if begin < 1:
            raise ValueError("Continuation starts outside the retained prompt")
        losses = torch.nn.functional.cross_entropy(logits[i,begin-1:end-1],ids[i,begin:end],reduction="none")
        scores.append(float(losses.mean()))
    return scores.index(min(scores)) == item["gold"]


def run(model, tokenizer, assets):
    specs = json.loads(assets.file("core/tasks.json").read_text())
    streams = next(assets.rows("core/rng.jsonl.gz"))
    for spec in specs:
        label = spec["label"]
        raw = list(assets.rows(f"core/{label}.jsonl.gz"))
        order = list(range(len(raw)))
        random.Random(1337).shuffle(order)
        for seed in SEEDS:
            for index,original in enumerate(order):
                def score(original=original,index=index,seed=seed):
                    item = raw[original]
                    task = spec["icl_task_type"]
                    offsets = random.Random(seed+index).sample(range(len(order)-1),spec["num_fewshot"][0])
                    demo_ids = [order[p+(p>=index)] for p in offsets]
                    demos = [raw[i] for i in demo_ids]
                    stream = streams[f"{seed}_{index%8}"]
                    update = stream["updates"][stream["tasks"][label]["base"]+index//8]
                    delim = spec.get("continuation_delimiter"," ")
                    kind = "lm" if task=="language_modeling" else structure(item)["kind"]
                    labels = item.get("choices",[])
                    if kind=="visible_letters":
                        labels = structure(item)["bodies"]
                    semantic = {"yes":"positive","true":"positive","t":"positive","no":"negative","false":"negative","f":"negative"}
                    classes = [semantic.get(s.strip().lower()) for s in labels]
                    group = classes[item["gold"]] if len(classes)==2 and set(classes)=={"positive","negative"} else None
                    if kind.startswith("visible") or kind == "semantic_binary":
                        votes = []
                        for rotation in range(len(labels)):
                            variant,perm,_ = transform(item,label,original,rotation)
                            fs = [transform(raw[i],label,i,rotation)[0] for i in demo_ids]
                            votes.append(classify(model,tokenizer,variant,fs,task,delim,update,perm))
                        value = mean(votes)
                    else:
                        value = float(classify(model,tokenizer,item,demos,task,delim,update))
                    return dict(score=value,group=group)
                yield f"{label}/{seed}/{index}",score

