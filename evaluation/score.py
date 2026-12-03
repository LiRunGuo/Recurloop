"""Score one or more evaluation shards and audit coverage before publishing a metric."""
import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import sqlite3
from statistics import mean
from .assets import Assets, REVISION
from .tasks import COUNTS, MAIN
from .grading import grade


def core_score(data, rows):
    from .core import SEEDS
    specs = json.loads(data.file("core/tasks.json").read_text())
    expected = len(SEEDS)*sum(s["samples"] for s in specs)
    if len(rows) != expected:
        raise ValueError(f"CORE coverage: {len(rows)}/{expected}")
    centered = {key:[] for key in ("core22","extended46")}
    for seed in SEEDS:
        for s in specs:
            n = s["samples"]
            vals = [rows[f"{s['label']}/{seed}/{i}"] for i in range(n)]
            groups = defaultdict(list)
            for v in vals:
                if v["group"]:
                    groups[v["group"]].append(v["score"])
            acc = sum(v["score"] for v in vals)
            if groups:
                if set(groups) != {"positive","negative"}:
                    raise ValueError("Missing semantic class")
                count = sum(map(len,groups.values()))
                acc += count*mean(mean(v) for v in groups.values())-sum(sum(v) for v in groups.values())
            baseline = s["baseline"]/100
            score = (acc/n-baseline)/(1-baseline)*100
            centered["extended46"].append(score)
            if s["core"]:
                centered["core22"].append(score)
    return {k:mean(values) for k,values in centered.items()}


def diagnostic(task, data, rows, scale):
    if task == "core":
        return core_score(data,rows)
    if task == "val_ce":
        cfg = json.loads(data.file(f"val/{scale}/protocol.json").read_text())
        if set(rows) != {str(i) for i in range(math.ceil(cfg["samples"]/cfg["batch"]))}:
            raise ValueError("Validation blocks are incomplete")
        return {"val_ce":sum(v["loss_sum"] for v in rows.values())/sum(v["tokens"] for v in rows.values())}
    leaves = defaultdict(list)
    seen = set()
    for label,gid,choice,nbytes in data.rows("qa/docs.jsonl.gz"):
        seen.add(gid)
        leaves[label].append(-rows[gid][str(choice)]/(nbytes*math.log(2)))
    if set(rows)!=seen:
        raise ValueError("Unexpected QA groups")
    tree = json.loads(data.file("qa/tree.json").read_text())
    def score(node):
        return mean(leaves[node]) if node in leaves else mean(score(c) for c in tree[node]["children"])
    return {"qa_bpb":score("olmo3:base_easy:qa_bpb")}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("files",nargs="+",type=Path)
    p.add_argument("--task",help="Score one task. The default requires the full suite.")
    p.add_argument("--data-dir", required=True, help="Local directory containing the frozen paper inputs")
    p.add_argument("--image",default="recurloop-code-grader:1")
    p.add_argument("--output",type=Path)
    a=p.parse_args()
    data=Assets(a.data_dir)
    handles=[]
    identity=None
    for path in a.files:
        db=sqlite3.connect(path.resolve().as_uri()+"?mode=ro",uri=True)
        meta=json.loads(db.execute("SELECT value FROM meta WHERE key='identity'").fetchone()[0])
        if meta["data"]!=REVISION or (identity and identity!=meta):
            raise ValueError("Mixed protocol or checkpoint")
        identity=meta
        handles.append(db)
    tasks=list(COUNTS) if identity["suite"]=="public-base" else [*MAIN,"core","qa_bpb","val_ce"]
    if a.task and a.task not in tasks:
        p.error("task is outside the selected suite")
    report={"identity":identity,"metrics":{},"questions":{}}
    for task in [a.task] if a.task else tasks:
        rows={}
        for db in handles:
            for key,value in db.execute("SELECT id,value FROM results WHERE task=?",(task,)):
                if key in rows:
                    raise ValueError(f"Duplicate example {task}/{key}")
                rows[key]=json.loads(value)
        if task in COUNTS:
            requests={str(v["id"]):v for v in data.rows(f"tasks/{task}.jsonl.gz")}
            if len(requests)!=COUNTS[task] or rows.keys()!=requests.keys():
                raise ValueError(f"{task} coverage: {len(rows)}/{COUNTS[task]}")
            correct=sum(grade(requests[k],row,a.image) for k,row in rows.items())
            report["metrics"][task]=correct*100/len(rows)
            report["questions"][task]={"correct":correct,"total":len(rows)}
        else:
            report["metrics"].update(diagnostic(task,data,rows,identity["scale"]))
        print(f"{task} scored",flush=True)
    if identity["suite"]=="public-base" and not a.task:
        report["metrics"]["mean"]=mean(report["metrics"][k] for k in COUNTS)
    output=json.dumps(report,indent=2)
    print(output)
    if a.output:
        a.output.write_text(output+"\n")


if __name__=="__main__":
    main()

