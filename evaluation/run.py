"""Generate paper predictions, or run the pretraining diagnostics."""
import argparse
import hashlib
import itertools
import json
from pathlib import Path
import sqlite3
import torch
from .assets import Assets, REVISION, SCALES
from .cases import predict
from .tasks import COUNTS, MAIN
from recurloop.reference import ParallelKV
from recurloop.runtime import load_model


def experiment(model, scale, task, data, tokenizer, engine):
    if task in COUNTS:
        for request in data.rows(f"tasks/{task}.jsonl.gz"):
            yield str(request["id"]), lambda q=request: predict(engine, tokenizer, q)
    else:
        from .diagnostics import measurements
        yield from measurements(model, tokenizer, scale, data, task)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=["main", "public-base"], required=True)
    parser.add_argument("--scale", choices=SCALES, required=True)
    parser.add_argument("--task", help="Omit to run all tasks in this suite")
    parser.add_argument("--model", help="Hub repository or local checkpoint directory")
    parser.add_argument("--revision")
    parser.add_argument("--data-dir", required=True, help="Local directory containing the frozen paper inputs")
    parser.add_argument("--output", type=Path, required=True, help="Resumable SQLite result file")
    parser.add_argument("--shard", default="0/1", help="Zero-based worker/total, e.g. 2/8")
    parser.add_argument("--limit", type=int, help="Smoke test with the first N cases of each task")
    args = parser.parse_args()
    tasks = list(COUNTS) if args.suite == "public-base" else [*MAIN, "val_ce", "qa_bpb", "core"]
    if args.task and args.task not in tasks:
        parser.error("task is outside this suite")
    if args.suite == "public-base" and args.scale != "1.3B":
        parser.error("the public base comparison uses Recurloop-1.3B")
    shard, total = map(int, args.shard.split("/"))
    if not 0 <= shard < total or (args.limit is not None and args.limit < 1):
        parser.error("invalid shard or sample limit")
    model, tokenizer, provenance = load_model(args.model or "zgcagi/Recurloop-"+args.scale, args.revision)
    identity = {"scale": args.scale, "model_sha256": provenance["model_sha256"], "data": REVISION,
                "suite":args.suite,"reference":"parallel-kv-bf16-k2-t8-v1"}
    from .release import verify_model
    verify_model(args.scale, provenance)
    data = Assets(args.data_dir)
    engine = ParallelKV(model)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(args.output, timeout=60)
    conn.execute("CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
    conn.execute("CREATE TABLE IF NOT EXISTS results (task TEXT,id TEXT,value TEXT NOT NULL,PRIMARY KEY(task,id))")
    with conn:
        conn.execute("INSERT OR IGNORE INTO meta VALUES ('identity',?)",(json.dumps(identity,sort_keys=True),))
    if json.loads(conn.execute("SELECT value FROM meta WHERE key='identity'").fetchone()[0]) != identity:
        raise ValueError("Output file belongs to another checkpoint or protocol")
    with torch.inference_mode():
        for task in [args.task] if args.task else tasks:
            done = {r[0] for r in conn.execute("SELECT id FROM results WHERE task=?", (task,))}
            entries = experiment(model,args.scale,task,data,tokenizer,engine)
            for index,(key,calculate) in enumerate(itertools.islice(entries, args.limit)):
                if index % total != shard or key in done:
                    continue
                value = calculate()
                with conn:
                    conn.execute("INSERT INTO results VALUES (?,?,?)",(task,key,json.dumps(value,allow_nan=False)))
                if (index//total) % 128 == 0:
                    print(f"{task} case {index} saved",flush=True)
    conn.close()


if __name__ == "__main__":
    main()

