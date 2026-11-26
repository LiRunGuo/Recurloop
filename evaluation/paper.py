"""Recompute the published generation and multiple-choice scores from audited correct and total counts."""
import argparse
from pathlib import Path
from statistics import mean
from .assets import Verdicts, SCALES
from .tasks import COUNTS, MAIN
import json


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scale",choices=SCALES,required=True)
    p.add_argument("--suite",choices=["main","public-base"],required=True)
    p.add_argument("--data-dir", help="Optionally recount verdicts in a local paper archive")
    args=p.parse_args()
    if args.suite=="public-base" and args.scale!="1.3B":
        p.error("public-base uses the 1.3B checkpoint")
    counts=json.loads(Path(__file__).with_name("paper_results.json").read_text())[args.scale]
    data=Verdicts(args.data_dir) if args.data_dir else None
    scores={}
    tasks=MAIN if args.suite=="main" else COUNTS
    for task in tasks:
        n, total = counts[task]["correct"], counts[task]["total"]
        if total != COUNTS[task] or type(n) is not int or not 0 <= n <= total:
            raise ValueError(f"Invalid published counts for {task}")
        if data is not None:
            votes = list(data.rows(f"verdicts/{args.scale}/{task}.jsonl.gz"))
            if (len(votes) != total or len({key for key, _ in votes}) != total
                    or not all(type(value) is bool for _, value in votes)
                    or sum(value for _, value in votes) != n):
                raise ValueError(f"Local verdicts disagree with the published counts for {task}")
        scores[task] = dict(correct=n, total=total, percent=100*n/total)
    print(json.dumps(dict(scale=args.scale,suite=args.suite,results=scores,
                          mean=mean(x["percent"] for x in scores.values())),indent=2))


if __name__=="__main__":
    main()

