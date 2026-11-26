"""Recompute the published generation and multiple-choice scores from audited case verdicts."""
import argparse
from statistics import mean
from .assets import Assets, SCALES
from .cases import COUNTS, MAIN
import json


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scale",choices=SCALES,required=True)
    p.add_argument("--suite",choices=["main","public-base"],required=True)
    p.add_argument("--data-dir")
    args=p.parse_args()
    if args.suite=="public-base" and args.scale!="1.3B":
        p.error("public-base uses the 1.3B checkpoint")
    data=Assets(args.data_dir)
    scores={}
    tasks=MAIN if args.suite=="main" else COUNTS
    for task in tasks:
        inputs=[str(r["id"]) for r in data.rows(f"tasks/{task}.jsonl.gz")]
        votes=list(data.rows(f"verdicts/{args.scale}/{task}.jsonl.gz"))
        if [r[0] for r in votes]!=inputs or len(set(inputs))!=COUNTS[task] or not all(type(v) is bool for _,v in votes):
            raise ValueError(f"Unexpected coverage or invalid verdict for {task}")
        n=sum(v for _,v in votes)
        scores[task]=dict(correct=n,total=len(votes),percent=100*n/len(votes))
    print(json.dumps(dict(scale=args.scale,suite=args.suite,results=scores,
                          mean=mean(x["percent"] for x in scores.values())),indent=2))


if __name__=="__main__":
    main()

