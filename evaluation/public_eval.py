"""Standalone public-dataset benchmark runner for Recurloop (no private frozen files required).

Loads standard public benchmarks directly from Hugging Face Datasets and evaluates
Recurloop checkpoints with Parallel KV (BF16, K=2, T=8 by default) using the paper's
answer extraction and grading logic.

Examples:
    python -m evaluation.public_eval --model zgcagi/Recurloop-1.3B --task gsm8k
    python -m evaluation.public_eval --model zgcagi/Recurloop-1.3B --task arc_challenge --limit 50
    python -m evaluation.public_eval --model zgcagi/Recurloop-1.3B --task all --output results/public.json
"""
from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path
import torch

from ult.reference import ParallelKV
from ult.runtime import complete, load_model
from .score_corrections import numeric_answer, plane179

PUBLIC_TASKS = (
    "arc_challenge",
    "openbookqa",
    "hellaswag",
    "winogrande",
    "gsm8k",
    "math500",
    "gsm_symbolic",
    "humanevalplus",
    "mbppplus",
)

# Standard 4-shot MATH CoT prefix (Minerva / OLMES style)
_MATH_FEWSHOT = (
    "Problem:\nFind the domain of the expression $\\frac{\\sqrt{x-2}}{\\sqrt{5-x}}$.\n\n"
    "Solution:\nThe expressions inside each square root must be non-negative, so $x-2 \\ge 0$ "
    "and $5-x \\ge 0$. Also the denominator cannot be zero, so $5-x > 0$. Combining gives "
    "$2 \\le x < 5$, so the domain is $\\boxed{[2,5)}$.\n\n"
    "Problem:\nIf $\\det \\mathbf{A} = 2$ and $\\det \\mathbf{B} = 12$, find $\\det(\\mathbf{A}\\mathbf{B})$.\n\n"
    "Solution:\nWe have $\\det(\\mathbf{A}\\mathbf{B}) = (\\det \\mathbf{A})(\\det \\mathbf{B}) = (2)(12) = \\boxed{24}$.\n\n"
    "Problem:\nTerrell usually lifts two 20-pound weights 12 times. If he uses two 15-pound weights instead, "
    "how many times must Terrell lift them in order to lift the same total weight?\n\n"
    "Solution:\nHe lifts $2 \\cdot 20 \\cdot 12 = 480$ pounds total. With two 15-pound weights he lifts "
    "$2 \\cdot 15 = 30$ pounds per rep, so he needs $480 / 30 = \\boxed{16}$ reps.\n\n"
    "Problem:\nIf the system of equations $6x - 4y = a$ and $6y - 9x = b$ has a solution $(x, y)$ "
    "where $x$ and $y$ are both nonzero, find $\\frac{a}{b}$, assuming $b$ is nonzero.\n\n"
    "Solution:\nMultiplying the first equation by $-\\frac{3}{2}$ gives $6y - 9x = -\\frac{3}{2}a$, "
    "so $b = -\\frac{3}{2}a$ and $\\frac{a}{b} = \\boxed{-\\frac{2}{3}}$.\n\n"
)


def _require_datasets():
    try:
        from datasets import load_dataset
        return load_dataset
    except ImportError as exc:
        raise RuntimeError(
            "Install Hugging Face datasets to run public_eval: pip install datasets (or pip install -e '.[grading]')"
        ) from exc


def _score_mc_pairs(engine, tokenizer, pairs, metric, update_base):
    likelihoods = []
    lengths = []
    for context, continuation in pairs:
        trimmed = context.rstrip()
        answer = context[len(trimmed):] + continuation
        prefix = [0] + tokenizer.encode(trimmed, add_special_tokens=False).ids
        full = [0] + tokenizer.encode(trimmed + answer, add_special_tokens=False).ids
        target = full[len(prefix):]
        if not prefix or not target:
            raise ValueError("Empty multiple-choice context or continuation")
        if len(full) > engine.context:
            prefix = [0] + prefix[-(engine.context - len(target) - 1):]
        logits = engine.prefill(prefix, len(target), update_base)
        scores = []
        for offset, value in enumerate(target):
            scores.append(logits[0].float().log_softmax(-1)[value])
            if offset + 1 < len(target):
                logits = engine.step(torch.tensor([value], device=logits.device))
        likelihoods.append(torch.stack(scores).sum().item())
        lengths.append(max(len(continuation), 1))
    if not all(map(math.isfinite, likelihoods)):
        raise ValueError("Non-finite multiple-choice likelihood")
    ranks = [s / n for s, n in zip(likelihoods, lengths)] if metric == "acc_norm" else likelihoods
    return max(range(len(ranks)), key=ranks.__getitem__), likelihoods


def _load_cases(task):
    load_dataset = _require_datasets()
    rng = random.Random(42)

    if task == "arc_challenge":
        ds = load_dataset("allenai/ai2_arc", "ARC-Challenge")
        train = list(ds["train"])
        demos = rng.sample(train, 25)
        prefix = ""
        for ex in demos:
            labels = ex["choices"]["label"]
            texts = ex["choices"]["text"]
            gold_text = texts[labels.index(ex["answerKey"])]
            prefix += f"Question: {ex['question']}\nAnswer: {gold_text}\n\n"
        cases = []
        for idx, ex in enumerate(ds["test"]):
            labels = ex["choices"]["label"]
            texts = ex["choices"]["text"]
            ctx = f"{prefix}Question: {ex['question']}\nAnswer:"
            cases.append({
                "id": str(ex.get("id", idx)),
                "mode": "mc",
                "metric": "acc_norm",
                "pairs": [(ctx, " " + t) for t in texts],
                "gold": labels.index(ex["answerKey"]),
            })
        return cases

    if task == "openbookqa":
        ds = load_dataset("allenai/openbookqa", "main")
        cases = []
        for idx, ex in enumerate(ds["test"]):
            labels = ex["choices"]["label"]
            texts = ex["choices"]["text"]
            ctx = ex["question_stem"]
            cases.append({
                "id": str(ex.get("id", idx)),
                "mode": "mc",
                "metric": "acc_norm",
                "pairs": [(ctx, " " + t) for t in texts],
                "gold": labels.index(ex["answerKey"]),
            })
        return cases

    if task == "hellaswag":
        ds = load_dataset("Rowan/hellaswag")
        train = list(ds["train"])
        demos = rng.sample(train, 10)
        prefix = ""
        for ex in demos:
            ctx = f"{ex['activity_label']}: {ex['ctx_a']} {ex['ctx_b'].capitalize()}".strip()
            prefix += f"{ctx} {ex['endings'][int(ex['label'])]}\n\n"
        cases = []
        for idx, ex in enumerate(ds["validation"]):
            ctx = f"{prefix}{ex['activity_label']}: {ex['ctx_a']} {ex['ctx_b'].capitalize()}".strip()
            cases.append({
                "id": str(ex.get("ind", idx)),
                "mode": "mc",
                "metric": "acc_norm",
                "pairs": [(ctx, " " + e) for e in ex["endings"]],
                "gold": int(ex["label"]),
            })
        return cases

    if task == "winogrande":
        ds = load_dataset("allenai/winogrande", "winogrande_xl")
        train = list(ds["train"])
        demos = rng.sample(train, 5)
        prefix = ""
        for ex in demos:
            ans = ex["option1"] if ex["answer"] == "1" else ex["option2"]
            prefix += ex["sentence"].replace("_", ans) + "\n\n"
        cases = []
        for idx, ex in enumerate(ds["validation"]):
            left, right = ex["sentence"].split("_", 1)
            cases.append({
                "id": str(idx),
                "mode": "mc",
                "metric": "acc",
                "pairs": [
                    (prefix + left + ex["option1"], right),
                    (prefix + left + ex["option2"], right),
                ],
                "gold": 0 if ex["answer"] == "1" else 1,
            })
        return cases

    if task in ("gsm8k", "gsm_symbolic"):
        gsm_train = list(load_dataset("openai/gsm8k", "main", split="train"))
        demos = gsm_train[:8]
        prefix = ""
        for ex in demos:
            ans = ex["answer"].replace("####", "The answer is")
            prefix += f"Question: {ex['question']}\nAnswer: {ans}\n\n"
        if task == "gsm8k":
            split = load_dataset("openai/gsm8k", "main", split="test")
        else:
            split = load_dataset("apple/GSM-Symbolic", "main", split="test")
        cases = []
        for idx, ex in enumerate(split):
            gold = ex["answer"].split("####")[-1].strip()
            cases.append({
                "id": str(idx),
                "mode": "gen",
                "task": task,
                "prompt": f"{prefix}Question: {ex['question']}\nAnswer:",
                "max_new_tokens": 512,
                "stops": ("\n\n", "Question:"),
                "gold": gold,
            })
        return cases

    if task == "math500":
        split = load_dataset("HuggingFaceH4/MATH-500", split="test")
        cases = []
        for idx, ex in enumerate(split):
            cases.append({
                "id": str(ex.get("unique_id", idx)),
                "mode": "gen",
                "task": "math500",
                "prompt": f"{_MATH_FEWSHOT}Problem:\n{ex['problem']}\n\nSolution:\n",
                "max_new_tokens": 1024,
                "stops": ("\n\nProblem:", "\nProblem:"),
                "gold": ex["answer"],
                "solution": ex.get("solution", ""),
            })
        return cases

    if task == "humanevalplus":
        split = load_dataset("evalplus/humanevalplus", split="test")
        cases = []
        for ex in split:
            cases.append({
                "id": ex["task_id"],
                "mode": "gen",
                "task": "humanevalplus",
                "prompt": ex["prompt"],
                "max_new_tokens": 1024,
                "stops": ("\ndef ", "\nclass ", "\nif __name__", "\n# "),
                "entry_point": ex["entry_point"],
                "test": ex["test"],
            })
        return cases

    if task == "mbppplus":
        split = load_dataset("evalplus/mbppplus", split="test")
        cases = []
        for ex in split:
            tests = "\n".join(ex["test_list"][:3])
            prompt = f'"""\n{ex["prompt"]}\n{tests}\n"""\n'
            cases.append({
                "id": str(ex["task_id"]),
                "mode": "gen",
                "task": "mbppplus",
                "prompt": prompt,
                "max_new_tokens": 512,
                "stops": ("\n\n\n", "\nassert ", "\nif __name__"),
                "test": ex["test"],
                "test_list": ex["test_list"],
            })
        return cases

    raise ValueError(f"Unsupported public task: {task}")


def _grade_gen(case, completion, code_mode="export", docker_image="ult-code-grader:1"):
    task = case["task"]
    if task in ("gsm8k", "gsm_symbolic"):
        return numeric_answer(completion) == numeric_answer(str(case["gold"]))
    if task == "math500":
        from .math_judge import MathJudge, last_boxed_only_string, normalize_final_answer, remove_boxed
        target = normalize_final_answer(str(case["gold"]))
        result = MathJudge().process_results({"answer": target}, [completion])["exact_match_flex"]
        if str(case["id"]) == "179":
            verdict, _ = plane179(completion, last_boxed_only_string, remove_boxed)
            if verdict is not None:
                result = verdict
        return bool(result)
    if task in ("humanevalplus", "mbppplus"):
        if code_mode == "docker":
            from .grading import code_correct
            q = {
                "id": case["id"],
                "task": task,
                "reference": {
                    "prompt": case["prompt"],
                    "entry_point": case.get("entry_point", ""),
                    "test": case["test"],
                },
            }
            return code_correct(q, completion, docker_image)
        return None
    return None


def main():
    parser = argparse.ArgumentParser(description="Evaluate Recurloop on public Hugging Face benchmarks")
    parser.add_argument("--model", required=True, help="HF repo ID (e.g. zgcagi/Recurloop-1.3B) or local checkpoint dir")
    parser.add_argument("--revision", default=None)
    parser.add_argument("--task", choices=[*PUBLIC_TASKS, "all"], required=True)
    parser.add_argument("--passes", type=int, default=2)
    parser.add_argument("--depth", type=int, default=8)
    parser.add_argument("--backend", choices=["reference", "fast"], default="reference")
    parser.add_argument("--limit", type=int, default=None, help="Evaluate only the first N examples per task")
    parser.add_argument("--shard", default="0/1", help="Zero-based worker/total shard, e.g. 0/8")
    parser.add_argument("--code-grader", choices=["export", "docker"], default="export",
                        help="'export' writes EvalPlus JSONL samples; 'docker' grades via ult-code-grader:1")
    parser.add_argument("--docker-image", default="ult-code-grader:1")
    parser.add_argument("--output", type=Path, default=None, help="Optional JSON summary output path")
    args = parser.parse_args()

    shard, total = map(int, args.shard.split("/"))
    if not 0 <= shard < total:
        parser.error("invalid --shard")

    model, tokenizer, meta = load_model(args.model, args.revision)
    if args.backend == "reference":
        engine = ParallelKV(model, passes=args.passes, depth=args.depth)
    else:
        from ult.fast_engine import FastULTEngine
        engine = FastULTEngine(
            model, model.config.max_position_embeddings,
            prefill_passes=args.passes, decode_passes=args.passes,
            decode_feedback=(args.passes > 1), T=args.depth, use_cudagraph=False,
        )

    tasks = list(PUBLIC_TASKS) if args.task == "all" else [args.task]
    summary = {"model": args.model, "model_sha256": meta["model_sha256"],
               "passes": args.passes, "depth": args.depth, "tasks": {}}

    with torch.inference_mode():
        for task in tasks:
            cases = _load_cases(task)
            if args.limit is not None:
                cases = cases[:args.limit]
            correct = 0
            evaluated = 0
            exported_samples = []
            for idx, case in enumerate(cases):
                if idx % total != shard:
                    continue
                update_base = 1234 + idx
                if case["mode"] == "mc":
                    pred, _ = _score_mc_pairs(engine, tokenizer, case["pairs"], case["metric"], update_base)
                    ok = (pred == case["gold"])
                else:
                    ids = [0] + tokenizer.encode(case["prompt"], add_special_tokens=False).ids
                    budget = min(case["max_new_tokens"], model.config.max_position_embeddings - len(ids))
                    if budget < 1:
                        ids = [0] + ids[-(model.config.max_position_embeddings - 65):]
                        budget = 64
                    res = complete(engine, tokenizer, ids, budget, update_base, case["stops"])
                    completion = res["completion"]
                    if task in ("humanevalplus", "mbppplus"):
                        from .he_code import solution
                        sol = solution(completion, {"prompt": case["prompt"], "entry_point": case.get("entry_point", "")}) if task == "humanevalplus" else completion
                        exported_samples.append({"task_id": case["id"], "solution": sol})
                    ok = _grade_gen(case, completion, args.code_grader, args.docker_image)
                evaluated += 1
                if ok is True:
                    correct += 1
                if evaluated % 50 == 0:
                    pct = f"{100.0 * correct / evaluated:.2f}%" if ok is not None else "exported"
                    print(f"[{task}] {evaluated} done ({pct})", flush=True)

            if exported_samples and args.code_grader == "export":
                sample_path = (args.output.parent if args.output else Path(".")) / f"{task}_samples.jsonl"
                sample_path.parent.mkdir(parents=True, exist_ok=True)
                with sample_path.open("w", encoding="utf-8") as f:
                    for row in exported_samples:
                        f.write(json.dumps(row) + "\n")
                print(f"[{task}] Exported {len(exported_samples)} EvalPlus samples to {sample_path}")
                summary["tasks"][task] = {"evaluated": evaluated, "samples_jsonl": str(sample_path)}
            else:
                acc = round(100.0 * correct / max(evaluated, 1), 2)
                print(f"[{task}] {correct}/{evaluated} = {acc:.2f}%", flush=True)
                summary["tasks"][task] = {"correct": correct, "evaluated": evaluated, "accuracy": acc}

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        print(f"Saved summary to {args.output}")


if __name__ == "__main__":
    main()
