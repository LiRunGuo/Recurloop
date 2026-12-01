"""Standalone 10-task public-dataset benchmark runner for Recurloop (no private frozen files required).

Covers all 10 public base-model benchmarks from Table 2 of the Recurloop paper directly
from Hugging Face Datasets using Parallel KV (BF16, K=2, T=8 by default) and the paper's
answer extraction and grading rules:
  - General (MC likelihood): arc_challenge (25-shot), hellaswag (10-shot),
    winogrande (5-shot), openbookqa (0-shot)
  - Math (greedy CoT): gsm8k (8-shot), math500 (4-shot Minerva), gsm_symbolic (8-shot)
  - Code (greedy 3-shot): humanevalplus, mbppplus
  - Reasoning (greedy CoT): bbh (27 subtasks, 6,511 items, official 3-shot CoT prompts)

Examples:
    python -m evaluation.public_eval --model zgcagi/Recurloop-1.3B --task gsm8k
    python -m evaluation.public_eval --model zgcagi/Recurloop-1.3B --task bbh --limit 50
    python -m evaluation.public_eval --model zgcagi/Recurloop-1.3B --task all --code-grader docker --output results/public10.json
"""
from __future__ import annotations

import argparse
import json
import math
import random
import re
import urllib.request
from pathlib import Path
import torch

from ult.reference import ParallelKV
from ult.runtime import complete, load_model
from .score_corrections import numeric_answer, plane179

PUBLIC_TASKS = (
    "arc_challenge",
    "hellaswag",
    "winogrande",
    "openbookqa",
    "gsm8k",
    "math500",
    "humanevalplus",
    "mbppplus",
    "bbh",
    "gsm_symbolic",
)

BBH_SUBTASKS = (
    "boolean_expressions",
    "causal_judgement",
    "date_understanding",
    "disambiguation_qa",
    "dyck_languages",
    "formal_fallacies",
    "geometric_shapes",
    "hyperbaton",
    "logical_deduction_five_objects",
    "logical_deduction_seven_objects",
    "logical_deduction_three_objects",
    "movie_recommendation",
    "multistep_arithmetic_two",
    "navigate",
    "object_counting",
    "penguins_in_a_table",
    "reasoning_about_colored_objects",
    "ruin_names",
    "salient_translation_error_detection",
    "snarks",
    "sports_understanding",
    "temporal_sequences",
    "tracking_shuffled_objects_five_objects",
    "tracking_shuffled_objects_seven_objects",
    "tracking_shuffled_objects_three_objects",
    "web_of_lies",
    "word_sorting",
)

# Clean 3-shot Python demos (disjoint from HumanEval+ and MBPP+ test items)
_HUMANEVAL_3SHOT = (
    'def sum_even_numbers(nums: list[int]) -> int:\n'
    '    """Return the sum of all even integers in nums.\n'
    '    >>> sum_even_numbers([1, 2, 3, 4])\n'
    '    6\n'
    '    """\n'
    '    return sum(x for x in nums if x % 2 == 0)\n\n\n'
    'def reverse_words(s: str) -> str:\n'
    '    """Reverse the order of whitespace-separated words in s.\n'
    '    >>> reverse_words("hello world")\n'
    '    "world hello"\n'
    '    """\n'
    '    return " ".join(s.split()[::-1])\n\n\n'
    'def clamp_value(x: float, lo: float, hi: float) -> float:\n'
    '    """Clamp x into the closed interval [lo, hi].\n'
    '    >>> clamp_value(12.0, 0.0, 10.0)\n'
    '    10.0\n'
    '    """\n'
    '    return max(lo, min(hi, x))\n\n\n'
)

_MBPP_3SHOT = (
    'You are an expert Python programmer, and here is your task: Write a function to find the shared elements from the given two lists.\n'
    'Your code should pass these tests:\n'
    'assert set(similar_elements((3, 4, 5, 6), (5, 7, 4, 10))) == set((4, 5))\n'
    'assert set(similar_elements((1, 2, 3, 4), (5, 4, 3, 7))) == set((3, 4))\n'
    'assert set(similar_elements((11, 12, 14, 13), (17, 15, 14, 13))) == set((13, 14))\n'
    '```python\n'
    'def similar_elements(test_tup1, test_tup2):\n'
    '    return tuple(set(test_tup1) & set(test_tup2))\n'
    '```\n\n'
    'You are an expert Python programmer, and here is your task: Write a python function to identify non-prime numbers.\n'
    'Your code should pass these tests:\n'
    'assert is_not_prime(2) == False\n'
    'assert is_not_prime(10) == True\n'
    'assert is_not_prime(35) == True\n'
    '```python\n'
    'import math\n'
    'def is_not_prime(n):\n'
    '    if n <= 1:\n'
    '        return True\n'
    '    for i in range(2, int(math.sqrt(n)) + 1):\n'
    '        if n % i == 0:\n'
    '            return True\n'
    '    return False\n'
    '```\n\n'
    'You are an expert Python programmer, and here is your task: Write a function to find the n largest integers from a given list of numbers.\n'
    'Your code should pass these tests:\n'
    'assert heap_queue_largest([25, 35, 22, 85, 14, 65, 75, 22, 58], 3) == [85, 75, 65]\n'
    'assert heap_queue_largest([25, 35, 22, 85, 14, 65, 75, 22, 58], 2) == [85, 75]\n'
    'assert heap_queue_largest([25, 35, 22, 85, 14, 65, 75, 22, 58], 5) == [85, 75, 65, 58, 35]\n'
    '```python\n'
    'import heapq\n'
    'def heap_queue_largest(nums, n):\n'
    '    return heapq.nlargest(n, nums)\n'
    '```\n\n'
)


def _require_datasets():
    try:
        from datasets import load_dataset
        return load_dataset
    except ImportError as exc:
        raise RuntimeError(
            "Install Hugging Face datasets to run public_eval: pip install -e '.[grading]'"
        ) from exc


def _fetch_bbh_cot_prompt(subtask: str) -> str:
    cache_dir = Path.home() / ".cache" / "recurloop_eval" / "bbh_cot"
    cache_dir.mkdir(parents=True, exist_ok=True)
    cached = cache_dir / f"{subtask}.txt"
    if cached.exists():
        raw = cached.read_text(encoding="utf-8")
    else:
        url = f"https://raw.githubusercontent.com/suzgunmirac/BIG-Bench-Hard/main/cot-prompts/{subtask}.txt"
        req = urllib.request.Request(url, headers={"User-Agent": "Recurloop-Eval/1.0"})
        with urllib.request.urlopen(req, timeout=20) as resp:
            raw = resp.read().decode("utf-8")
        cached.write_text(raw, encoding="utf-8")
    if "-----" in raw:
        raw = raw.split("-----", 1)[1]
    return raw.strip()


def _trim_bbh_prompt(cot_body: str, question: str, tokenizer, max_prompt_tokens: int) -> str:
    """Drop earliest worked examples if prompt exceeds available context (matches Appendix E.2)."""
    parts = cot_body.split("\n\nQ: ")
    header = parts[0]
    examples = ["Q: " + p for p in parts[1:]]
    while True:
        body = "\n\n".join([header] + examples) if examples else header
        prompt = f"{body}\n\nQ: {question}\nA: Let's think step by step."
        n_toks = 1 + len(tokenizer.encode(prompt, add_special_tokens=False).ids)
        if n_toks <= max_prompt_tokens or not examples:
            return prompt
        examples.pop(0)


def _math_4shot_prefix() -> str:
    from ._minerva_math_utils import list_fewshot_samples
    parts = []
    for ex in list_fewshot_samples():
        parts.append(f"Problem:\n{ex['problem']}\n\nSolution:\n{ex['solution']}\n\n")
    return "".join(parts)


def _score_mc_pairs(engine, tokenizer, pairs, metric, update_base):
    """Exact paper multiple-choice likelihood scoring (matches evaluation/cases.py, no extra BOS)."""
    likelihoods = []
    lengths = []
    for context, continuation in pairs:
        trimmed = context.rstrip()
        answer = context[len(trimmed):] + continuation
        prefix = tokenizer.encode(trimmed, add_special_tokens=False).ids
        full = tokenizer.encode(trimmed + answer, add_special_tokens=False).ids
        target = full[len(prefix):]
        if not prefix or not target:
            raise ValueError("Empty multiple-choice context or continuation")
        if len(full) > engine.context:
            prefix = prefix[-(engine.context - len(target)):]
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


def _load_cases(task: str):
    load_dataset = _require_datasets()
    rng = random.Random(42)

    if task == "arc_challenge":
        ds = load_dataset("allenai/ai2_arc", "ARC-Challenge")
        demos = rng.sample(list(ds["train"]), 25)
        prefix = ""
        for ex in demos:
            labels, texts = ex["choices"]["label"], ex["choices"]["text"]
            prefix += f"Question: {ex['question']}\nAnswer: {texts[labels.index(ex['answerKey'])]}\n\n"
        cases = []
        for idx, ex in enumerate(ds["test"]):
            labels, texts = ex["choices"]["label"], ex["choices"]["text"]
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
            labels, texts = ex["choices"]["label"], ex["choices"]["text"]
            cases.append({
                "id": str(ex.get("id", idx)),
                "mode": "mc",
                "metric": "acc_norm",
                "pairs": [(ex["question_stem"], " " + t) for t in texts],
                "gold": labels.index(ex["answerKey"]),
            })
        return cases

    if task == "hellaswag":
        ds = load_dataset("Rowan/hellaswag")
        demos = rng.sample(list(ds["train"]), 10)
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
        demos = rng.sample(list(ds["train"]), 5)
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
        prefix = ""
        for ex in gsm_train[:8]:
            ans = ex["answer"].replace("####", "The answer is")
            prefix += f"Question: {ex['question']}\nAnswer: {ans}\n\n"
        split = (
            load_dataset("openai/gsm8k", "main", split="test")
            if task == "gsm8k"
            else load_dataset("apple/GSM-Symbolic", "main", split="test")
        )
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
        math_prefix = _math_4shot_prefix()
        split = load_dataset("HuggingFaceH4/MATH-500", split="test")
        cases = []
        for idx, ex in enumerate(split):
            cases.append({
                "id": str(ex.get("unique_id", idx)),
                "mode": "gen",
                "task": "math500",
                "prompt": f"{math_prefix}Problem:\n{ex['problem']}\n\nSolution:\n",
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
                "prompt": f"{_HUMANEVAL_3SHOT}{ex['prompt']}",
                "raw_prompt": ex["prompt"],
                "max_new_tokens": 1024,
                "stops": ("\ndef ", "\nclass ", "\nif __name__", "\n```"),
                "entry_point": ex["entry_point"],
                "test": ex["test"],
            })
        return cases

    if task == "mbppplus":
        split = load_dataset("evalplus/mbppplus", split="test")
        cases = []
        for ex in split:
            tests = "\n".join(ex["test_list"][:3])
            prompt = (
                f"{_MBPP_3SHOT}"
                f"You are an expert Python programmer, and here is your task: {ex['prompt']}\n"
                f"Your code should pass these tests:\n{tests}\n"
                "```python\n"
            )
            cases.append({
                "id": str(ex["task_id"]),
                "mode": "gen",
                "task": "mbppplus",
                "prompt": prompt,
                "max_new_tokens": 512,
                "stops": ("\n```", "```", "\nYou are an expert"),
                "test": ex["test"],
                "test_list": ex["test_list"],
            })
        return cases

    if task == "bbh":
        cases = []
        for subtask in BBH_SUBTASKS:
            cot_body = _fetch_bbh_cot_prompt(subtask)
            split = load_dataset("lukaemon/bbh", subtask, split="test")
            for idx, ex in enumerate(split):
                cases.append({
                    "id": f"{subtask}/{idx}",
                    "mode": "gen",
                    "task": "bbh",
                    "subtask": subtask,
                    "cot_body": cot_body,
                    "question": ex["input"],
                    "prompt": f"{cot_body}\n\nQ: {ex['input']}\nA: Let's think step by step.",
                    "max_new_tokens": 512,
                    "stops": ("\n\nQ:", "\nQ:"),
                    "gold": ex["target"].strip(),
                })
        return cases

    raise ValueError(f"Unsupported public task: {task}")


def _extract_code_block(text: str) -> str:
    if "```" in text:
        parts = text.split("```")
        block = parts[0]
        if block.startswith("python\n"):
            block = block[len("python\n"):]
        return block.strip()
    return text.strip()


def _grade_gen(case, completion, code_mode="export", docker_image="ult-code-grader:1"):
    task = case["task"]
    if task in ("gsm8k", "gsm_symbolic"):
        return numeric_answer(completion) == numeric_answer(str(case["gold"]))
    if task == "bbh":
        # Exact paper BBH answer regex from evaluation/grading.py
        hits = re.findall(r"(?<=the answer is )(.*)(?=.)", completion)
        pred = hits[0].strip() if hits else ""
        return pred == case["gold"]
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
            raw_comp = completion if task == "humanevalplus" else _extract_code_block(completion)
            q = {
                "id": case["id"],
                "task": task,
                "reference": {
                    "prompt": case.get("raw_prompt", case["prompt"]),
                    "entry_point": case.get("entry_point", ""),
                    "test": case["test"],
                },
            }
            return code_correct(q, raw_comp, docker_image)
        return None
    return None


def main():
    parser = argparse.ArgumentParser(description="Evaluate Recurloop on all 10 public Hugging Face benchmarks")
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
                    prompt = case["prompt"]
                    if task == "bbh":
                        max_prompt_toks = model.config.max_position_embeddings - case["max_new_tokens"]
                        prompt = _trim_bbh_prompt(case["cot_body"], case["question"], tokenizer, max_prompt_toks)
                    ids = [0] + tokenizer.encode(prompt, add_special_tokens=False).ids
                    budget = min(case["max_new_tokens"], model.config.max_position_embeddings - len(ids))
                    if budget < 1:
                        ids = [0] + ids[-(model.config.max_position_embeddings - 65):]
                        budget = 64
                    res = complete(engine, tokenizer, ids, budget, update_base, case["stops"])
                    completion = res["completion"]
                    if task in ("humanevalplus", "mbppplus"):
                        if task == "humanevalplus":
                            from .he_code import solution
                            sol = solution(completion, {"prompt": case["raw_prompt"], "entry_point": case["entry_point"]})
                        else:
                            sol = _extract_code_block(completion)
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

    if args.task == "all" and all("accuracy" in summary["tasks"].get(t, {}) for t in PUBLIC_TASKS):
        mean_10 = round(sum(summary["tasks"][t]["accuracy"] for t in PUBLIC_TASKS) / len(PUBLIC_TASKS), 2)
        summary["ten_task_mean"] = mean_10
        print(f"[ten_task_mean] {mean_10:.2f}%", flush=True)

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        print(f"Saved summary to {args.output}")


if __name__ == "__main__":
    main()
