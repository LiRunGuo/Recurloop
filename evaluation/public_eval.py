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
import os
import random
import re
import subprocess
import sys
import urllib.request
from pathlib import Path
import torch

from recurloop.reference import ParallelKV
from recurloop.runtime import complete, load_model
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

# Standard Wei et al. (2022) / OLMES 8-shot GSM8K CoT demonstrations
_GSM8K_8SHOT = (
    "Question: There are 15 trees in the grove. Grove workers will plant trees in the grove today. After they are done, there will be 21 trees. How many trees did the grove workers plant today?\n"
    "Answer: There are 15 trees originally. Then there were 21 trees after some more were planted. So there must have been 21 - 15 = 6. So the answer is 6.\n\n"
    "Question: If there are 3 cars in the parking lot and 2 more cars arrive, how many cars are in the parking lot?\n"
    "Answer: There are originally 3 cars. 2 more cars arrive. 3 + 2 = 5. So the answer is 5.\n\n"
    "Question: Leah had 32 chocolates and her sister had 42. If they ate 35, how many pieces do they have left in total?\n"
    "Answer: Originally, Leah had 32 chocolates. Her sister had 42. So in total they had 32 + 42 = 74. After eating 35, they had 74 - 35 = 39. So the answer is 39.\n\n"
    "Question: Jason had 20 lollipops. He gave Denny some lollipops. Now Jason has 12 lollipops. How many lollipops did Jason give to Denny?\n"
    "Answer: Jason started with 20 lollipops. Then he had 12 after giving some to Denny. So he gave Denny 20 - 12 = 8. So the answer is 8.\n\n"
    "Question: Shawn has five toys. For Christmas, he got two toys each from his mom and dad. How many toys does he have now?\n"
    "Answer: Shawn started with 5 toys. If he got 2 toys each from his mom and dad, then that is 4 more toys. 5 + 4 = 9. So the answer is 9.\n\n"
    "Question: There were nine computers in the server room. Five more computers were installed each day, from monday to thursday. How many computers are now in the server room?\n"
    "Answer: There were originally 9 computers. For each of 4 days, 5 more computers were added. So 5 * 4 = 20 computers were added. 9 + 20 is 29. So the answer is 29.\n\n"
    "Question: Michael had 58 golf balls. On tuesday, he lost 23 golf balls. On wednesday, he lost 2 more. How many golf balls did he have at the end of wednesday?\n"
    "Answer: Michael started with 58 golf balls. After losing 23 on tuesday, he had 58 - 23 = 35. After losing 2 more, he had 35 - 2 = 33 golf balls. So the answer is 33.\n\n"
    "Question: Olivia has $23. She bought five bagels for $3 each. How much money does she have left?\n"
    "Answer: Olivia had 23 dollars. 5 bagels for 3 dollars each will be 5 x 3 = 15 dollars. So she has 23 - 15 dollars left. 23 - 15 is 8. So the answer is 8.\n\n"
)

# Standard OLMES 3-shot HumanEval+ demo task IDs (select first 3 excluding current task_id)
_HUMANEVAL_DEMO_IDS = ("HumanEval/112", "HumanEval/29", "HumanEval/1", "HumanEval/23")

# Standard OLMES 3-shot MBPP+ prompt demos (select 3 excluding current task_id)
_MBPP_DEMOS = {
    "2": (
        "Please provide a self-contained Python script that solves the following problem in a markdown code block:\n"
        "```\n"
        "Write a function to find the similar elements from the given two tuple lists.\n"
        "assert similar_elements((3, 4, 5, 6),(5, 7, 4, 10)) == (4, 5)\n"
        "```\n"
        "Here is the completed function:\n\n"
        "```python\n"
        "def similar_elements(test_tup1, test_tup2):\n"
        "    res = tuple(set(test_tup1) & set(test_tup2))\n"
        "    return (res)\n"
        "```"
    ),
    "3": (
        "Please provide a self-contained Python script that solves the following problem in a markdown code block:\n"
        "```\n"
        "Write a python function to identify non-prime numbers.\n"
        "assert is_not_prime(2) == False\n"
        "```\n"
        "Here is the completed function:\n\n"
        "```python\n"
        "import math\n"
        "def is_not_prime(n):\n"
        "    result = False\n"
        "    for i in range(2, int(math.sqrt(n)) + 1):\n"
        "        if n % i == 0:\n"
        "            result = True\n"
        "    return result\n"
        "```"
    ),
    "4": (
        "Please provide a self-contained Python script that solves the following problem in a markdown code block:\n"
        "```\n"
        "Write a function to find the largest integers from a given list of numbers using heap queue algorithm.\n"
        "assert heap_queue_largest( [25, 35, 22, 85, 14, 65, 75, 22, 58],3)==[85, 75, 65] \n"
        "```\n"
        "Here is the completed function:\n\n"
        "```python\n"
        "import heapq as hq\n"
        "def heap_queue_largest(nums, n):\n"
        "    largest_nums = hq.nlargest(n, nums)\n"
        "    return largest_nums\n"
        "```"
    ),
    "5": (
        "Please provide a self-contained Python script that solves the following problem in a markdown code block:\n"
        "```\n"
        "Write a function to find the number of ways to fill it with 2 x 1 dominoes for the given 3 x n board.\n"
        "assert count_ways(2) == 3\n"
        "```\n"
        "Here is the completed function:\n\n"
        "```python\n"
        "def count_ways(n):\n"
        "    A = [0] * (n + 1)\n"
        "    B = [0] * (n + 1)\n"
        "    A[0] = 1\n"
        "    A[1] = 0\n"
        "    B[0] = 0\n"
        "    B[1] = 1\n"
        "    for i in range(2, n + 1):\n"
        "        A[i] = A[i - 2] + 2 * B[i - 1]\n"
        "        B[i] = A[i - 1] + B[i - 2]\n"
        "    return A[n]\n"
        "```"
    ),
}


def _clean_hellaswag(text: str) -> str:
    """Standard lm-eval / OLMES HellaSwag WikiHow tag cleanup."""
    text = text.strip()
    text = text.replace(" [title]", ". ")
    text = re.sub(r"\[.*?\]", "", text)
    text = text.replace("  ", " ")
    return text.strip()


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
        base = os.environ.get(
            "BBH_COT_BASE_URL",
            "https://raw.githubusercontent.com/suzgunmirac/BIG-Bench-Hard/main/cot-prompts",
        ).rstrip("/")
        url = f"{base}/{subtask}.txt"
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
        prompt = f"{body}\n\nQ: {question}\nA: Let's think step by step.\n"
        n_toks = 1 + len(tokenizer.encode(prompt, add_special_tokens=False).ids)
        if n_toks <= max_prompt_tokens or not examples:
            return prompt
        examples.pop(0)


def _math_4shot_prefix() -> str:
    from ._minerva_math_utils import list_fewshot_samples
    parts = []
    for ex in list_fewshot_samples():
        parts.append(f"Problem:\n{ex['problem']}\n\nSolution: {ex['solution']}\n\n")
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
        lengths.append(max(len(continuation.strip()), 1))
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
        ds = load_dataset("allenai/hellaswag")
        demos = rng.sample(list(ds["train"]), 10)
        prefix = ""
        for ex in demos:
            ctx = _clean_hellaswag(f"{ex['activity_label']}: {ex['ctx_a']} {ex['ctx_b'].capitalize()}")
            ans = _clean_hellaswag(ex["endings"][int(ex["label"])])
            prefix += f"{ctx} {ans}\n\n"
        cases = []
        for idx, ex in enumerate(ds["validation"]):
            ctx = prefix + _clean_hellaswag(f"{ex['activity_label']}: {ex['ctx_a']} {ex['ctx_b'].capitalize()}")
            cases.append({
                "id": str(ex.get("ind", idx)),
                "mode": "mc",
                "metric": "acc_norm",
                "pairs": [(ctx, " " + _clean_hellaswag(e)) for e in ex["endings"]],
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
                "prompt": f"{_GSM8K_8SHOT}Question: {ex['question']}\nAnswer:",
                "max_new_tokens": 512,
                "stops": ("Question:", "</s>", "<|im_end|>", "\n\n"),
                "gold": gold,
            })
        return cases

    if task == "math500":
        math_prefix = _math_4shot_prefix()
        split = load_dataset("HuggingFaceH4/MATH-500", split="test")
        cases = []
        for idx, ex in enumerate(split):
            cases.append({
                "id": str(idx),
                "unique_id": str(ex.get("unique_id", idx)),
                "mode": "gen",
                "task": "math500",
                "prompt": f"{math_prefix}Problem:\n{ex['problem']}\n\nSolution:",
                "max_new_tokens": 1024,
                "stops": ("Problem:",),
                "gold": ex["answer"],
                "solution": ex.get("solution", ""),
            })
        return cases

    if task == "humanevalplus":
        split = list(load_dataset("evalplus/humanevalplus", split="test"))
        by_id = {ex["task_id"]: ex for ex in split}
        cases = []
        for ex in split:
            demo_ids = [tid for tid in _HUMANEVAL_DEMO_IDS if tid != ex["task_id"]][:3]
            prefix = ""
            for tid in demo_ids:
                dex = by_id[tid]
                prefix += f"```python\n{dex['prompt']}{dex['canonical_solution'].rstrip()}\n```\n\n"
            cases.append({
                "id": ex["task_id"],
                "mode": "gen",
                "task": "humanevalplus",
                "prompt": f"{prefix}```python\n{ex['prompt']}",
                "raw_prompt": ex["prompt"],
                "max_new_tokens": 1024,
                "stops": ("\nclass", "\nif", "\nprint", "\n#", "\n```", "\n```\n\n", "<|eot_id|>"),
                "entry_point": ex["entry_point"],
                "test": ex["test"],
            })
        return cases

    if task == "mbppplus":
        split = load_dataset("evalplus/mbppplus", split="test")
        cases = []
        for ex in split:
            tid = str(ex["task_id"])
            if tid == "2":
                order = ("5", "3", "4")
            elif tid == "3":
                order = ("2", "5", "4")
            elif tid == "4":
                order = ("2", "3", "5")
            else:
                order = ("2", "3", "4")
            prefix = "\n\n\n".join(_MBPP_DEMOS[k] for k in order)
            prompt = (
                f"{prefix}\n\n\n"
                "Please provide a self-contained Python script that solves the following problem in a markdown code block:\n"
                f"```\n{ex['prompt'].strip()}\n{ex['test_list'][0]}\n```\n"
                "Here is the completed function:\n\n```python\n"
            )
            cases.append({
                "id": tid,
                "mode": "gen",
                "task": "mbppplus",
                "prompt": prompt,
                "max_new_tokens": 512,
                "stops": ("```", '\n"""', "\nassert", "\n#"),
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
                    "prompt": f"{cot_body}\n\nQ: {ex['input']}\nA: Let's think step by step.\n",
                    "max_new_tokens": 1024,
                    "stops": ("</s>", "\nQ:", "\n\n"),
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


def _grade_gen(case, completion, code_mode="export", docker_image="recurloop-code-grader:1"):
    task = case["task"]
    if task in ("gsm8k", "gsm_symbolic"):
        return numeric_answer(completion) == numeric_answer(str(case["gold"]))
    if task == "bbh":
        hits = re.findall(r"(?<=the answer is )(.*?)(?:\.|$)", completion)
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
        if code_mode == "local":
            from .score_corrections import corrected_test
            if task == "humanevalplus":
                from .he_code import solution
                code = solution(completion, {"prompt": case["raw_prompt"], "entry_point": case["entry_point"]})
                test = case["test"] + f"\ncheck({case['entry_point']})"
            else:
                code = _extract_code_block(completion)
                test = case["test"]
            payload = dict(
                code=code,
                test=corrected_test(task, str(case["id"]), test),
                task=task,
                child=Path(__file__).with_name("code_child.py").read_text(),
            )
            supervisor = Path(__file__).with_name("sandbox.py").read_text()
            try:
                proc = subprocess.run(
                    [sys.executable, "-I", "-B", "-c", supervisor],
                    input=json.dumps(payload), text=True, capture_output=True, timeout=60,
                )
            except subprocess.TimeoutExpired:
                return False
            if proc.returncode == 0 and proc.stdout.strip():
                try:
                    return bool(json.loads(proc.stdout)["passed"])
                except Exception:
                    return False
            return False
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
    parser.add_argument("--code-grader", choices=["export", "docker", "local"], default="export",
                        help="'export' writes EvalPlus JSONL samples; 'docker' grades via recurloop-code-grader:1; 'local' grades in isolated Python subprocess")
    parser.add_argument("--docker-image", default="recurloop-code-grader:1")
    parser.add_argument("--output", type=Path, default=None, help="Optional JSON summary output path")
    args = parser.parse_args()

    shard, total = map(int, args.shard.split("/"))
    if not 0 <= shard < total:
        parser.error("invalid --shard")

    model, tokenizer, meta = load_model(args.model, args.revision)
    if args.backend == "reference":
        engine = ParallelKV(model, passes=args.passes, depth=args.depth)
    else:
        from recurloop.fast_engine import FastRecurloopEngine
        engine = FastRecurloopEngine(
            model, model.config.max_position_embeddings,
            prefill_passes=args.passes, decode_passes=args.passes,
            decode_feedback=(args.passes > 1), T=args.depth,
            use_cudagraph=True, max_capacity=model.config.max_position_embeddings,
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
