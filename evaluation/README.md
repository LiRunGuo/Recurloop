# Reproduce ULT scores

## Check the published numbers

Run this on CPU to rebuild scores from the archived, audited question-level verdicts. The command verifies each verdict file's release checksum, unique question IDs and denominator. From a checkout, this CPU-only command requires Python and `huggingface-hub`.

```bash
python -m evaluation.paper --suite public-base --scale 1.3B
python -m evaluation.paper --suite main --scale 113M
```

## Evaluate the weights

Set `ULT_EVAL_DIR` to a local copy of the frozen paper inputs. The results repository contains only ULT verdicts. The commands below require the original prepared inputs, including the paper prompts, seeding metadata and validation slices.

Use a Linux system with CUDA. The release was tested on an H100 with PyTorch 2.7.0a0 (NVIDIA 25.04), Transformers 4.52.3, FlashAttention 2.7.3, Triton 3.2.0 and Tokenizers 0.21.1. The `main` suite supports 113M, 400M, 766M and 1.3B. The `public-base` suite evaluates ULT-1.3B.

```bash
pip install -e '.[grading]'
docker build -t ult-code-grader:1 -f evaluation/Dockerfile evaluation/

python -m evaluation.run --data-dir "$ULT_EVAL_DIR" --suite main --scale 113M --task gsm8k --output results/gsm8k.db
python -m evaluation.score --data-dir "$ULT_EVAL_DIR" results/gsm8k.db --task gsm8k

python -m evaluation.run --data-dir "$ULT_EVAL_DIR" --suite public-base --scale 1.3B --output results/public-base.db
python -m evaluation.score --data-dir "$ULT_EVAL_DIR" results/public-base.db --output results/public-base.json
```

A quick GPU installation check uses `--limit 1` on the first command. Running the same command again without the limit resumes from saved predictions. Metrics require the full denominator. Omit `--task` from both commands to run and score an entire suite. Code grading requires access to a Docker daemon and runs each completion in a fresh, unprivileged container with the network disabled.

Across GPUs, give each worker a distinct file and a zero-based shard, for example `--shard 0/8 --output results/run-0.db` through `--shard 7/8 --output results/run-7.db`. Then run `python -m evaluation.score --data-dir "$ULT_EVAL_DIR" results/run-*.db`. The scorer checks checkpoint identity, protocol revision, missing IDs and duplicate IDs before it emits a score.

| Measurement | Protocol |
|---|---|
| Validation CE | K=2, T=8 on frozen endpoint validation slices. Sum next-token losses over non-masked labels, then divide by their token count. |
| CORE22 / Extended46 | Three fixed demonstration seeds, fixed per-example recurrent initialization, choice rotations and binary class balancing. Subtract each task's chance baseline and divide by the available headroom before macro-averaging. |
| OLMES QA BPB | Score reference continuations by likelihood at context 2,048 (113M and 400M) or 8,192 (766M and 1.3B). Compute bits per UTF-8 byte per document, average within leaves and recursively average the children of the OLMES QA group. |
| GSM8K / MATH-500 | Greedy generation on 1,319 and 500 questions. Use numeric-answer extraction for GSM8K and OLMES flexible exact match for MATH-500. |
| HumanEval+ / MBPP+ | One greedy completion per problem on 164 and 378 questions. Use the frozen few-shot prompts, output caps and augmented tests. |
| ARC-C / HellaSwag / WinoGrande / OpenBookQA | Rank candidate continuations using the frozen prompts and each task's declared normalization. |
| BBH / GSM-Symbolic | 6,511 and 5,000 questions. Apply the answer extraction specified for each task. The public table gives equal weight to each of its ten benchmark percentages. |

All generation commands use the reference BF16 implementation with Parallel KV, two prefill passes, two decode passes, and depth eight. Each prompt has its own frozen token budget, stop strings and initialization index. The speed benchmark runs the optimized kernels separately. A change in GPU arithmetic or library version can alter a greedy token and the rest of its completion.

## Evaluation sources

The CORE task bundle follows nanochat and Parcae. The QA group and flexible MATH scoring follow OLMES. HumanEval+ and MBPP+ use EvalPlus. The release pins checksums for the prepared local inputs. The adapted MATH grader is sourced from OLMES at commit `ebdc48f57f0e21549f16719b1670a8a4341c8155`. [nanochat](https://github.com/karpathy/nanochat) · [OLMES](https://github.com/allenai/olmes) · [EvalPlus](https://github.com/evalplus/evalplus)

