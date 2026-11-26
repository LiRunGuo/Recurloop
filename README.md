# Unified Looped Transformers

ULT uses a shared Transformer core to refine a token's state and a right-shifted feedback connection to pass state across token positions. This repository contains the reference model, the Parallel KV decoding engine and the evaluation protocols for the four paper checkpoints.

| Checkpoint | Training tokens | Validation CE | CORE22 | Extended46 | QA BPB |
|---|---:|---:|---:|---:|---:|
| [ULT-113M](https://huggingface.co/zgcagi/ULT-113M) | 10B | 1.89 | 15.74 | 10.77 | 1.23 |
| [ULT-400M](https://huggingface.co/zgcagi/ULT-400M) | 40B | 1.61 | 27.30 | 19.22 | 1.03 |
| [ULT-766M](https://huggingface.co/zgcagi/ULT-766M) | 80B | 1.43 | 31.86 | 24.62 | 0.97 |
| [ULT-1.3B](https://huggingface.co/zgcagi/ULT-1.3B) | 130B | 1.30 | 44.02 | 37.09 | 0.88 |

These are the scores reported in the paper. The 113M and 400M checkpoints use AI2 Dolma 3 Dolmino Mix (100B-1025). The 766M and 1.3B checkpoints use a selection of ZGCM-1 midtraining data.

## Generate

Use a CUDA-enabled Linux environment with a BF16-capable GPU, PyTorch, Triton and FlashAttention 2. Install a FlashAttention build compatible with your PyTorch and CUDA versions, then install this checkout with `pip install -e .`. Sign in to Hugging Face with read access to the model and evaluation repositories. Model arguments also accept a local checkpoint directory.

```bash
python -m examples.generate --model zgcagi/ULT-113M \
    --prompt "The capital of France is" --max-new-tokens 32
```

The reference generator runs two passes at depth eight with a separate KV cache for each pass. Add `--backend fast` for the optimized Triton/CUDA Graph implementation. The paper's generation scores depend on the implementation, prompt, maximum output length and position-stable initialization. Use the reference evaluation protocol to compare quality and the speed benchmark to reproduce latency measurements.

## Reproduce the experiments

To check the reported 1.3B ten-task mean from archived verdicts, run `python -m evaluation.paper --suite public-base --scale 1.3B` in this checkout. The result rounds to **55.65%**. For fresh model runs, the [evaluation guide](evaluation/README.md) covers the main table and the ten-task public base-model comparison. The [Hugging Face results repository](https://huggingface.co/datasets/zgcagi/ULT-Evaluation) contains our per-question verdicts. Fresh runs and latency measurements require a local copy of the frozen paper inputs. [Release checks](provenance/README.md) report replay coverage and measured latency. Each exported checkpoint includes the original checkpoint SHA-256, the model and tokenizer SHA-256, training step and context length in `provenance.json`.

## Measure decoding speed

```bash
python -m benchmarks.latency --scale 113M --data-dir "$ULT_EVAL_DIR" --output latency-113M.json
```

The benchmark uses one H100, batch size one and 128 forced decode steps. Each of four fixed prompts gets one warmup and three timed repetitions. TTFT includes prefill and selection of the first token. Decode rate excludes prefill. Both columns report the median across the twelve measurements. The strategies are Standard, Cached (2), Cached (3), Full prefix (2), and Full prefix (3).

