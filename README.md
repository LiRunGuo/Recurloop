# Unified Looped Transformer: Superposition Across Depth and Tokens

ULT refines each token’s representation through a shared Transformer core and carries the resulting hidden state to the next position. This repository provides the model implementation, Parallel KV inference, and evaluation code for four base checkpoints from 113M to 1.3B parameters.

**[Models on Hugging Face](https://huggingface.co/collections/zgcagi/ult)** · **[Training data on Hugging Face](https://huggingface.co/datasets/zgcagi/ZGCM-ULT-Loop-Data)** · [Generate](#generate) · [Architecture](#architecture) · [Evaluation](#evaluation)

[![ULT downstream performance, score versus estimated pretraining compute, and compute at matched validation loss.](assets/ult-results.png)](assets/ult-results.png)

ULT-1.3B averages **55.65%** across ten tasks, compared with **53.60%** for Qwen3.5-2B-Base (left). The center panel compares models with available training-compute estimates. In a separate 400M experiment on a fixed 84B-token dataset, ULT reaches the looped baseline’s final validation loss using **41.8%** of its training FLOPs (right).

## Generate

Start with ULT-113M on a BF16-capable GPU running Linux. Install PyTorch, Triton and a FlashAttention 2 build compatible with your CUDA environment. With read access to the GitHub and Hugging Face repositories, run:

```bash
git clone https://github.com/zgcagi/ULT.git
cd ULT
pip install -e .
python -m examples.generate --model zgcagi/ULT-113M \
    --prompt "The capital of France is" --max-new-tokens 32
```

The [generation example](examples/generate.py) defaults to two passes at depth eight, with a separate KV cache for each pass. Add `--backend fast` for the optimized Triton and CUDA Graph implementation. The model argument also accepts a local checkpoint directory.

## Architecture

[![A Looped Transformer repeats a core vertically. ULT also passes state to the next token through a gated feedback stream.](assets/ult-architecture.png)](assets/ult-architecture.png)

Both **(a)** and **(b)** repeat the core vertically. In **(b)**, the dark blue arrows carry each position’s final state to the next position. **(c)** shows the two inputs to the backbone. One stream starts with the token embedding alone. The other adds gated feedback from the previous state. Dynamic Hyper-Connections mix the streams during the core iterations.

| To follow the implementation | Start here |
| --- | --- |
| Shared core, feedback, and stream mixing | [Model definition](ult/modeling_ult.py) |
| Per-pass KV caches during generation | [Reference decoder](ult/reference.py) |
| Optimized kernels and CUDA Graph execution | [Fast inference engine](ult/fast_engine.py) |

## Checkpoints and training data

Choose a checkpoint from the [ULT model collection](https://huggingface.co/collections/zgcagi/ult). The scores below follow the paper’s main comparison.

| Checkpoint | Training tokens | Context (tokens) | Val CE ↓ | CORE22 ↑ | Extended46 ↑ | QA BPB ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [ULT-113M](https://huggingface.co/zgcagi/ULT-113M) | 10B | 2,048 | 1.89 | 15.74 | 10.77 | 1.23 |
| [ULT-400M](https://huggingface.co/zgcagi/ULT-400M) | 40B | 4,096 | 1.61 | 27.30 | 19.22 | 1.03 |
| [ULT-766M](https://huggingface.co/zgcagi/ULT-766M) | 80B | 8,192 | 1.43 | 31.86 | 24.62 | 0.97 |
| [ULT-1.3B](https://huggingface.co/zgcagi/ULT-1.3B) | 130B | 8,192 | 1.30 | 44.02 | 37.09 | 0.88 |

- **113M and 400M** train on Ai2’s [Dolma 3 Dolmino Mix (100B-1025)](https://huggingface.co/datasets/allenai/dolma3_dolmino_mix-100B-1025).
- **766M and 1.3B** train on a curated mixture from the ZGCM-1 training corpus. The [ZGCM-ULT-Loop-Data dataset card](https://huggingface.co/datasets/zgcagi/ZGCM-ULT-Loop-Data) describes the 130B-token release, its composition and how to load the tokenized shards.

Each checkpoint includes a `provenance.json` with its training step and hashes for the source checkpoint, exported weights and tokenizer.

## Evaluation

**Check the paper’s scores.** Recompute the 1.3B ten-task mean (**55.65%**) from the bundled per-task correct and total counts:

```bash
python -m evaluation.paper --suite public-base --scale 1.3B
```

**Evaluate a checkpoint.** The [evaluation guide](evaluation/README.md) documents the required inputs, prompt settings and scoring protocols for the four-scale main comparison and the 1.3B public base-model comparison. It includes commands to generate predictions, score them and resume a run.

**Measure decoding speed.** Set `ULT_EVAL_DIR` to a local copy of the frozen paper inputs. The [latency benchmark](benchmarks/latency.py) measures time to first token and decoding throughput on a single H100. [Release checks](provenance/README.md) report the measured latency and replay coverage.

```bash
python -m benchmarks.latency --scale 113M --data-dir "$ULT_EVAL_DIR" --output latency-113M.json
```

<details>
<summary>Latency measurement protocol</summary>

The benchmark runs at batch size one with 128 forced decode steps. Each of four fixed prompts gets one warmup and three timed repetitions. Time to first token includes prefill and selection of the first token. Decode rate excludes prefill. Both metrics use the median across the twelve measurements. The five strategies are Standard, Cached (2), Cached (3), Full prefix (2), and Full prefix (3).

</details>
