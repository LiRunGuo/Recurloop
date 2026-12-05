<p align="left">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/recurloop-wordmark-dark-theme.png">
    <img src="assets/recurloop-wordmark.png" alt="Recurloop" width="280">
  </picture>
</p>

# Recurloop Transformer: Superposition Across Depth and Tokens

<p align="left">
  <a href="https://huggingface.co/papers/2612.03907">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="https://huggingface.co/datasets/huggingface/badges/resolve/main/paper-page-md-dark.svg">
      <img src="https://huggingface.co/datasets/huggingface/badges/resolve/main/paper-page-md.svg" alt="Hugging Face Paper Page">
    </picture>
  </a>
</p>

Recurloop refines each token’s representation through a shared Transformer core and carries the resulting hidden state to the next position. This repository provides the model implementation, Parallel KV inference, and evaluation code for four base checkpoints from 113M to 1.3B parameters.

**[Paper (arXiv:2612.03907)](https://arxiv.org/abs/2612.03907)** · **[HF Paper](https://huggingface.co/papers/2612.03907)** · **[Models on Hugging Face](https://huggingface.co/collections/zgcagi/recurloop)** · **[Training data on Hugging Face](https://huggingface.co/datasets/zgcagi/ZGCM-Recurloop-Data)** · [Generate](#generate) · [Architecture](#architecture) · [Evaluation](#evaluation) · [Citation](#citation)

[![Recurloop downstream performance, score versus estimated pretraining compute, and compute at matched validation loss.](assets/recurloop-results.png)](assets/recurloop-results.png)

Recurloop-1.3B averages **55.65%** across ten tasks, compared with **53.60%** for Qwen3.5-2B-Base (left). The center panel compares models with available training-compute estimates. In a separate 400M experiment on a fixed 84B-token dataset, Recurloop reaches the looped baseline’s final validation loss using **41.8%** of its training FLOPs (right).

## Generate

Start with Recurloop-113M on a BF16-capable GPU running Linux (the reference Parallel KV backend also supports a pure PyTorch SDPA fallback when FlashAttention 2 is not installed; Triton + FlashAttention 2 are required only for `--backend fast`). Run:

```bash
git clone https://github.com/zgcagi/Recurloop.git
cd Recurloop
pip install -e .
python -m examples.generate --model zgcagi/Recurloop-113M \
    --prompt "The capital of France is" --max-new-tokens 32
```

You can also load any checkpoint directly via Hugging Face `transformers`:

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

repo = "zgcagi/Recurloop-1.3B"
tokenizer = AutoTokenizer.from_pretrained(repo)
model = AutoModelForCausalLM.from_pretrained(repo, trust_remote_code=True, torch_dtype=torch.bfloat16).cuda().eval()
ids = torch.tensor([[0] + tokenizer.encode("The capital of France is", add_special_tokens=False)], device="cuda")
out = model.generate(ids, max_new_tokens=32, do_sample=False)
print(tokenizer.decode(out[0].tolist()))
```

The [generation example](examples/generate.py) defaults to two passes at depth eight with Parallel KV caching (`--backend fast` enables fused Triton kernels and CUDA Graphs). The model argument also accepts a local checkpoint directory.

## Architecture

[![A Looped Transformer repeats a core vertically. Recurloop also passes state to the next token through a gated feedback stream.](assets/recurloop-architecture.png)](assets/recurloop-architecture.png)

Both **(a)** and **(b)** repeat the core vertically. In **(b)**, the dark blue arrows carry each position’s final state to the next position. **(c)** shows the two inputs to the backbone. One stream starts with the token embedding alone. The other adds gated feedback from the previous state. Dynamic Hyper-Connections mix the streams during the core iterations.

| To follow the implementation | Start here |
| --- | --- |
| Shared core, feedback, and stream mixing | [Model definition](recurloop/modeling_recurloop.py) |
| Per-pass KV caches during generation | [Reference decoder](recurloop/reference.py) |
| Optimized kernels and CUDA Graph execution | [Fast inference engine](recurloop/fast_engine.py) |

## Training and decoding

[![Parallel training with right-shifted feedback, single-pass cached decoding, and full-prefix decoding with a separate KV cache for each pass.](assets/recurloop-training-decoding.png)](assets/recurloop-training-decoding.png)

**(a) Training.** Each pass processes all token positions in parallel. The first pass uses zero feedback. On the next pass, position *t* receives the preceding pass’s state from position *t − 1*. In the three-pass example, passes 2 and 3 contribute next-token loss. Pass 1 learns through the feedback it supplies to pass 2.

**(b) Single-pass cached decoding.** Run one or more passes over the prompt and keep the final pass’s KV cache and last hidden state. Each new token then takes one pass, updates that cache, and supplies the state for the following token. More prompt passes change prefill work while keeping one pass per generated token.

**(c) Full-prefix decoding with Parallel KV.** Each generated token runs all *K* passes. In the two-pass diagram, the dashed arrows carry each pass’s own KV cache forward. The diagonal arrow carries pass 1’s state at the **previous** token into pass 2 at the **current** token. Once the current input token is known, its two passes can run together, and pass 2 predicts the next token. At *K* = 2 this uses two sets of KV caches and avoids recomputing earlier tokens. The paper’s main generation results use this mode with *K* = 2 and eight shared-core iterations per pass.

## Checkpoints and training data

Choose a checkpoint from the [Recurloop model collection](https://huggingface.co/collections/zgcagi/recurloop). The scores below follow the paper’s main comparison.

| Checkpoint | Training tokens | Context (tokens) | Val CE ↓ | CORE22 ↑ | Extended46 ↑ | QA BPB ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [Recurloop-113M](https://huggingface.co/zgcagi/Recurloop-113M) | 10B | 2,048 | 1.89 | 15.74 | 10.77 | 1.23 |
| [Recurloop-400M](https://huggingface.co/zgcagi/Recurloop-400M) | 40B | 4,096 | 1.61 | 27.30 | 19.22 | 1.03 |
| [Recurloop-766M](https://huggingface.co/zgcagi/Recurloop-766M) | 80B | 8,192 | 1.43 | 31.86 | 24.62 | 0.97 |
| [Recurloop-1.3B](https://huggingface.co/zgcagi/Recurloop-1.3B) | 130B | 8,192 | 1.30 | 44.02 | 37.09 | 0.88 |

- **113M and 400M** train on Ai2’s [Dolma 3 Dolmino Mix (100B-1025)](https://huggingface.co/datasets/allenai/dolma3_dolmino_mix-100B-1025).
- **766M and 1.3B** train on a curated mixture from the ZGCM-1 training corpus. The [ZGCM-Recurloop-Data dataset card](https://huggingface.co/datasets/zgcagi/ZGCM-Recurloop-Data) describes the 130B-token release, its composition and how to load the tokenized shards.

Each checkpoint includes a `provenance.json` with its training step and hashes for the source checkpoint, exported weights and tokenizer.

## Evaluation

**Check the paper’s scores.** Recompute the 1.3B ten-task mean (**55.65%**) from the bundled per-task correct and total counts:

```bash
python -m evaluation.paper --suite public-base --scale 1.3B
```

**Evaluate a checkpoint on all 10 public Hugging Face benchmarks (no private files required).** Install grading extras and run `evaluation.public_eval` directly against public Hugging Face datasets (`arc_challenge`, `hellaswag`, `winogrande`, `openbookqa`, `gsm8k`, `math500`, `humanevalplus`, `mbppplus`, `bbh`, `gsm_symbolic`):

```bash
pip install -e '.[grading]'   # in NVIDIA NGC containers, prefix with: PIP_CONSTRAINT=""
python -m evaluation.public_eval --model zgcagi/Recurloop-1.3B --task gsm8k
```

See the [evaluation guide](evaluation/README.md) for all tasks, multi-GPU sharding, Docker code grading, and exact frozen-input paper replay.

**Measure decoding speed.** The [latency benchmark](benchmarks/latency.py) measures time to first token and decoding throughput across all five decoding strategies on a single GPU using built-in standard prompts (or pass `--data-dir "$RECURLOOP_EVAL_DIR"` for exact paper prompt replay). [Release checks](provenance/README.md) report the measured H100 latency and replay coverage.

```bash
python -m benchmarks.latency --scale 113M --output latency-113M.json
```

<details>
<summary>Latency measurement protocol</summary>

The benchmark runs at batch size one with 128 forced decode steps. Each of four fixed prompts gets one warmup and three timed repetitions. Time to first token includes prefill and selection of the first token. Decode rate excludes prefill. Both metrics use the median across the twelve measurements. The five strategies are Standard, Cached (2), Cached (3), Full prefix (2), and Full prefix (3).

</details>

## Citation

```bibtex
@article{feng2026recurloop,
  title   = {Recurloop Transformer: Superposition Across Depth and Tokens},
  author  = {Feng, Wenjun and Shen, Yifei and Liu, Hao and Sun, Jinbo and Guan, Haoxiang and Liang, Guang and Cheng, Xiaoqian and Lin, Zhouchen and Shao, Bin and He, Jiyan},
  journal = {arXiv preprint arXiv:2612.03907},
  year    = {2026},
  url     = {https://arxiv.org/abs/2612.03907}
}
```
