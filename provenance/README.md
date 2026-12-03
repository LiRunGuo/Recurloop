# Release checks

All four Hub model revisions are pinned in [the checkpoint manifest](../recurloop/checkpoints.json). The source checkpoint and exported FP32 tensors were compared by name and value, including the tied embedding/output weights. The model repository's LFS SHA-256 was checked against the exported file. Transformers AutoModelForCausalLM and AutoTokenizer loaded for each revision.

The `*.replay.json` files record [benchmark, matching tokens, checked tokens]. One archived prompt per benchmark and scale was replayed with the reference implementation. All 255 checked greedy tokens matched across the 16 prompts. The full 113M validation pass scored 1.8932877189 cross-entropy on 4,194,304 labeled tokens.

The archived correctness decisions cover 33,936 model–question pairs across 22 distinct task/scale combinations. Reaggregation gives a Recurloop-1.3B ten-task mean of 55.6474747865%. These decisions allow quick verification independent of a fresh model run. A fresh 1.3B evaluation ran the first frozen question of all ten public-table benchmarks end to end. All ten correctness decisions matched the archived decisions, including HumanEval+ and MBPP+ in Docker. The quality checks cover selected prompts and one full validation set. The evaluation guide includes commands for fresh full-benchmark runs.

The `*.bench.json` files contain fresh measurements from the release benchmark on one H100 80GB HBM3. The [paper measurements](../benchmarks/reference/) are kept separately. For Recurloop-1.3B, the release run measured 159.44 tokens/s in Standard mode, 148.45 with Full prefix (2), and 146.24 with Full prefix (3). Hardware clocks and the CUDA stack affect latency.

