import argparse, json, time
from pathlib import Path
from statistics import median
import torch

from ult.fast_engine import FastULTEngine
from ult.runtime import load_model
from evaluation.assets import Assets, SCALES
from evaluation.release import verify_model

STRATEGIES = [
    ("Standard",        1, 1, False),
    ("Cached (2)",      2, 1, True),
    ("Cached (3)",      3, 1, True),
    ("Full prefix (2)", 2, 2, True),
    ("Full prefix (3)", 3, 3, True),
]

def run_scale(scale, model_id, revision, data_dir, output, decode_steps=128):
    model, _, meta = load_model(model_id or "zgcagi/Recurloop-" + scale, revision)
    verify_model(scale, meta)
    examples = list(Assets(data_dir).rows(f"speed/{scale}.jsonl.gz"))
    if len(examples) != 4:
        raise ValueError("Expected four paper benchmark prompts")
    forced = torch.arange(1223, 1223 + decode_steps, device="cuda", dtype=torch.int64)
    print(f"\n=== {scale} (H100 B=1, 128 tokens, 1 warm-up + 3 timed runs/prompt) ===")
    std_tps = None
    out = {}
    for name, pre_k, dec_k, fb in STRATEGIES:
        max_cap = ((max(len(e["ids"]) for e in examples) + decode_steps + 16 + 255) // 256) * 256
        eng = FastULTEngine(model, model.config.max_position_embeddings, prefill_passes=pre_k, decode_passes=dec_k,
                            decode_feedback=fb, T=8, use_cudagraph=True, max_capacity=max_cap)
        # Engine-level warmup & graph capture
        eng.prefill(examples[0]["ids"], max_new=decode_steps + 8, update_base=examples[0]["update_base"])
        eng.warmup_and_capture()
        for t in forced[:4].split(1):
            eng.step(t)
        torch.cuda.synchronize()

        ttfts, tpss = [], []
        for ex in examples:
            # 1 warm-up run per prompt
            _ = eng.prefill(ex["ids"], max_new=decode_steps + 8, update_base=ex["update_base"]).argmax(-1)
            for t in forced.split(1):
                _ = eng.step(t).argmax(-1)
            torch.cuda.synchronize()
            # 3 timed runs per prompt
            for _ in range(3):
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                _ = eng.prefill(ex["ids"], max_new=decode_steps + 8, update_base=ex["update_base"]).argmax(-1)
                torch.cuda.synchronize()
                ttft = (time.perf_counter() - t0) * 1000.0

                t0 = time.perf_counter()
                for t in forced.split(1):
                    _ = eng.step(t).argmax(-1)
                torch.cuda.synchronize()
                dt = time.perf_counter() - t0
                ttfts.append(ttft)
                tpss.append(decode_steps / dt)

        med_ttft = median(ttfts)
        med_tps = median(tpss)
        if std_tps is None:
            std_tps = med_tps
        ratio = med_tps / std_tps
        print(f"  {name:16s} | TTFT={med_ttft:6.1f} ms | Decode={med_tps:7.2f} tok/s | vsStd={ratio:.3f}x")
        out[name] = dict(ttft_ms=round(med_ttft, 1), decode_tps=round(med_tps, 2), ratio_vs_std=round(ratio, 4))
        del eng
        torch.cuda.empty_cache()

    Path(output).write_text(json.dumps(dict(scale=scale, decode_steps=decode_steps,
        gpu=torch.cuda.get_device_name(), model_sha256=meta["model_sha256"], results=out), indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Reproduce the paper's batch-one latency experiment")
    parser.add_argument("--scale", choices=SCALES, required=True)
    parser.add_argument("--model")
    parser.add_argument("--revision")
    parser.add_argument("--data-dir", required=True, help="Local directory containing the frozen paper inputs")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    run_scale(args.scale, args.model, args.revision, args.data_dir, args.output)
