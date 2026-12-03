import argparse
from recurloop.runtime import load_model, complete
from recurloop.reference import ParallelKV


def main():
    p = argparse.ArgumentParser(description="Generate from a Recurloop base checkpoint")
    p.add_argument("--model", required=True)
    p.add_argument("--revision")
    p.add_argument("--prompt", required=True)
    p.add_argument("--backend", choices=["reference","fast"], default="reference")
    p.add_argument("--max-new-tokens", type=int, default=64)
    p.add_argument("--update", type=int, default=0)
    a = p.parse_args()
    model, tok, _ = load_model(a.model, a.revision)
    ids = [0] + tok.encode(a.prompt,add_special_tokens=False).ids
    if len(ids)+a.max_new_tokens > model.config.max_position_embeddings:
        p.error("prompt and requested output exceed the checkpoint context")
    if a.backend == "reference":
        engine = ParallelKV(model)
    else:
        from recurloop.fast_engine import FastRecurloopEngine
        engine = FastRecurloopEngine(model,model.config.max_position_embeddings,max_capacity=len(ids)+a.max_new_tokens)
    print(complete(engine,tok,ids,a.max_new_tokens,a.update)["completion"])


if __name__ == "__main__":
    main()

