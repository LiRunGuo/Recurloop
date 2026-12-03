from recurloop.runtime import CHECKPOINTS


def verify_model(scale, provenance):
    if provenance["model_sha256"] != CHECKPOINTS[scale]["model_sha256"]:
        raise ValueError("Checkpoint does not match the selected paper scale")
