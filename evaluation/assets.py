"""Immutable paper evaluation inputs with file-level integrity checks."""
import gzip
import hashlib
import json
from functools import lru_cache
from pathlib import Path
from huggingface_hub import hf_hub_download

REPO = "zgcagi/ULT-Evaluation"
REVISION = "a24438bcaa40c994ef7a09f0acf65aa8e9d0baad"
SCALES = ("113M", "400M", "766M", "1.3B")


class Assets:
    def __init__(self, directory=None):
        self.directory = Path(directory) if directory else None
        raw = self.locate("manifest.json").read_bytes()
        if hashlib.sha256(raw).hexdigest() != "0022be69bdb4bf464a4659e34a940c56a7ed56365a25fab70ba22ca69f9e121a":
            raise ValueError("Evaluation manifest differs from the pinned release")
        self.manifest = json.loads(raw)

    def locate(self, name):
        if self.directory:
            return self.directory / name
        return Path(hf_hub_download(REPO, name, repo_type="dataset", revision=REVISION))

    @lru_cache(maxsize=None)
    def file(self, name):
        expected = self.manifest[name]
        path = self.locate(name)
        if path.stat().st_size != expected["bytes"]:
            raise ValueError(f"Unexpected size for {name}")
        digest = hashlib.sha256()
        with path.open("rb") as raw:
            for chunk in iter(lambda: raw.read(1 << 20), b""):
                digest.update(chunk)
        if digest.hexdigest() != expected["sha256"]:
            raise ValueError(f"Checksum mismatch for {name}")
        return path

    def rows(self, name):
        with gzip.open(self.file(name), "rt", encoding="utf-8") as stream:
            for line in stream:
                yield json.loads(line)

