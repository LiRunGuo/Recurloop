"""Immutable paper evaluation inputs with file-level integrity checks."""
import gzip
import hashlib
import json
from functools import lru_cache
from pathlib import Path
from huggingface_hub import hf_hub_download

REPO = "zgcagi/ULT-Evaluation"
REVISION = "f3ccaa05458ce95d2e543169122abd479afecf03"
SCALES = ("113M", "400M", "766M", "1.3B")


class Assets:
    def __init__(self, directory=None):
        self.directory = Path(directory) if directory else None
        self.manifest = json.loads(self.locate("manifest.json").read_text())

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

