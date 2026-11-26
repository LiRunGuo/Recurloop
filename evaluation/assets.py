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
        if directory is None:
            raise ValueError("Provide --data-dir with the local frozen paper inputs.")
        self.directory = Path(directory)
        raw = self.locate("manifest.json").read_bytes()
        if hashlib.sha256(raw).hexdigest() != "0022be69bdb4bf464a4659e34a940c56a7ed56365a25fab70ba22ca69f9e121a":
            raise ValueError("Evaluation manifest differs from the pinned release")
        self.manifest = json.loads(raw)

    def locate(self, name):
        return self.directory / name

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


class Verdicts(Assets):
    """Resolve only release-owned verdict files and verify their pinned hashes."""

    def __init__(self, directory=None):
        self.directory = Path(directory) if directory else None
        self.manifest = json.loads(Path(__file__).with_name("verdicts.json").read_text())

    def locate(self, name):
        if self.directory:
            return self.directory / name
        return Path(hf_hub_download(REPO, name, repo_type="dataset", revision="450e11386d434c8c9a490e26c5307546c9d7edcc"))
