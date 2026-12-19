"""Read course-provided data, validate artifact identity, and write outputs."""
import hashlib
import json
import os
import random
import zipfile
from pathlib import Path

import numpy as np


def seed_everything(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    # PyTorch is optional for the CPU-only ranker; seeded when installed.
    try:
        import torch
    except ImportError:
        return
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def sha256(path):
    with Path(path).open("rb") as f:
        h = hashlib.sha256()
        for block in iter(lambda: f.read(8 * 1024**2), b""):
            h.update(block)
        return h.hexdigest()


def load_records(data_zip, name):
    with zipfile.ZipFile(data_zip) as z:
        paths = [p for p in z.namelist() if Path(p).name == name]
        assert len(paths) == 1, (name, paths)
        return json.loads(z.read(paths[0]))


def verify_manifest(root, data_zip):
    manifest = root / "artifact_manifest.json"
    if not manifest.exists():
        print("No exported manifest: using local experiment cache; final CSV hash will still be checked.")
        return
    meta = json.loads(manifest.read_text())
    assert sha256(data_zip) == meta["dataset_sha256"], "Course dataset ZIP hash mismatch"
    for name, spec in meta["files"].items():
        p = root / name
        assert p.is_file() and p.stat().st_size == spec["bytes"], name
        assert sha256(p) == spec["sha256"], f"Artifact hash mismatch: {name}"
    print("Artifact manifest: PASS")


def atomic_json(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)
