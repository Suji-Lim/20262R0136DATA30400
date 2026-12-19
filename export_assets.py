"""Export only necessary input intermediates and fold checkpoints, never final predictions or raw data."""
import argparse
import hashlib
import json
import os
import shutil
import zipfile
from pathlib import Path
from tqdm.auto import tqdm

N_BATCHES = 621


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8*1024**2), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("/home/ec2-user/SageMaker"))
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--include-training", action="store_true", help="Also include original V9 training feature/label caches")
    args = p.parse_args()
    root = args.root.resolve()
    out = (args.out or root / "DATA304_V9_replay_assets.zip").resolve()
    assert not out.exists(), f"Output already exists: {out}"
    tmp = out.with_suffix(".partial.zip")
    assert not tmp.exists(), f"Partial output exists: {tmp}"
    names = [
        "DATA304_LTR_V9_private/best_config.json",
        *[f"DATA304_LTR_V9_private/models/V9_02_fold{i}.txt" for i in range(3)],
        "DATA304_E05_submission/e05_final_top200.npy",
        "DATA304_RoBERTa_submission/roberta_test_candidates.npy",
        "DATA304_RoBERTa_submission/roberta_test_logits.npy",
    ]
    features = sorted((root/"DATA304_V9_submission/feature_batches").glob("features_*.npz"))
    assert len(features) == N_BATCHES
    names.extend(str(x.relative_to(root)) for x in features)
    if args.include_training:
        names += ["DATA304_LTR_V7_private/X_v7.npy",
                  "DATA304_LTR_V7_private/candidate_ids.npy",
                  "DATA304_LTR_V7_private/targets.npy",
                  "DATA304_LTR_V6_private/features/Y_v6.npy"]
    files = [root / n for n in names]
    assert all(x.is_file() for x in files)
    size = sum(x.stat().st_size for x in files)
    assert shutil.disk_usage(out.parent).free > size + 100*1024**2, "Not enough free disk"
    print("Input assets GiB:", round(size/2**30, 3), flush=True)
    print("No raw dataset or final prediction CSV will be included.", flush=True)
    manifest = {"scope": "saved intermediate features and trained ranking models",
                "dataset_sha256": sha(root/"project_release.zip"),
                "includes_training_cache": args.include_training, "files": {}}
    with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1, allowZip64=True) as z:
        for name, f in tqdm(zip(names, files), total=len(files), desc="Packaging reproducibility assets"):
            manifest["files"][name] = {"bytes": f.stat().st_size, "sha256": sha(f)}
            z.write(f, name)
        z.writestr("artifact_manifest.json", json.dumps(manifest, indent=2))
    os.replace(tmp, out)
    print("Saved:", out, "\nSize GiB:", round(out.stat().st_size/2**30, 3), "\nSHA256:", sha(out))


if __name__ == "__main__":
    main()
