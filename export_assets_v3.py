"""Package and verify DATA304 V3 replay assets."""

import argparse
import hashlib
import json
import zipfile
from pathlib import Path, PurePosixPath


E05_RANK = "DATA304_E05_submission/e05_final_top200.npy"

E05_INPUTS = {
    "e05_inputs/manifest.json",
    "e05_inputs/test_ce_logits.npy",
    "e05_inputs/v4_hybrid_ids.npy",
    "e05_inputs/v4_hybrid_scores.npy",
    "e05_inputs/v6_ensemble_scores.npy",
}

MANIFEST = "artifact_manifest.json"

FORBIDDEN = {
    "project_release.zip",
    "catalog.json",
    "train_gold.json",
    "test_queries.json",
    "2024320318_final.csv",
    "e05_final_top200.npy",
    "e05_final_top10.npy",
    "final_top10.npy",
    "final_top200.npy",
    "standalone_top100.npy",
}


def sha256_file(path):

    h = hashlib.sha256()

    with open(path, "rb") as f:

        for block in iter(
            lambda: f.read(1024 * 1024), b""
        ):
            h.update(block)

    return h.hexdigest()


def sha256_member(z, name):

    h = hashlib.sha256()

    with z.open(name) as f:

        for block in iter(
            lambda: f.read(1024 * 1024), b""
        ):
            h.update(block)

    return h.hexdigest()


def validate_name(name):

    p = PurePosixPath(name)

    if p.is_absolute() or ".." in p.parts:
        raise ValueError("Unsafe path: " + name)

    if p.name in FORBIDDEN:
        raise ValueError("Forbidden file: " + name)


def verify_archive(archive, data=None):

    with zipfile.ZipFile(archive) as z:

        assert z.testzip() is None

        names = [
            x.filename
            for x in z.infolist()
            if not x.is_dir()
        ]

        assert len(names) == len(set(names))

        names = set(names)

        assert MANIFEST in names
        assert E05_INPUTS.issubset(names)
        assert E05_RANK not in names

        for name in names:
            validate_name(name)

        meta = json.loads(z.read(MANIFEST))

        registered = set(meta["files"])

        assert registered == names - {MANIFEST}

        if data is not None:

            assert (
                sha256_file(data)
                == meta["dataset_sha256"]
            ), "Dataset hash mismatch"

        for name, spec in meta["files"].items():

            assert (
                z.getinfo(name).file_size
                == spec["bytes"]
            ), name

            assert (
                sha256_member(z, name)
                == spec["sha256"]
            ), name

    result = {
        "archive": str(archive),
        "archive_sha256": sha256_file(archive),
        "archive_files": len(names),
        "manifest_entries": len(registered),
        "manifest_full_coverage": True,
        "all_artifact_hashes_verified": True,
        "dataset_hash_verified": data is not None,
        "E05_rank_cache_in_inputs": False,
        "forbidden_inputs_found": [],
    }

    print(json.dumps(result, indent=2))

    return result


def package_assets(root, output, data):

    root = root.resolve()
    output = output.resolve()

    if output.exists():
        raise FileExistsError(output)

    if root == output or root in output.parents:
        raise ValueError(
            "Output must be outside asset directory"
        )

    meta = json.loads(
        (root / MANIFEST).read_text()
    )

    assert (
        sha256_file(data)
        == meta["dataset_sha256"]
    )

    files = set(meta["files"])

    assert E05_INPUTS.issubset(files)
    assert E05_RANK not in files

    actual = {
        p.relative_to(root).as_posix()
        for p in root.rglob("*")
        if p.is_file()
    }

    assert actual == files | {MANIFEST}

    for name in files:

        validate_name(name)

        p = root / name
        spec = meta["files"][name]

        assert p.is_file()
        assert p.stat().st_size == spec["bytes"]
        assert sha256_file(p) == spec["sha256"]

    output.parent.mkdir(
        parents=True, exist_ok=True
    )

    with zipfile.ZipFile(
        output,
        mode="x",
        compression=zipfile.ZIP_DEFLATED,
        compresslevel=6,
        allowZip64=True,
    ) as z:

        for name in sorted(files | {MANIFEST}):

            z.write(root / name, arcname=name)

    return verify_archive(output, data)


def main():

    parser = argparse.ArgumentParser(
        description=__doc__
    )

    parser.add_argument(
        "--verify",
        type=Path
    )

    parser.add_argument(
        "--assets",
        type=Path
    )

    parser.add_argument(
        "--out",
        type=Path
    )

    parser.add_argument(
        "--data",
        type=Path,
        required=True
    )

    args = parser.parse_args()

    if args.verify is not None:

        if args.assets or args.out:
            parser.error(
                "Use --verify separately"
            )

        verify_archive(
            args.verify, args.data
        )

    else:

        if args.assets is None or args.out is None:
            parser.error(
                "--assets and --out are required"
            )

        package_assets(
            args.assets,
            args.out,
            args.data
        )

    print("[PASS] V3 ASSET VERIFICATION")


if __name__ == "__main__":
    main()
