import argparse
import hashlib
import json
import numpy as np

from pathlib import Path


def sha256(path):

    h = hashlib.sha256()

    with open(path, "rb") as f:

        for block in iter(
            lambda: f.read(1024 * 1024), b""
        ):
            h.update(block)

    return h.hexdigest()


def minmax(x):

    x = np.asarray(x, dtype=np.float64)

    return (
        (x - x.min())
        / (x.max() - x.min() + 1e-8)
    )


def build_prior(ids, hybrid, ce):

    fused = (
        0.75 * minmax(hybrid[:75])
        + 0.25 * minmax(ce[:75])
    )

    order = np.argsort(
        -fused, kind="stable"
    )

    return np.concatenate([
        ids[:75][order],
        ids[75:]
    ])


def rrf_e05(base, v6):

    union = np.union1d(base, v6)

    scores = np.zeros(
        len(union), dtype=np.float64
    )

    scores[np.searchsorted(union, base)] += (
        0.5 / (30 + np.arange(1, len(base)+1))
    )

    scores[np.searchsorted(union, v6)] += (
        0.5 / (30 + np.arange(1, len(v6)+1))
    )

    order = np.argsort(
        -scores, kind="stable"
    )

    return union[order][:200]


def replay_e05(input_dir):

    input_dir = Path(input_dir)

    manifest = json.loads(
        (input_dir / "manifest.json").read_text()
    )

    required = {
        "v4_hybrid_ids.npy",
        "v4_hybrid_scores.npy",
        "test_ce_logits.npy",
        "v6_ensemble_scores.npy"
    }

    assert {
        x["file"] for x in manifest
    } == required

    arrays = {}

    for item in manifest:

        p = input_dir / item["file"]

        assert sha256(p) == item["sha256"]

        arr = np.load(
            p, mmap_mode="r",
            allow_pickle=False
        )

        assert list(arr.shape) == item["shape"]
        assert str(arr.dtype) == item["dtype"]
        assert np.isfinite(arr).all()

        arrays[p.name] = arr

    ids = arrays["v4_hybrid_ids.npy"]
    hybrid = arrays["v4_hybrid_scores.npy"]
    ce = arrays["test_ce_logits.npy"]
    v6 = arrays["v6_ensemble_scores.npy"]

    n = len(ids)

    assert ids.shape == hybrid.shape == (n, 200)
    assert ce.shape == v6.shape == (n, 100)
    assert np.issubdtype(ids.dtype, np.integer)
    assert ids.min() >= 0
    assert ids.max() < 50000

    assert np.all(
        np.diff(np.sort(ids, axis=1), axis=1) > 0
    )

    result = np.empty(
        (n, 200), dtype=np.int32
    )

    for i in range(n):

        prior = build_prior(
            ids[i], hybrid[i], ce[i]
        )

        order = np.argsort(
            -v6[i], kind="stable"
        )

        v6_ranked = ids[i, :100][order]

        result[i] = rrf_e05(
            prior, v6_ranked
        )

    return result


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--input-dir", required=True
    )

    parser.add_argument(
        "--output", required=True
    )

    args = parser.parse_args()

    output = Path(args.output)

    if output.exists():
        raise FileExistsError(output)

    output.parent.mkdir(
        parents=True, exist_ok=True
    )

    result = replay_e05(args.input_dir)

    np.save(output, result)

    print("E05 replay queries:", len(result))
    print("E05 replay shape:", result.shape)
    print("E05 replay completed")


if __name__ == "__main__":
    main()
