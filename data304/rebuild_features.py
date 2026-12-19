"""Optional rebuild of 203 features from V4 retrieval features and cached CE logits.

Source: original notebook cells 245 and 248. Does not rerun retrieval or CE models.
"""
import argparse
import os
from pathlib import Path
import numpy as np
from tqdm.auto import tqdm
from .io import load_records, seed_everything
from .features import prepare_attributes, v5_pair_features, make_ce_features_v6, make_v7_features


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--v4-dir", type=Path, default=None)
    a = parser.parse_args()
    seed_everything()
    root, out = a.assets.resolve(), a.out.resolve()
    assert not out.exists() or not any(out.iterdir()), "Use an empty new output directory"
    out.mkdir(parents=True, exist_ok=True)
    e05 = root/"DATA304_E05_submission"
    rob = root/"DATA304_RoBERTa_submission"
    ids = np.load(rob/"roberta_test_candidates.npy")
    b_logits = np.load(e05/"test_ce_logits.npy")
    r_logits = np.load(rob/"roberta_test_logits.npy")
    assert ids.shape == b_logits.shape == r_logits.shape == (19858,100)
    assert np.array_equal(ids, np.load(e05/"v4_hybrid_ids.npy")[:,:100])
    paths = sorted((a.v4_dir or e05/"v4_batches").glob("batch_*.npz"))
    assert len(paths) == 621
    cat = load_records(a.data, "catalog.json")
    queries = load_records(a.data, "test_queries.json")
    prepare_attributes(cat, queries)
    cursor = 0
    for bi, p in enumerate(tqdm(paths, desc="Rebuilding 203 features")):
        with np.load(p, allow_pickle=False) as d:
            candidates, offsets, features = d["candidates"], d["offsets"], d["features"]
        n = len(offsets)-1
        s, e = cursor, cursor+n
        c = ids[s:e]
        assert features.shape[1] == 106 and c.shape == (n,100)
        X106 = []
        for j in range(n):
            lo, hi = int(offsets[j]), int(offsets[j+1])
            pool = candidates[lo:hi]
            order = np.argsort(pool)
            pos = np.searchsorted(pool[order], c[j])
            assert np.all(pos < len(pool))
            assert np.array_equal(pool[order[pos]], c[j])
            X106.append(features[lo+order[pos]])
        X106 = np.concatenate(X106).astype(np.float32)
        X50 = np.stack([v5_pair_features(s+j,int(pi)) for j in range(n) for pi in c[j]]).astype(np.float32)
        b, r = b_logits[s:e], r_logits[s:e]
        X15 = np.concatenate([make_ce_features_v6(row) for row in b], axis=0)
        X171 = np.concatenate([X106,X50,X15],axis=1).astype(np.float32)
        X, _ = make_v7_features(X171,b,r)
        assert X.shape == (n*100,203) and np.isfinite(X).all()
        path = out/f"features_{bi:05d}.npz"
        tmp = path.with_suffix(".tmp.npz")
        np.savez(tmp,start=np.int64(s),candidate_ids=c,X=X)
        os.replace(tmp,path)
        cursor=e
    assert cursor == 19858
    print("Rebuilt 203 features:", out)


if __name__ == "__main__":
    main()
