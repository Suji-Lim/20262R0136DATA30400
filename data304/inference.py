"""Replay the final V9 ranking from saved intermediate features, not saved predictions."""
import argparse
import json
import time
from pathlib import Path
import numpy as np
import pandas as pd
from tqdm.auto import tqdm
from .io import atomic_json, load_records, seed_everything, sha256, verify_manifest
from .ranking import rank_scores, rrf, v9_predict

N, K, P = 19858, 100, 50000
EXPECTED_SHA256 = "6b276c5e20563bd68a781cb719e83a64b4857d5738e5ce5558684ac7f0e2740f"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--assets", type=Path, default=Path("assets"))
    p.add_argument("--data", type=Path, default=Path("data/project_release.zip"))
    p.add_argument("--out", type=Path, default=Path("outputs"))
    p.add_argument("--e05-ranked", type=Path, default=None, help="Optional rebuilt E05 ranking")
    p.add_argument("--feature-dir", type=Path, default=None,
                   help="Optional rebuilt 203-feature directory")
    args = p.parse_args()
    root, out = args.assets.resolve(), args.out.resolve()
    # Never overwrite the original experiment output.
    if out == root or any(out == (root/name).resolve() or (root/name).resolve() in out.parents for name in ("DATA304_V9_submission", "DATA304_E05_submission", "DATA304_RoBERTa_submission", "DATA304_LTR_V9_private")):
        raise ValueError("Output directory must be outside the original asset tree")
    out.mkdir(parents=True, exist_ok=True)
    seed_everything()
    start = time.perf_counter()
    verify_manifest(root, args.data)
    import lightgbm as lgb
    v9 = root / "DATA304_LTR_V9_private"
    rob = root / "DATA304_RoBERTa_submission"
    e05 = root / "DATA304_E05_submission"
    cfg = json.loads((v9 / "best_config.json").read_text())
    assert cfg["best_model"] == "V9_02"
    models = [lgb.Booster(model_file=str(v9 / "models" / f"V9_02_fold{i}.txt"))
              for i in range(3)]
    assert all(m.num_feature() == 203 and m.num_trees() == 300 for m in models)
    ids = np.load(rob / "roberta_test_candidates.npy", mmap_mode="r")
    logits = np.load(rob / "roberta_test_logits.npy", mmap_mode="r")
    e05_ranked = np.load(args.e05_ranked or e05 / "e05_final_top200.npy", mmap_mode="r")
    assert ids.shape == logits.shape == (N, K) and e05_ranked.shape == (N, 200)
    assert np.isfinite(logits).all()
    assert ids.min() >= 0 and ids.max() < P and e05_ranked.min() >= 0 and e05_ranked.max() < P
    assert np.all(np.diff(np.sort(ids, axis=1), axis=1) != 0)
    assert np.all(np.diff(np.sort(e05_ranked, axis=1), axis=1) != 0)
    # Recompute RoBERTa fusion rather than reading its final ranking.
    rob_base = rrf(e05_ranked, rank_scores(ids, logits), 60, .15)
    folder = args.feature_dir or root / "DATA304_V9_submission" / "feature_batches"
    blocks = sorted(folder.glob("features_*.npz"))
    assert len(blocks) == 621, f"Expected 621 feature batches, found {len(blocks)}"
    ranked = np.full((N, 200), -1, np.int32)
    standalone = np.full((N, K), -1, np.int32)
    covered = np.zeros(N, bool)
    for path in tqdm(blocks, desc="V9 inference"):
        with np.load(path, allow_pickle=False) as d:
            s, c, X = int(d["start"]), d["candidate_ids"], d["X"]
        n = len(c)
        e = s+n
        assert 0 <= s < e <= N and not covered[s:e].any()
        assert c.shape == (n,K) and np.array_equal(c, ids[s:e])
        assert X.shape == (n*K,203) and np.isfinite(X).all()
        scores = v9_predict(models, X, n)
        assert np.isfinite(scores).all()
        stand = rank_scores(c, scores)
        standalone[s:e] = stand
        ranked[s:e] = rrf(rob_base[s:e], stand, 30, .30)
        covered[s:e] = True
    assert covered.all()
    first10 = ranked[:, :10]
    assert first10.min() >= 0 and first10.max() < P
    assert np.all(np.diff(np.sort(first10, axis=1), axis=1) > 0)
    cat = load_records(args.data, "catalog.json")
    queries = load_records(args.data, "test_queries.json")
    assert len(cat) == P and len(queries) == N
    product_ids = np.asarray([row["item_id"] for row in cat])
    query_ids = [row["query_id"] for row in queries]
    assert len(set(query_ids)) == N and len(set(product_ids)) == P
    frame = pd.DataFrame({"query_id": query_ids})
    for j in range(10):
        frame[f"item_id_{j+1}"] = product_ids[first10[:,j]]
    assert frame.shape == (N,11) and not frame.isna().any().any()
    output = out / "2024320318_final.csv"
    frame.to_csv(output, index=False, lineterminator="\n")
    digest = sha256(output)
    np.save(out / "top10.npy", first10)
    np.save(out / "top200.npy", ranked)
    np.save(out / "standalone_top100.npy", standalone)
    result = {"scope": "cached feature inference and checkpoint replay; not raw-data retrieval or retraining",
              "queries": N, "expected_sha256": EXPECTED_SHA256, "actual_sha256": digest,
              "exact_csv_match": digest == EXPECTED_SHA256,
              "elapsed_minutes": (time.perf_counter()-start)/60}
    atomic_json(out / "verification_summary.json", result)
    print(json.dumps(result, indent=2))
    if digest != EXPECTED_SHA256:
        raise RuntimeError("CSV differs from the independently verified V9 submission")
    print("FINAL V9 REPLAY: PASS", output)


if __name__ == "__main__":
    main()
