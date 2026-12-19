"""Independent checkpoint replay of the final V9 ranking layer.

Source parity: Untitled.ipynb cells 228, 230, 248.
Does not read saved V9 output batches as inputs. The existing 203-column
feature cache and E05 rankings are intermediate inputs; this is not raw-data
end-to-end retrieval or training reproduction. Reference arrays/CSV are read
only for comparisons. Original outputs are never overwritten.
"""
import argparse
import hashlib
import json
import os
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import lightgbm as lgb
from tqdm.auto import tqdm

N = 19858
K = 100
EXPECTED_CSV_SHA = "6b276c5e20563bd68a781cb719e83a64b4857d5738e5ce5558684ac7f0e2740f"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_records(root, name):
    with zipfile.ZipFile(root / "project_release.zip") as z:
        paths = [p for p in z.namelist() if Path(p).name == name]
        assert len(paths) == 1, (name, paths)
        return json.loads(z.read(paths[0]))


def zscore(scores):
    scores = np.asarray(scores, dtype=np.float64)
    return (scores - scores.mean(axis=1, keepdims=True)) / (
        scores.std(axis=1, keepdims=True) + 1e-8)


def v9_predict(models, X, n):
    return np.mean([zscore(model.predict(X, num_threads=4).reshape(n, K))
                    for model in models], axis=0)


def rrf(base, new, c, w):
    output = []
    for a, b in zip(base, new):
        union = np.union1d(a, b)
        score = np.zeros(len(union), dtype=np.float64)
        score[np.searchsorted(union, a)] += (1-w)/(c+np.arange(1, len(a)+1))
        score[np.searchsorted(union, b)] += w/(c+np.arange(1, len(b)+1))
        order = np.argsort(-score, kind="stable")
        output.append(union[order][:200])
    return np.stack(output).astype(np.int32)


def matching_rows(a, b):
    return int(np.sum(np.all(a == b, axis=1)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("/home/ec2-user/SageMaker"))
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    root = args.root
    v9 = root/"DATA304_LTR_V9_private"
    previous = root/"DATA304_V9_submission"
    rob = root/"DATA304_RoBERTa_submission"
    e05 = root/"DATA304_E05_submission"
    v7 = root/"DATA304_LTR_V7_private"
    out = args.out or root/"DATA304_repro_verification"
    out = out.resolve()
    if out == previous.resolve() or previous.resolve() in out.parents:
        raise ValueError("Do not write into the original submission directory")
    out.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    cfg = json.loads((v9/"best_config.json").read_text())
    sub_cfg = json.loads((previous/"submission_summary.json").read_text())
    assert cfg["best_model"] == "V9_02"
    assert sub_cfg["rrf_c"] == 30 and sub_cfg["v9_weight"] == .30
    assert sub_cfg["fold_normalization"] == "zscore" and sub_cfg["fold_aggregation"] == "mean"
    models = [lgb.Booster(model_file=str(v9/"models"/f"V9_02_fold{i}.txt")) for i in range(3)]
    assert all(m.num_feature()==203 and m.num_trees()==300 for m in models)
    X_val = np.load(v7/"X_v7.npy", mmap_mode="r")
    val = v9_predict(models, X_val[-100000:], 1000)
    saved_val = np.load(v9/"V9_02_val_scores.npy")
    np.testing.assert_allclose(val, saved_val, rtol=1e-6, atol=1e-7)
    print("V9 validation checkpoint parity: PASS")
    # Recompute intermediate RoBERTa fusion from cached logits and E05 top200.
    ids = np.load(rob/"roberta_test_candidates.npy", mmap_mode="r")
    r = np.load(rob/"roberta_test_logits.npy", mmap_mode="r")
    base_e05 = np.load(e05/"e05_final_top200.npy", mmap_mode="r")
    assert ids.shape == r.shape == (N,K) and base_e05.shape == (N,200)
    assert np.isfinite(r).all()
    bert_parts = []
    for p in sorted((e05/"ce_batches").glob("ce_*.npz")):
        with np.load(p, allow_pickle=False) as d:
            bert_parts.append(d["ids"])
    assert np.array_equal(np.concatenate(bert_parts), ids)
    rob_rank = np.take_along_axis(ids, np.argsort(-r, axis=1, kind="stable"), axis=1)
    rob_base = rrf(base_e05, rob_rank, 60, .15)
    rob_ref = np.load(rob/"final_top200.npy", mmap_mode="r")
    assert np.array_equal(rob_base, rob_ref), "RoBERTa fusion mismatch"
    print("RoBERTa weighted RRF parity: PASS")
    # Recompute rather than read any saved V9 ranking or score batch.
    paths = sorted((previous/"feature_batches").glob("features_*.npz"))
    assert len(paths) == 621, f"Expected 621 V9 feature batches, found {len(paths)}"
    ranked = np.full((N,200), -1, np.int32)
    standalone = np.full((N,K), -1, np.int32)
    covered = np.zeros(N, bool)
    for p in tqdm(paths, desc="Independent V9 checkpoint replay"):
        with np.load(p, allow_pickle=False) as d:
            s = int(d["start"])
            c = d["candidate_ids"]
            X = d["X"]
        n = len(c); e = s+n
        assert 0<=s<e<=N and not covered[s:e].any()
        assert c.shape==(n,K) and np.array_equal(c, ids[s:e])
        assert X.shape==(n*K,203) and np.isfinite(X).all()
        scores = v9_predict(models,X,n)
        stand = np.take_along_axis(c,np.argsort(-scores,axis=1,kind="stable"),axis=1)
        standalone[s:e] = stand
        ranked[s:e] = rrf(rob_base[s:e],stand,30,.30)
        covered[s:e] = True
    assert covered.all()
    top10 = ranked[:,:10].copy()
    cat = load_records(root,"catalog.json")
    queries = load_records(root,"test_queries.json")
    assert len(cat)==50000 and len(queries)==N
    product_ids = np.asarray([row["item_id"] for row in cat])
    query_ids = [row["query_id"] for row in queries]
    assert len(set(query_ids))==N and len(set(product_ids))==len(cat)
    assert top10.min()>=0 and top10.max()<len(cat)
    assert np.all(np.diff(np.sort(top10,axis=1),axis=1)>0)
    frame = pd.DataFrame({"query_id":query_ids})
    for j in range(10):
        frame[f"item_id_{j+1}"] = product_ids[top10[:,j]]
    assert frame.shape == (N,11) and not frame.isna().any().any()
    csv = out/"2024320318_final.csv"
    frame.to_csv(csv,index=False)
    np.save(out/"reproduced_top10.npy",top10)
    ref_csv = previous/"2024320318_final.csv"
    ref = pd.read_csv(ref_csv,dtype=str,keep_default_na=False)
    cur = pd.read_csv(csv,dtype=str,keep_default_na=False)
    ref_top10 = np.load(previous/"final_top10.npy",mmap_mode="r")
    ref_top200 = np.load(previous/"final_top200.npy",mmap_mode="r")
    reference_sha = sha(ref_csv)
    reproduced_sha = sha(csv)
    summary = {
        "scope":"checkpoint replay from saved 203-feature cache and E05 rankings; not full upstream inference or training",
        "validation_checkpoint_parity":True,
        "roberta_fusion_exact":True,
        "queries":N,
        "top10_exact_rows":matching_rows(top10,ref_top10),
        "top200_exact_rows":matching_rows(ranked,ref_top200),
        "standalone_top100_exact_rows":matching_rows(standalone,np.load(previous/"standalone_top100.npy",mmap_mode="r")),
        "csv_semantically_equal":bool(cur.equals(ref)),
        "original_sha256":reference_sha,
        "original_matches_recorded_sha256":reference_sha==EXPECTED_CSV_SHA,
        "reproduced_sha256":reproduced_sha,
        "byte_for_byte_equal":reference_sha==reproduced_sha,
        "elapsed_minutes":(time.perf_counter()-start)/60,
        "output_csv":str(csv)
    }
    path = out/"verification_summary.json"
    path.write_text(json.dumps(summary,indent=2))
    print(json.dumps(summary,indent=2))
    if not (summary["top10_exact_rows"]==N and summary["csv_semantically_equal"]):
        raise RuntimeError("Replay differs from reference; inspect verification_summary.json")
    print("V9 CHECKPOINT REPLAY: PASS")

if __name__=="__main__":
    main()
