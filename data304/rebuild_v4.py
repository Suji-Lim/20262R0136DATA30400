"""Optional V4 retrieval from saved dense embeddings and category probabilities.

Rebuilds sparse index from course data, then the original 106 features,
96-feature LambdaRank score and hybrid candidate ranking. Requires original
AWS early-stage artifacts and CUDA for the E5 similarity path.
"""
import argparse
import json
from pathlib import Path
import numpy as np
from .io import load_records, seed_everything
from . import retrieval as R
from .ranking import rank_scores


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--assets", type=Path, required=True)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--max-batches", type=int, default=1, help="1 = 32-query smoke test; 621 = all queries")
    args = p.parse_args()
    assert 1 <= args.max_batches <= 621
    root, out = args.assets.resolve(), args.out.resolve()
    assert not out.exists() or not any(out.iterdir()), "Use a new empty output directory"
    out.mkdir(parents=True, exist_ok=True)
    seed_everything()
    import lightgbm as lgb
    import joblib
    from scipy.special import softmax
    from tqdm.auto import tqdm
    cat = load_records(args.data,"catalog.json")
    train = load_records(args.data,"train_gold.json")
    test = load_records(args.data,"test_queries.json")
    assert len(cat)==50000 and len(test)==19858

    rec = root/"DATA304_category_recovery_private"
    prod = np.load(rec/"CAT02.npy",mmap_mode="r")
    cat_test = np.load(root/"DATA304_final_pipeline_private/category/test_probabilities.npy",mmap_mode="r")
    assert prod.shape==(50000,500) and cat_test.shape==(19858,500)
    # The notebook recovered different review text variants at different times.
    # Match the original saved category checkpoint predictions before choosing.
    bundle = joblib.load(rec/"CAT01.joblib")
    values = list(bundle.values()) if isinstance(bundle,dict) else list(bundle)
    vec = next(v for v in values if hasattr(v,"vocabulary_") and hasattr(v,"transform"))
    clf = next(v for v in values if hasattr(v,"decision_function"))
    modes = {"all_fields":R.pipeline_reviews,"text_only":R.reviews_original}
    errors = {}
    for name, fn in modes.items():
        texts = [" ".join(fn(r)) for r in test[:32]]
        predicted = softmax(clf.decision_function(vec.transform(texts)),axis=1)
        errors[name] = float(np.abs(predicted-cat_test[:32]).mean())
    best = min(errors,key=errors.get)
    print("Category preprocessing parity:", errors, "selected:", best)
    assert errors[best] < 1e-5, "Neither original preprocessing candidate matches stored category probabilities"
    groups = [modes[best](r) for r in test]
    assert all(len(g)==5 for g in groups)
    del bundle,vec,clf
    R.initialize_sparse(cat,groups)
    tr = np.load(root/"DATA304_backup/before_ltr_20261213_071935_426540/tr.npy")
    R.initialize_category(train,tr,prod,cat_test)
    R.initialize_embeddings(root)
    model = lgb.Booster(model_file=str(root/"DATA304_E5_v1_private/ltr_v2/models_v4/V4_02.txt"))
    assert model.num_feature()==96
    original = root/"DATA304_E05_submission"
    expected = np.load(original/"v4_hybrid_ids.npy",mmap_mode="r") if (original/"v4_hybrid_ids.npy").exists() else None
    saved_paths = sorted((original/"v4_batches").glob("batch_*.npz"))
    top_ids,top_scores,maes,exact = [],[],[],0
    for bi,s in enumerate(tqdm(range(0, min(19858,args.max_batches*32),32),desc="Rebuild V4")):
        e=min(s+32,19858)
        a=R.retrieve_batch(s,e,"test")
        dense=R.e05_retrieve_batch(s,e,"test")
        ids, ltr, hy, feats = [],[],[],[]
        for j, i in enumerate(range(s,e)):
            c,x=R.build_v4_test_features(a[j],{k:v[j] for k,v in dense.items()},i,"test")
            pred=model.predict(x[:,:96])
            hybrid=x[:,105]
            def z1(v):
                v=np.asarray(v,dtype=np.float64)
                return (v-v.mean())/(v.std()+1e-8)
            score=.5*z1(pred)+.5*z1(hybrid)
            order=np.argsort(-score,kind="stable")[:200]
            top_ids.append(c[order])
            top_scores.append(score[order])
            ids.append(c);ltr.append(pred);hy.append(hybrid);feats.append(x)
        offsets=np.r_[0,np.cumsum([len(c) for c in ids])]
        ids_flat=np.concatenate(ids);features=np.concatenate(feats)
        if bi<len(saved_paths):
            with np.load(saved_paths[bi],allow_pickle=False) as ref:
                assert np.array_equal(ids_flat,ref["candidates"]), "V4 candidate pool mismatch"
                assert np.array_equal(offsets,ref["offsets"])
                maes.append(float(np.abs(features-ref["features"]).mean()))
        if expected is not None:
            exact += int(np.all(np.asarray(top_ids[-(e-s):])==expected[s:e],axis=1).sum())
        np.savez(out/f"batch_{bi:05d}.npz",top_ids=np.stack([c[np.argsort(-p,kind="stable")[:200]] for c,p in zip(ids,ltr)]),
                 candidates=ids_flat,ltr=np.concatenate(ltr),hybrid=np.concatenate(hy),features=features,offsets=offsets)
    q=len(top_ids)
    np.save(out/"v4_hybrid_ids.npy",np.asarray(top_ids,dtype=np.int32))
    np.save(out/"v4_hybrid_scores.npy",np.asarray(top_scores,dtype=np.float64))
    summary={"scope":"from saved embeddings and category probabilities", "queries":q,
             "review_mode":best,"category_maes":errors,"mean_batch_feature_mae":float(np.mean(maes)) if maes else None,
             "exact_hybrid_top200_rows":exact if expected is not None else None}
    (out/"summary.json").write_text(json.dumps(summary,indent=2))
    print(json.dumps(summary,indent=2))
    if expected is not None and exact!=q:
        raise RuntimeError("Hybrid candidate parity not exact; do not reuse cached CE logits on changed candidates.")
    print("V4 rebuild finished; only claims the measured candidate parity.")


if __name__=="__main__":
    main()
