"""Recreate E05 intermediate rankings from original V4 batches and BERT logits.

Untitled notebook cells 221–222. Original E05 review representation is
intentionally distinct from the later V9 attribute reconstruction.
"""
import argparse
import numpy as np
from pathlib import Path
from .ranking import rank_scores, zscore, rrf
from .io import load_records, seed_everything
from .features import prepare_attributes, v5_pair_features, make_ce_features_v6


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--assets",type=Path,required=True)
    p.add_argument("--data",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--v4-dir",type=Path,default=None)
    a=p.parse_args()
    root,out=a.assets.resolve(),a.out.resolve()
    assert not out.exists() or not any(out.iterdir()), "Use a new empty output directory"
    out.mkdir(parents=True,exist_ok=True)
    seed_everything()
    import lightgbm as lgb
    from tqdm.auto import tqdm
    e05=root/"DATA304_E05_submission"
    v4dir=a.v4_dir or e05/"v4_batches"
    files=sorted(v4dir.glob("batch_*.npz"))
    assert len(files)==621
    ids=np.load(e05/"v4_hybrid_ids.npy")
    scores=np.load(e05/"v4_hybrid_scores.npy")
    b=np.load(e05/"test_ce_logits.npy")
    assert ids.shape==scores.shape==(19858,200) and b.shape==(19858,100)
    if a.v4_dir is not None:
        new_ids=np.load(v4dir/"v4_hybrid_ids.npy")
        assert np.array_equal(ids,new_ids), "Cached CE logits require identical candidate ordering"
        scores=np.load(v4dir/"v4_hybrid_scores.npy")
    # The original source verifies candidate alignment using BERT blocks.
    ce_ids=[]
    for path in sorted((e05/"ce_batches").glob("ce_*.npz")):
        with np.load(path,allow_pickle=False) as d:
            ce_ids.append(d["ids"])
    assert np.array_equal(np.concatenate(ce_ids),ids[:,:100])
    cols={"V6_02":list(range(106))+list(range(156,168)),
          "V6_03":list(range(168)),"V6_04":list(range(171))}
    md=root/"DATA304_LTR_V6_private/models"
    models={k:lgb.Booster(model_file=str(md/f"{k}.txt")) for k in cols}
    assert all(models[k].num_feature()==len(cols[k]) for k in cols)
    prepare_attributes(load_records(a.data,"catalog.json"),load_records(a.data,"test_queries.json"),"e05_raw_str")
    result=[]
    cursor=0
    for p4 in tqdm(files,desc="Rebuild E05"):
        with np.load(p4,allow_pickle=False) as d:
            offsets,candidates,features=d["offsets"],d["candidates"],d["features"]
        n=len(offsets)-1
        s,e=cursor,cursor+n
        X=np.empty((n,100,171),np.float32)
        for j in range(n):
            lo,hi=offsets[j:j+2]
            pool=candidates[lo:hi]
            lookup={int(k):i for i,k in enumerate(pool)}
            selected=np.asarray([lookup[int(pi)] for pi in ids[s+j,:100]])
            assert np.array_equal(pool[selected],ids[s+j,:100])
            X[j,:,:106]=features[lo:hi][selected]
            X[j,:,106:156]=np.stack([v5_pair_features(s+j,int(pi)) for pi in ids[s+j,:100]])
            X[j,:,156:]=make_ce_features_v6(b[s+j])
        flat=X.reshape(-1,171)
        pred=np.mean([zscore(models[k].predict(flat[:,cols[k]],num_threads=4).reshape(n,100)) for k in cols],axis=0)
        v6_rank=rank_scores(ids[s:e,:100],pred)
        def mm(x):
            x=np.asarray(x,dtype=np.float64)
            return (x-x.min())/(x.max()-x.min()+1e-8)
        prior=np.stack([np.r_[ids[i,:75][np.argsort(-(.75*mm(scores[i,:75])+.25*mm(b[i,:75])),kind="stable")],ids[i,75:]] for i in range(s,e)])
        result.append(rrf(prior,v6_rank,30,.5))
        cursor=e
    assert cursor==19858
    ranked=np.concatenate(result)
    np.save(out/"e05_final_top200.npy",ranked)
    original=np.load(e05/"e05_final_top200.npy")
    exact=int(np.all(ranked==original,axis=1).sum())
    print("Exact E05 top200 rows:",exact,"/",len(ranked))
    if exact!=len(ranked):
        raise RuntimeError("E05 intermediate ranking differs from the saved reference")
    print("E05 rebuild parity: PASS")

if __name__=="__main__":
    main()
