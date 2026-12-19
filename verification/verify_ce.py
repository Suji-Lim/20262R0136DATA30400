"""Checkpoint-level BERT and RoBERTa inference replay on fixed test candidates.
Original preparation and inference: Untitled.ipynb cells 219, 224–226, 228.
No training, model download, new candidate retrieval, or submission modification.
Intermediate cached results are in a NEW directory, with identity checks.
"""
import argparse
import ast
import gc
import hashlib
import json
import os
import time
import zipfile
from pathlib import Path

import numpy as np
import torch
from torch import nn
from transformers import AutoConfig, AutoModel, AutoTokenizer, AutoModelForSequenceClassification
from tqdm.auto import tqdm

N, K, BLOCK = 19858, 100, 50
Q_LEN, P_LEN, MAX_LEN = 240, 140, 384
DEVICE = "cuda"


def sha(path):
    with path.open("rb") as f:
        h = hashlib.sha256()
        for b in iter(lambda: f.read(8 * 1024**2), b""):
            h.update(b)
        return h.hexdigest()


def array_hash(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def text_hash(texts):
    h = hashlib.sha256()
    for t in texts:
        b = t.encode("utf-8")
        h.update(len(b).to_bytes(8, "little"))
        h.update(b)
    return h.hexdigest()


def atomic_json(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def load_records(root, name):
    with zipfile.ZipFile(root / "project_release.zip") as z:
        names = [p for p in z.namelist() if Path(p).name == name]
        assert len(names) == 1, (name, names)
        return json.loads(z.read(names[0]))


def original_review_function(root):
    # Same source lookup as the original CE submission. Do not execute notebook cells.
    notebook = json.loads((root / "첫번째 모델_e5없음.ipynb").read_text(encoding="utf-8"))
    for cell in notebook["cells"]:
        if cell.get("cell_type") != "code":
            continue
        try:
            tree = ast.parse("".join(cell["source"]))
        except SyntaxError:
            continue
        for node in tree.body:
            if isinstance(node, ast.FunctionDef) and node.name == "reviews_original":
                namespace = {}
                exec(compile(ast.Module(body=[node], type_ignores=[]), "original_review_function", "exec"), namespace)
                return namespace[node.name]
    raise RuntimeError("Original reviews_original function not found")


def ce_txt_original(x):
    if isinstance(x, str):
        return x
    if isinstance(x, list):
        return " ".join(map(ce_txt_original, x))
    if isinstance(x, dict):
        return " ".join(
            map(ce_txt_original, x.values())
        )
    return ""


class RestoredCrossEncoder(nn.Module):

    def __init__(self, config):
        super().__init__()
        self.enc = AutoModel.from_config(config)
        self.head = nn.Linear(config.hidden_size, 1)

    def forward(self, inputs):
        hidden = self.enc(**inputs).last_hidden_state
        return self.head(hidden[:, 0]).squeeze(-1)


def ce_pack_v4(query_texts, product_texts):

    a = ce_tokenizer(
        query_texts,
        add_special_tokens=False,
        truncation=True,
        max_length=320
    )["input_ids"]

    b = ce_tokenizer(
        product_texts,
        add_special_tokens=False,
        truncation=True,
        max_length=189
    )["input_ids"]

    items = []

    for x, y in zip(a, b):

        ids = (
            [ce_tokenizer.cls_token_id]
            + x
            + [ce_tokenizer.sep_token_id]
            + y
            + [ce_tokenizer.sep_token_id]
        )

        items.append({
            "input_ids": ids,
            "attention_mask": [1] * len(ids),
            "token_type_ids":
                [0] * (len(x) + 2)
                + [1] * (len(y) + 1)
        })

    return ce_tokenizer.pad(
        items,
        padding=True,
        pad_to_multiple_of=8,
        return_tensors="pt"
    ).to("cuda")


@torch.inference_mode()
def ce_inference_v4(
    query_texts,
    candidate_ids,
    batch_size=16
):

    assert len(query_texts) == len(candidate_ids)

    ce_model.eval()
    outputs = []

    for s in range(0, len(query_texts), batch_size):

        e = min(s + batch_size, len(query_texts))

        inputs = ce_pack_v4(
            query_texts[s:e],
            [
                ce_products_original[int(i)]
                for i in candidate_ids[s:e]
            ]
        )

        with torch.autocast(
            "cuda", dtype=torch.float16
        ):
            logits = ce_model(inputs)

        outputs.append(
            logits.float().cpu().numpy().reshape(-1)
        )

    result = np.concatenate(outputs)

    assert np.isfinite(result).all()

    return result


def rob_flatten(x):

    if x is None:
        return ""

    if isinstance(x, str):
        return x

    if isinstance(x, dict):
        return " ".join(
            rob_flatten(v) for v in x.values()
        )

    if isinstance(x, (list, tuple)):
        return " ".join(
            rob_flatten(v) for v in x
        )

    return str(x)


def rob_query(row):

    return " ".join([
        rob_flatten(
            r.get("text", "")
            if isinstance(r, dict)
            else r
        )
        for r in row["reviews"]
    ])


def rob_pack(queries, products):

    q_ids = rob_tokenizer(
        queries,
        add_special_tokens=False,
        truncation=True,
        max_length=Q_LEN,
        verbose=False
    )["input_ids"]

    p_ids = rob_tokenizer(
        products,
        add_special_tokens=False,
        truncation=True,
        max_length=P_LEN,
        verbose=False
    )["input_ids"]

    bos = rob_tokenizer.bos_token_id
    eos = rob_tokenizer.eos_token_id

    encoded = []

    for q, p in zip(q_ids, p_ids):

        # RoBERTa의 공식 pair 입력 구조
        ids = [bos] + q + [eos, eos] + p + [eos]

        assert len(ids) <= MAX_LEN

        encoded.append({
            "input_ids": ids,
            "attention_mask": [1] * len(ids)
        })

    batch = rob_tokenizer.pad(
        encoded,
        padding=True,
        pad_to_multiple_of=8,
        return_tensors="pt"
    )

    return {
        k: v.to(DEVICE)
        for k, v in batch.items()
    }


@torch.inference_mode()
def rob_inference(
    query_texts,
    candidate_ids,
    batch_size=32
):

    n, k = candidate_ids.shape

    flat_ids = candidate_ids.reshape(-1)

    result = np.empty(
        n * k,
        dtype=np.float32
    )

    for s in range(
        0, len(flat_ids), batch_size
    ):

        e = min(
            s + batch_size,
            len(flat_ids)
        )

        queries = [
            query_texts[i // k]
            for i in range(s, e)
        ]

        products = [
            rob_products[int(pi)]
            for pi in flat_ids[s:e]
        ]

        inputs = rob_pack(
            queries, products
        )

        with torch.autocast(
            "cuda",
            dtype=AMP_DTYPE
        ):

            logits = rob_model(
                **inputs
            ).logits

        result[s:e] = (
            logits.float()
            .cpu()
            .numpy()
            .reshape(-1)
        )

    assert np.isfinite(result).all()

    return result.reshape(n, k)

def compare(a, ref):
    delta = np.abs(a.astype(np.float64) - ref.astype(np.float64))
    ao = np.argsort(-a, axis=1, kind="stable")
    ro = np.argsort(-ref, axis=1, kind="stable")
    return {
        "queries": len(a),
        "pairs": int(a.size),
        "sum_abs_error": float(delta.sum()),
        "max_abs_error": float(delta.max()),
        "exact_logit_pairs": int((a == ref).sum()),
        "exact_top10_order_rows": int(np.all(ao[:, :10] == ro[:, :10], axis=1).sum()),
        "exact_top10_set_rows": int(np.all(np.sort(ao[:, :10], axis=1) == np.sort(ro[:, :10], axis=1), axis=1).sum()),
        "exact_top100_order_rows": int(np.all(ao == ro, axis=1).sum()),
    }


def aggregate(parts, target_rows, limit_mean, limit_max):
    counts = ("queries", "pairs", "exact_logit_pairs", "exact_top10_order_rows",
              "exact_top10_set_rows", "exact_top100_order_rows")
    result = {k: sum(p[k] for p in parts) for k in counts}
    result["mae"] = sum(p["sum_abs_error"] for p in parts) / max(1, result["pairs"])
    result["max_abs_error"] = max((p["max_abs_error"] for p in parts), default=0.0)
    result["complete"] = result["queries"] == target_rows
    result["full_test_complete"] = result["queries"] == N
    result["logit_tolerance_pass"] = bool(parts and result["mae"] < limit_mean and
                                          (limit_max is None or result["max_abs_error"] < limit_max))
    result["mae_threshold"] = limit_mean
    result["max_error_threshold"] = limit_max
    if result["queries"]:
        for name in ("top10_order", "top10_set", "top100_order"):
            result[name + "_match_rate"] = result["exact_" + name + "_rows"] / result["queries"]
    return result


def model_files(folder):
    names = ("config.json", "tokenizer.json", "tokenizer_config.json",
             "vocab.txt", "vocab.json", "merges.txt", "special_tokens_map.json",
             "added_tokens.json")
    return {n: sha(folder / n) for n in names if (folder / n).is_file()}


def main():
    global ce_model, ce_tokenizer, ce_products_original
    global rob_model, rob_tokenizer, rob_products, AMP_DTYPE

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("/home/ec2-user/SageMaker"))
    p.add_argument("--max-hours", type=float, default=6)
    p.add_argument("--queries", type=int, default=N, help="Prefix of test queries; same 50-query block boundaries")
    args = p.parse_args()
    assert 0 < args.queries <= N and args.max_hours > 0
    assert torch.cuda.is_available(), "CUDA required"
    started = time.monotonic()
    deadline = started + 3600 * args.max_hours
    root = args.root.resolve()
    out = root / "DATA304_repro_verification" / "ce_checkpoint_replay"
    out.mkdir(parents=True, exist_ok=True)
    e05 = root / "DATA304_E05_submission"
    robsub = root / "DATA304_RoBERTa_submission"
    ids = np.load(e05 / "v4_hybrid_ids.npy")[:, :K].astype(np.int32)
    assert ids.shape == (N, K)
    assert np.array_equal(ids, np.load(robsub / "roberta_test_candidates.npy"))
    assert ids.min() >= 0 and ids.max() < 50000
    refs = {"bert": np.load(e05 / "test_ce_logits.npy", mmap_mode="r"),
            "roberta": np.load(robsub / "roberta_test_logits.npy", mmap_mode="r")}
    assert all(a.shape == (N, K) and np.isfinite(a).all() for a in refs.values())

    cat = load_records(root, "catalog.json")
    test = load_records(root, "test_queries.json")
    assert len(cat) == 50000 and len(test) == N
    assert all(len(r["reviews"]) == 5 for r in test)
    review = original_review_function(root)
    fields = ("title", "store", "features", "description")
    ce_products_original = [" ".join(ce_txt_original(r.get(f)) for f in fields) for r in cat]
    bert_queries = [" ".join(review(r)) for r in test]
    rob_products = [" ".join(rob_flatten(r.get(f)) for f in fields) for r in cat]
    rob_queries = [rob_query(r) for r in test]

    bfolder = root / "DATA304_backup/bert_hard_negative_v1/BHN05_checkpoint"
    matches = [x for x in (root / "DATA304_CE_HN_v3_private").rglob("final_model.pt")
               if x.parent.name == "CE_V3_03"]
    assert len(matches) == 1, matches
    bcheckpoint = matches[0]
    rfolder = root / "DATA304_RoBERTa_CE_private/model"
    old = json.loads((robsub / "identity.json").read_text())
    precision = old["precision"]
    assert precision in ("torch.float16", "torch.bfloat16"), precision
    AMP_DTYPE = torch.bfloat16 if precision == "torch.bfloat16" else torch.float16
    rcheckpoint = rfolder / "model.safetensors"
    actual_rob = {
        "model_hash": sha(rcheckpoint), "candidate_hash": array_hash(ids),
        "query_hash": text_hash(rob_queries), "product_hash": text_hash(rob_products),
        "count": N, "top_k": K, "block_size": BLOCK, "batch_size": 32,
        "precision": precision, "query_length": Q_LEN, "product_length": P_LEN,
    }
    for key, value in actual_rob.items():
        assert old.get(key) == value, ("Original RoBERTa identity mismatch", key)
    # Verify the original BERT batch IDs+scores align with the assembled reference.
    for s in range(0, N, BLOCK):
        e = min(s + BLOCK, N)
        with np.load(e05 / "ce_batches" / f"ce_{s:05d}.npz", allow_pickle=False) as d:
            assert np.array_equal(d["ids"], ids[s:e]), ("BERT candidate alignment", s)
            assert np.array_equal(d["logits"], refs["bert"][s:e]), ("BERT logit alignment", s)
    print("Original test candidate and reference alignment: PASS", flush=True)
    identity = {
        "dataset_sha256": sha(root / "project_release.zip"),
        "candidate_sha256": array_hash(ids),
        "python": __import__("sys").version,
        "torch": torch.__version__,
        "transformers": __import__("transformers").__version__,
        "gpu": torch.cuda.get_device_name(0),
        "bert": {"checkpoint_sha256": sha(bcheckpoint), "tokenizer_config": model_files(bfolder),
                 "query_hash": text_hash(bert_queries), "product_hash": text_hash(ce_products_original),
                 "precision": "torch.float16", "batch_size": 16,
                 "query_length": 320, "product_length": 189},
        "roberta": {**actual_rob, "tokenizer_config": model_files(rfolder)},
        "reference_hashes": {k: array_hash(v) for k, v in refs.items()},
        "script_sha256": sha(Path(__file__).resolve()),
        "block_size": BLOCK,
    }
    ident_path = out / "identity.json"
    if ident_path.exists():
        assert json.loads(ident_path.read_text()) == identity, "Replay identity changed. Preserve old folder and choose a fresh directory."
    else:
        assert not list(out.glob("*/*.npz")), "Unidentified existing cache"
        atomic_json(ident_path, identity)

    summary = {"scope": "Raw query/product text and saved CE checkpoints, fixed saved 100 candidates; not full retrieval or training",
               "requested_queries_per_model": args.queries, "full_test_queries": N,
               "models": {}}
    summary_path = out / "verification_summary.json"

    def save_summary():
        summary["invocation_elapsed_minutes"] = (time.monotonic() - started) / 60
        atomic_json(summary_path, summary)

    for name in ("bert", "roberta"):
        limit_mean, limit_max = (0.005, 0.05) if name == "bert" else (0.01, None)
        folder = out / name
        folder.mkdir(exist_ok=True)
        parts = []
        loaded = False
        # Full blocks computed even for a prefix, to preserve original batch alignment.
        def load_model():
            global ce_model, ce_tokenizer, rob_model, rob_tokenizer
            if name == "bert":
                ce_tokenizer = AutoTokenizer.from_pretrained(bfolder, local_files_only=True, trust_remote_code=False)
                config = AutoConfig.from_pretrained(bfolder, local_files_only=True, trust_remote_code=False)
                state = torch.load(bcheckpoint, map_location="cpu", weights_only=True)
                for key in ("model_state_dict", "state_dict", "model"):
                    if key in state and isinstance(state[key], dict):
                        state = state[key]
                        break
                ce_model = RestoredCrossEncoder(config)
                ce_model.load_state_dict(state, strict=True)
                del state
                ce_model = ce_model.cuda().eval()
            else:
                rob_tokenizer = AutoTokenizer.from_pretrained(rfolder, local_files_only=True, trust_remote_code=False)
                rob_model = AutoModelForSequenceClassification.from_pretrained(
                    rfolder, local_files_only=True, trust_remote_code=False).cuda().eval()
            gc.collect()
            torch.cuda.empty_cache()

        for s in tqdm(range(0, args.queries, BLOCK), desc=f"{name} independent replay"):
            e = min(s + BLOCK, N)
            stop = min(e, args.queries)
            path = folder / f"block_{s:05d}.npz"
            if path.exists():
                with np.load(path, allow_pickle=False) as d:
                    assert np.array_equal(d["ids"], ids[s:e])
                    logits = d["logits"].copy()
            else:
                if time.monotonic() >= deadline:
                    break
                if not loaded:
                    load_model()
                    loaded = True
                if name == "bert":
                    q = [t for t in bert_queries[s:e] for _ in range(K)]
                    logits = ce_inference_v4(q, ids[s:e].reshape(-1), batch_size=16).reshape(e-s, K)
                else:
                    logits = rob_inference(rob_queries[s:e], ids[s:e], batch_size=32)
                assert logits.shape == (e-s, K) and np.isfinite(logits).all()
                if s == 0:
                    check = compare(logits, refs[name][s:e])
                    print(name, "first block MAE:", check["sum_abs_error"] / check["pairs"],
                          "max error:", check["max_abs_error"], flush=True)
                    assert check["sum_abs_error"] / check["pairs"] < limit_mean, "First-block MAE mismatch"
                    if limit_max is not None:
                        assert check["max_abs_error"] < limit_max, "First-block max error mismatch"
                tmp = path.with_suffix(".tmp.npz")
                np.savez(tmp, ids=ids[s:e], logits=logits)
                os.replace(tmp, path)
            assert logits.shape == (e-s, K) and np.isfinite(logits).all()
            parts.append(compare(logits[:stop-s], refs[name][s:stop]))
            summary["models"][name] = aggregate(parts, args.queries, limit_mean, limit_max)
            save_summary()
        summary["models"][name] = aggregate(parts, args.queries, limit_mean, limit_max)
        save_summary()
        if loaded:
            if name == "bert":
                del ce_model, ce_tokenizer
            else:
                del rob_model, rob_tokenizer
            gc.collect()
            torch.cuda.empty_cache()
        print(name, json.dumps(summary["models"][name], indent=2), flush=True)
    summary["requested_replay_complete"] = all(x["complete"] for x in summary["models"].values())
    summary["full_test_replay_complete"] = all(x["full_test_complete"] for x in summary["models"].values())
    summary["both_models_within_logit_tolerance"] = all(x["logit_tolerance_pass"] for x in summary["models"].values())
    save_summary()
    print(json.dumps(summary, indent=2), flush=True)
    print("Saved:", summary_path, flush=True)
    if not summary["requested_replay_complete"]:
        print("Paused by time budget. Rerun the same command to resume.", flush=True)


if __name__ == "__main__":
    main()
