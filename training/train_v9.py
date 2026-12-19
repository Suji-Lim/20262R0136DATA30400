"""Adapted from original Untitled.ipynb cell 246; training data remain local."""
import argparse
import json
import random
import time
import numpy as np
import pandas as pd
import lightgbm as lgb

from pathlib import Path
from sklearn.model_selection import GroupKFold
from tqdm.auto import tqdm

start = time.perf_counter()

parser = argparse.ArgumentParser(description="Original V9 grouped OOF training from saved feature caches")
parser.add_argument("--assets", type=Path, default=Path("assets"))
parser.add_argument("--out", type=Path, default=Path("training_outputs"))
args = parser.parse_args()
ROOT = args.assets.resolve()
random.seed(42)
np.random.seed(42)
try:
    import torch
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
except ImportError:
    pass
V6 = ROOT / "DATA304_LTR_V6_private"
V7 = ROOT / "DATA304_LTR_V7_private"
OUT = args.out.resolve()
if OUT == ROOT or OUT == (ROOT / "DATA304_LTR_V9_private").resolve():
    raise ValueError("Do not overwrite original checkpoints")
MODELS = OUT / "models"

OUT.mkdir(parents=True, exist_ok=True)
MODELS.mkdir(exist_ok=True)

SEED = 42
N_TRAIN = 3000
N_VAL = 1000
K = 100

# ==========================================
# 1. 기존 특징 및 정답 복원
# ==========================================

X = np.load(
    V7 / "X_v7.npy",
    mmap_mode="r"
)

Y = np.load(
    V6 / "features" / "Y_v6.npy"
).reshape(4000, K)

candidate_ids = np.load(
    V7 / "candidate_ids.npy"
)

targets = np.load(
    V7 / "targets.npy"
).reshape(-1)

assert X.shape == (400000, 203)
assert Y.shape == (4000, 100)
assert candidate_ids.shape == (4000, 100)
assert targets.shape == (4000,)

assert np.array_equal(
    Y.astype(bool),
    candidate_ids == targets[:, None]
)

assert np.all(Y.sum(axis=1) <= 1)

assert not np.intersect1d(
    targets[:N_TRAIN],
    targets[N_TRAIN:]
).size

print("Data integrity: PASS")
print("Features:", X.shape)
print("Training queries:", N_TRAIN)
print("Validation queries:", N_VAL)

# ==========================================
# 2. 평가 함수
# ==========================================

def v9_zscore(a):

    a = np.asarray(a, dtype=np.float64)

    return (
        (a - a.mean(axis=1, keepdims=True))
        / (a.std(axis=1, keepdims=True) + 1e-8)
    )


def v9_metrics(scores, labels):

    order = np.argsort(
        -scores,
        axis=1,
        kind="stable"
    )

    ranked_labels = np.take_along_axis(
        labels,
        order,
        axis=1
    )

    return {
        f"R@{k}": float(
            (ranked_labels[:, :k].sum(axis=1) > 0).mean()
        )
        for k in [1, 5, 10, 15, 20, 50, 100]
    }


def row_indices(query_indices):

    return (
        query_indices[:, None] * K
        + np.arange(K)[None, :]
    ).reshape(-1)


# ==========================================
# 3. 사전 정의된 모델 설정
# ==========================================

COMMON = {
    "objective": "lambdarank",
    "metric": "ndcg",
    "label_gain": [0, 1],
    "n_estimators": 300,
    "learning_rate": 0.05,
    "lambdarank_truncation_level": 13,
    "random_state": SEED,
    "n_jobs": 4,
    "deterministic": True,
    "force_col_wise": True,
    "verbosity": -1
}

CONFIGS = {

    "V9_00": {
        "num_leaves": 31,
        "max_depth": -1,
        "min_child_samples": 40,
        "reg_alpha": 0.0,
        "reg_lambda": 0.0,
        "feature_fraction": 1.0,
        "bagging_fraction": 1.0,
        "bagging_freq": 0
    },

    "V9_01": {
        "num_leaves": 15,
        "max_depth": 5,
        "min_child_samples": 80,
        "reg_alpha": 0.1,
        "reg_lambda": 1.0,
        "feature_fraction": 0.9,
        "bagging_fraction": 0.9,
        "bagging_freq": 1
    },

    "V9_02": {
        "num_leaves": 15,
        "max_depth": 4,
        "min_child_samples": 120,
        "reg_alpha": 0.5,
        "reg_lambda": 3.0,
        "feature_fraction": 0.8,
        "bagging_fraction": 0.8,
        "bagging_freq": 1
    },

    "V9_03": {
        "num_leaves": 7,
        "max_depth": 3,
        "min_child_samples": 200,
        "reg_alpha": 1.0,
        "reg_lambda": 5.0,
        "feature_fraction": 0.7,
        "bagging_fraction": 0.8,
        "bagging_freq": 1
    }
}

# 재현성을 위한 설정 저장
(OUT / "training_config.json").write_text(
    json.dumps({
        "common": COMMON,
        "configs": CONFIGS,
        "folds": 3,
        "seed": SEED,
        "selection_metric": "OOF_R@10"
    }, indent=2)
)

# ==========================================
# 4. 상품 단위 3-Fold 분할
# ==========================================

splitter = GroupKFold(n_splits=3)

splits = list(
    splitter.split(
        np.arange(N_TRAIN),
        groups=targets[:N_TRAIN]
    )
)

fold_assignment = np.full(
    N_TRAIN, -1, dtype=np.int32
)

for fold, (tr, va) in enumerate(splits):

    assert not np.intersect1d(
        targets[tr],
        targets[va]
    ).size

    fold_assignment[va] = fold

    print(
        f"Fold {fold}:",
        "Train =", len(tr),
        "Validation =", len(va)
    )

assert (fold_assignment >= 0).all()

np.save(
    OUT / "fold_assignment.npy",
    fold_assignment
)

print("Group split: PASS")

# ==========================================
# 5. OOF 학습
# ==========================================

results = []
fold_results = []

all_oof_scores = {}
all_val_scores = {}

X_val = X[N_TRAIN*K:]
Y_val = Y[N_TRAIN:]

for name, config in CONFIGS.items():

    model_start = time.perf_counter()

    oof = np.full(
        (N_TRAIN, K),
        np.nan,
        dtype=np.float64
    )

    val_predictions = []
    fold_r10 = []
    fold_train_r10 = []

    for fold, (tr, va) in enumerate(splits):

        tr_rows = row_indices(tr)
        va_rows = row_indices(va)

        X_tr = X[tr_rows]
        X_va = X[va_rows]

        y_tr = Y[tr].reshape(-1)

        params = {
            **COMMON,
            **config
        }

        model = lgb.LGBMRanker(**params)

        model.fit(
            X_tr,
            y_tr,
            group=np.full(
                len(tr), K, dtype=np.int32
            )
        )

        train_pred = model.predict(
            X_tr
        ).reshape(len(tr), K)

        oof_pred = model.predict(
            X_va
        ).reshape(len(va), K)

        val_pred = model.predict(
            X_val
        ).reshape(N_VAL, K)

        assert np.isfinite(oof_pred).all()
        assert np.isfinite(val_pred).all()

        oof[va] = oof_pred

        # Fold별 점수 스케일 차이 보정
        val_predictions.append(
            v9_zscore(val_pred)
        )

        train_metrics = v9_metrics(
            train_pred, Y[tr]
        )

        oof_metrics = v9_metrics(
            oof_pred, Y[va]
        )

        fold_r10.append(
            oof_metrics["R@10"]
        )

        fold_train_r10.append(
            train_metrics["R@10"]
        )

        fold_results.append({
            "model": name,
            "fold": fold,
            "train_R10": train_metrics["R@10"],
            "oof_R10": oof_metrics["R@10"],
            "gap": (
                train_metrics["R@10"]
                - oof_metrics["R@10"]
            )
        })

        model.booster_.save_model(
            str(
                MODELS / f"{name}_fold{fold}.txt"
            )
        )

        print(
            name,
            f"Fold {fold}",
            "Train R10:",
            round(train_metrics["R@10"], 4),
            "OOF R10:",
            round(oof_metrics["R@10"], 4)
        )

        del X_tr, X_va, model

    assert np.isfinite(oof).all()

    # 3개 Fold 모델 평균
    val_scores = np.mean(
        val_predictions,
        axis=0
    )

    oof_metrics = v9_metrics(
        oof,
        Y[:N_TRAIN]
    )

    val_metrics = v9_metrics(
        val_scores,
        Y_val
    )

    all_oof_scores[name] = oof
    all_val_scores[name] = val_scores

    np.save(
        OUT / f"{name}_oof_scores.npy",
        oof
    )

    np.save(
        OUT / f"{name}_val_scores.npy",
        val_scores
    )

    results.append({
        "model": name,
        "train_R10": np.mean(fold_train_r10),
        "OOF_R10": oof_metrics["R@10"],
        "OOF_R5": oof_metrics["R@5"],
        "OOF_R20": oof_metrics["R@20"],
        "fold_std": np.std(fold_r10),
        "train_oof_gap": (
            np.mean(fold_train_r10)
            - oof_metrics["R@10"]
        ),
        "old_val_R10": val_metrics["R@10"],
        "old_val_R5": val_metrics["R@5"],
        "seconds": (
            time.perf_counter()-model_start
        )
    })

    pd.DataFrame(results).to_csv(
        OUT / "model_metrics.csv",
        index=False
    )

    pd.DataFrame(fold_results).to_csv(
        OUT / "fold_metrics.csv",
        index=False
    )

# ==========================================
# 6. OOF 기준 모델 선택
# ==========================================

result_df = pd.DataFrame(results)

result_df = result_df.sort_values(
    ["OOF_R10", "fold_std"],
    ascending=[False, True]
).reset_index(drop=True)

best_name = str(
    result_df.iloc[0]["model"]
)

print("\n=== V9 MODEL COMPARISON ===")
print(result_df.to_string(index=False))

print("\n=== FOLD DETAILS ===")
print(pd.DataFrame(fold_results).to_string(index=False))

# ==========================================
# 7. 정규화 효과 비교
# ==========================================

control = result_df[
    result_df["model"] == "V9_00"
].iloc[0]

best = result_df.iloc[0]

summary = {
    "best_model": best_name,
    "control_OOF_R10": float(control["OOF_R10"]),
    "best_OOF_R10": float(best["OOF_R10"]),
    "OOF_improvement": float(
        best["OOF_R10"] - control["OOF_R10"]
    ),
    "control_train_oof_gap": float(
        control["train_oof_gap"]
    ),
    "best_train_oof_gap": float(
        best["train_oof_gap"]
    ),
    "control_fold_std": float(
        control["fold_std"]
    ),
    "best_fold_std": float(
        best["fold_std"]
    ),
    "old_validation_R10": float(
        best["old_val_R10"]
    ),
    "selection": "OOF only",
    "elapsed_minutes": (
        time.perf_counter()-start
    ) / 60
}

(OUT / "best_config.json").write_text(
    json.dumps({
        **summary,
        "params": CONFIGS[best_name],
        "members": [
            f"{best_name}_fold{i}.txt"
            for i in range(3)
        ],
        "normalization": "zscore",
        "aggregation": "mean"
    }, indent=2)
)

# ==========================================
# 8. 선택된 모델 순위 저장
# ==========================================

best_scores = all_val_scores[best_name]

order = np.argsort(
    -best_scores,
    axis=1,
    kind="stable"
)

best_ranked = np.take_along_axis(
    candidate_ids[N_TRAIN:],
    order,
    axis=1
).astype(np.int32)

np.save(
    OUT / "best_ranked.npy",
    best_ranked
)

np.save(
    OUT / "best_scores.npy",
    best_scores
)

result_df.to_csv(
    OUT / "model_metrics.csv",
    index=False
)

(OUT / "summary.json").write_text(
    json.dumps(summary, indent=2)
)

print("\n=== V9 FINAL SUMMARY ===")

for k, v in summary.items():
    print(k, ":", v)

print("Saved directory:", OUT)
print("V9 training: DONE")


