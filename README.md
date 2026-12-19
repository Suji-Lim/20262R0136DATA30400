# DATA304 — Review-to-Product Retrieval

Final implementation: V9_02 (three grouped LightGBM LambdaRank fold models), fused with the E05 + RoBERTa ranking.

## Reproduce the final CSV

This release uses saved intermediate retrieval features/rankings and trained models. It **computes the final predictions**, rather than loading a saved V9 prediction file. This is checkpoint-level reproducibility; it does not retrain neural encoders or regenerate all upstream retrieval features from the raw dataset. The course instructions permit separately distributed intermediate files and trained models.

### 1. Environment

The original run used Python 3.10.20, NumPy 2.2.6, pandas 2.3.3, LightGBM 4.6.0 and four prediction threads. The cached prediction path runs on CPU. Use an existing Python 3.10 environment or create a virtual environment.

```bash
python -m pip install -r requirements.txt
```

### 2. Input data and intermediate assets

Obtain the provided `project_release.zip` from the course (not a third-party copy). Put it in `data/project_release.zip`. Do not upload the raw course data or review text to GitHub.

Download the external archive containing the intermediate feature caches and checkpoints:

**ASSET DOWNLOAD LINK: [Download DATA304_V9_replay_assets.zip](https://drive.google.com/drive/folders/1budEcv-LIpIeYUdJXSq4WQy6yJFC1eK7?usp=drive_link)**

Extract the archive into `assets/`, retaining the paths inside it:

```bash
mkdir -p assets data
unzip DATA304_V9_replay_assets.zip -d assets
```

The archive must contain:
- Three trained `V9_02_fold*.txt` LightGBM models and `best_config.json`.
- 621 batches of 203-column intermediate features, candidate row indices, and offsets identifying their query ranges.
- E05 intermediate top-200 rankings.
- RoBERTa top-100 candidate IDs and cached logits.
- A SHA-256 manifest for archive contents and the course data ZIP.

The original final CSV and final V9 ranked prediction arrays are deliberately **not** included or consumed by the inference runner.

### 3. Run

```bash
bash run.sh
```

The script creates `outputs/2024320318_final.csv`, top-10 and top-200 arrays, standalone top-100 rankings, and a reproducibility summary. It checks the final CSV SHA-256 against the value recorded during the original V9 independent replay. A different SHA-256 is reported as an error, not a successful reproduction.

To use existing SageMaker artifacts directly without creating or unpacking a second cache copy:

```bash
bash run.sh --assets /home/ec2-user/SageMaker \
  --data /home/ec2-user/SageMaker/project_release.zip \
  --out ./outputs
```

Expected CSV structure: 19,858 test rows, one query ID and ten distinct item IDs per row, original test query order.

Expected SHA-256:

```
6b276c5e20563bd68a781cb719e83a64b4857d5738e5ce5558684ac7f0e2740f
```

The previous independent V9 replay matched every query's top-10, top-200 and standalone top-100 order, and reproduced the original CSV byte for byte in 6.81 minutes. The refactored runner must also be tested on the original assets before submission.

## Method

1. Sparse and dense retrieval produce a candidate pool from the course catalog. Lexical, dense, category and agreement features are used in the V4 retrieval ranker (106 columns).
2. The V6/E05 reranker adds 50 review/product attribute features and 15 BERT cross-encoder features. Three V6 models are score-normalized and ensembled; the result is fused with the prior CE reranking.
3. RoBERTa scores the fixed top-100 candidates. Its ranking receives weight 0.15 in weighted RRF with the E05 ranking (constant 60).
4. V9 adds 32 RoBERTa/agreement features for 203 columns total. Three V9_02 fold models predict candidate scores. Their query-wise z-scores are averaged.
5. Weighted RRF combines the RoBERTa-augmented base ranking (0.70) and V9 ranking (0.30), constant 30. The ten highest ranked distinct products form the CSV.

Stable sorting and original catalog/query order are retained. Seed 42 is set for Python and NumPy and for PyTorch when available (the CPU ranker does not use PyTorch).

## Optional training and feature rebuilding

### V9 LambdaRank training

```bash
python -m pip install -r requirements-training.txt
PYTHONHASHSEED=42 python training/train_v9.py --assets assets --out training_outputs
```

Requires the original V7 203-feature training/validation array, candidate IDs, targets, and V6 labels; include these when exporting assets with `--include-training`. The script preserves the original cell 246 four-configuration OOF selection, product-grouped three-fold split, and holdout evaluation. It writes new models separately, leaving the submission checkpoints unchanged. Retraining is not needed for the default inference replay.

### Rebuild the 203 input feature columns

```bash
PYTHONHASHSEED=42 python -m data304.rebuild_features \
  --assets /home/ec2-user/SageMaker \
  --data /home/ec2-user/SageMaker/project_release.zip \
  --out ./rebuilt_features
bash run.sh --assets /home/ec2-user/SageMaker \
  --data /home/ec2-user/SageMaker/project_release.zip \
  --feature-dir ./rebuilt_features --out ./rebuilt_outputs
```

Requires the larger original V4 batches, V4 hybrid candidate-ID array and BERT logits in addition to the standard inference assets. This optional route is not included in the minimal archive and must be checked against the saved feature cache/output before claiming exact reproduction. The original E05 and V9 feature preparation differ in their handling of review dictionaries; the V9 route here preserves the original text-only variant.

### Optional earlier-stage replay (original AWS files)

The first-model notebook provides the sparse index, seven retrieval score channels, 73 retrieval features and eight category features. The later notebook adds 25 E5 retrieval features. The V4 model uses the first 96 of the 106 columns, and its hybrid ranking combines the ranker score and feature 105 with equal weights after normalization.

For a **32-query smoke test** from saved product/query embeddings and category probabilities, using the original CUDA environment:

```bash
python -m pip install -r requirements-upstream.txt
PYTHONHASHSEED=42 python -m data304.rebuild_v4 \
  --assets /home/ec2-user/SageMaker \
  --data /home/ec2-user/SageMaker/project_release.zip \
  --out ./v4_smoke --max-batches 1
```

The full optional V4 run needs `--max-batches 621` and several GB of extra disk; do not perform it unnecessarily on a near-full AWS volume. It is not needed for cached CSV reproduction. V4 requires the original B/D/BH/DH/L02 and E5 query/product embeddings, CAT01 classifier and CAT02/test category probability arrays, original training split, and V4_02 checkpoint. The script compares its candidate order with the original when available. It must not reuse cached CE logits if candidate order differs.

The original E05 rank can also be rebuilt from existing V4 feature batches and matching cached BERT logits:

```bash
PYTHONHASHSEED=42 python -m data304.rebuild_e05 \
  --assets /home/ec2-user/SageMaker \
  --data /home/ec2-user/SageMaker/project_release.zip \
  --out ./rebuilt_e05
```

After these optional paths achieve exact parity, `run.sh` accepts `--e05-ranked ./rebuilt_e05/e05_final_top200.npy` and/or `--feature-dir ./rebuilt_features`. The minimal downloadable archive does not include all early-stage artifacts; it is for the default checkpoint-level inference route. GPU CE verification remains optional, not part of the minimal run.

## Creating the external asset archive (author only)

On the original SageMaker instance, run:

```bash
python export_assets.py --root /home/ec2-user/SageMaker --include-training
```

This writes `/home/ec2-user/SageMaker/DATA304_V9_replay_assets.zip`. It does not copy the original dataset, report case studies, reference final CSV, final predictions, or credentials. Ensure enough free disk, download it, and provide an access link usable by the course graders. Keep course-derived files restricted to authorized course participants.

## Code organization and scope

| Path | Purpose |
|---|---|
| `run.sh` | Default reproducible cached inference entry point |
| `data304/inference.py` | Load intermediate features and models, generate and hash the final CSV |
| `data304/ranking.py` | Stable sorting, row z-score, weighted RRF and fold ensemble |
| `data304/io.py` | Data loading, artifact hashes and random seeds |
| `data304/features.py` | Original V5, V6 and V7 feature generation functions |
| `data304/retrieval.py` | Original sparse/dense/category and E5 retrieval functions |
| `data304/rebuild_v4.py` | Optional V4 feature and hybrid ranking replay from embedding caches |
| `data304/rebuild_e05.py` | Optional E05 ranking replay from V4 batches and BERT scores |
| `data304/rebuild_features.py` | Optional full 203-column recomputation from earlier cached features and logits |
| `training/train_v9.py` | Original V9 grouped OOF LambdaRank model training |
| `verification/verify_v9.py` | Original independent comparison against saved AWS references |
| `verification/verify_ce.py` | Optional raw-text BERT/RoBERTa checkpoint parity diagnostic (not yet executed against original AWS data) |
| `export_assets.py` | Author-side artifact packaging and integrity inventory |
| `source_reference/` | Selected source-only notebook cells for upstream provenance; not standalone scripts |
| `tests/` | Synthetic feature/ranking tests |

The original first-model notebook was recovered and is included with outputs removed (`source_reference/first_model_clean.ipynb`). The original upstream sparse/dense/category retrieval definitions are now also extracted into `data304/retrieval.py`. The optional V4 and E05 rebuild scripts can reuse earlier saved embeddings, category probabilities, candidate features, and CE scores. They have been syntax-checked but have not yet been executed against the original AWS caches. Neural encoder embedding regeneration and full neural training remain documented by historical source code rather than fully integrated into the default executable path. No claim of raw-data end-to-end exact reproduction is made. The default cached inference route does not depend on notebook execution.

Run local synthetic checks with:

```bash
python -m unittest discover -s tests -v
```
