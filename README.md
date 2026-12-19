# DATA304 — Review-to-Product Retrieval

## 1. Project Overview

This project addresses review-to-product retrieval, where a group of five customer reviews is used to identify the corresponding product from a catalog of 50,000 products.

The final system combines sparse retrieval, dense retrieval, category prediction, cross-encoder reranking, learning-to-rank, and weighted reciprocal rank fusion (RRF).

| Item | Description |
|---|---|
| Final model | V9_02 + E05 + RoBERTa |
| Evaluation metric | Recall@10 |
| Kaggle public Recall@10 | 0.72474 |
| Product catalog | 50,000 products |
| Labeled training queries | 20,000 |
| Test queries | 19,858 |
| Final feature dimension | 203 |
| Random seed | 42 |
| Reproduction release | V3 |

## 2. Reproduce the Final Submission

The default V3 replay pipeline reconstructs the E05 ranking from saved intermediate scores, recomputes RoBERTa rank fusion, performs inference using three trained V9 LightGBM models, and generates the final submission CSV.

The original final submission CSV, final V9 prediction arrays, and precomputed E05 final ranking are not required as inference inputs.

This is intermediate-artifact and checkpoint-level reproducibility, rather than complete end-to-end retraining from raw data.

### 2.1. Environment

The original experimental environment used:

- Python 3.10.20
- NumPy 2.2.6
- pandas 2.3.3
- LightGBM 4.6.0
- Four LightGBM prediction threads
- Random seed 42

Install the inference dependencies:

```bash
python -m pip install -r requirements.txt
```

The default V3 replay runs on CPU and does not require a GPU.

### 2.2. Dataset Preparation

Obtain `project_release.zip` from the original course distribution.

Create the following directories:

```bash
mkdir -p data assets
```

Place the course dataset at:

```text
data/project_release.zip
```

The original course dataset and raw review text are not distributed through this repository.

### 2.3. Download Intermediate Assets

**Asset download: [DATA304_V3_replay_assets.zip](https://drive.google.com/file/d/1vvf2-TuF1EAevMRyu2o5g9H0hwQlA-pc/view?usp=drive_link)**

Archive information:

| Property | Value |
|---|---|
| Filename | DATA304_V3_replay_assets.zip |
| Compressed size | 947.52 MiB |
| Archive files | 637 |
| Manifest entries | 636 |

Expected archive SHA-256:

```text
38a1cd8377291e4f896b8c683f3d1c9c5ec1c27b1cd57d28136998fcba615eef
```

Extract the archive:

```bash
unzip DATA304_V3_replay_assets.zip -d assets
```

The archive contains:

- Three trained V9_02 LightGBM fold models.
- The selected V9 model configuration.
- 621 batches of cached 203-dimensional candidate features.
- RoBERTa candidate IDs and intermediate logits.
- Intermediate E05 candidate IDs, hybrid scores, BERT cross-encoder logits, and V6 ensemble scores.
- Saved training features and related artifacts for optional V9 training.
- SHA-256 manifests for integrity verification.

The archive excludes the original course dataset files, original final submission CSV, final V9 ranking arrays, and E05 final top-200 ranking.

Course-derived intermediate artifacts should only be accessed by authorized course participants.

### 2.4. Run the V3 Replay Pipeline

From the repository root, execute:

```bash
python replay_v3.py \
  --input-dir assets/e05_inputs \
  --work-dir replay_work \
  --verify-csv outputs/2024320318_final.csv \
  -- \
  --assets assets \
  --data data/project_release.zip \
  --out outputs
```

Use new output paths when repeating the experiment. The replay wrapper intentionally prevents overwriting an existing reconstructed E05 ranking or reference output CSV.

The pipeline performs the following operations:

1. Reconstruct the E05 top-200 ranking from saved intermediate scores.
2. Verify the course dataset and distributed intermediate artifacts.
3. Recompute weighted RRF with RoBERTa candidate rankings.
4. Perform prediction using the three trained V9_02 LightGBM fold models.
5. Normalize and aggregate fold predictions.
6. Fuse the V9 ranking with the RoBERTa-augmented E05 ranking.
7. Generate the final submission CSV.
8. Verify the final CSV against the expected SHA-256 hash.

### 2.5. Expected Outputs

```text
replay_work/
    e05_rebuilt_top200.npy

outputs/
    2024320318_final.csv
    top10.npy
    top200.npy
    standalone_top100.npy
    verification_summary.json
```

The final CSV contains 19,858 rows and 11 columns: one query ID followed by ten distinct product IDs.

Expected final CSV SHA-256:

```text
6b276c5e20563bd68a781cb719e83a64b4857d5738e5ce5558684ac7f0e2740f
```

Expected reconstructed E05 ranking SHA-256:

```text
3c378587e50298acb6a3e477544636dec8fbf25b9deeab95a43117dee915b9cf
```

A hash mismatch is treated as a verification failure.

## 3. Reproducibility Verification

The final V3 release was tested in a newly created temporary working environment using a freshly extracted asset archive.

The replay was executed without GPU inference or model retraining.

| Verification item | Result |
|---|---|
| Archive SHA-256 verification | PASS |
| Original dataset SHA-256 verification | PASS |
| Artifact manifest coverage | 636/636 |
| Artifact integrity verification | PASS |
| E05 ranking reconstruction | Byte-exact |
| Test query coverage | 19,858/19,858 |
| Unique query IDs | PASS |
| Ten distinct products per query | PASS |
| Final CSV SHA-256 verification | PASS |
| Final CSV reproduction | Byte-exact |
| GPU requirement | None |
| Random seed | 42 |

The fresh-archive V3 wrapper completed in approximately 26.56 seconds in the original AWS environment. Total verification time, including preparation and integrity checks, was approximately 39.50 seconds.

A subsequent replay of the downloaded repository and asset package also reproduced the final submission CSV exactly.

Execution time may vary depending on the hardware and storage environment.

## 4. Retrieval and Ranking Method

### 4.1. Sparse Retrieval

Sparse retrieval provides lexical matching between customer reviews and product metadata.

The experiments include BM25 and TF-IDF variants, with field weighting and term-frequency transformations.

Product metadata fields include:

- Product title
- Store
- Product features
- Product description

### 4.2. Dense Retrieval

Dense retrieval uses pretrained language encoders and task-specific fine-tuning on the provided training data.

The experiments include BERT, DistilBERT, and E5-based retrieval, contrastive learning, hard-negative training, and extended query token budgets.

Sparse and dense retrieval channels are combined to improve candidate coverage.

### 4.3. Category Prediction and V4 Learning-to-Rank

Category prediction provides additional information about the compatibility between reviews and candidate products.

The V4 retrieval stage combines lexical, dense, category, and retrieval-agreement features.

A total of 106 candidate features are constructed, with the selected V4 ranker using the first 96 columns.

### 4.4. V6 and E05 Reranking

The V6 stage extends the 106 retrieval features with:

- 50 review/product attribute matching features.
- 15 BERT cross-encoder features.

The resulting feature representation contains 171 columns.

Three trained V6 models are combined through query-wise score normalization and ensemble averaging.

The prior reranking stage combines hybrid retrieval scores and BERT cross-encoder scores using weights of 0.75 and 0.25, respectively, with min-max normalization over the selected top-75 candidates.

The prior ranking and V6 ensemble ranking are combined using weighted RRF with equal weights and a constant of 30.

The default V3 replay reconstructs this E05 ranking from saved intermediate scores.

### 4.5. RoBERTa Cross-Encoder

A RoBERTa cross-encoder provides complementary relevance scores for the fixed top-100 candidate products.

Its ranking is combined with E05 using weighted RRF:

- E05 weight: 0.85
- RoBERTa weight: 0.15
- RRF constant: 60

### 4.6. Final V9 Learning-to-Rank

The V9 stage extends the 171-dimensional representation with 32 RoBERTa and cross-encoder agreement features, producing 203 features.

The selected V9_02 configuration uses three grouped LightGBM LambdaRank fold models.

| Hyperparameter | Value |
|---|---|
| Objective | LambdaRank |
| Number of trees | 300 |
| Learning rate | 0.05 |
| Number of leaves | 15 |
| Maximum depth | 4 |
| Minimum child samples | 120 |
| L1 regularization | 0.5 |
| L2 regularization | 3.0 |
| Feature fraction | 0.8 |
| Bagging fraction | 0.8 |
| Bagging frequency | 1 |
| LambdaRank truncation level | 13 |
| Random seed | 42 |

The predictions from the three fold models are normalized independently for each query and averaged.

The final ranking combines the RoBERTa-augmented E05 ranking and V9 ranking using weighted RRF:

- Base ranking weight: 0.70
- V9 ranking weight: 0.30
- RRF constant: 30

The ten highest-ranked distinct products are selected for each test query.

## 5. Experimental Results

Selected Kaggle public leaderboard results:

| Experiment | Recall@10 |
|---|---:|
| BM25 baseline | 0.46016 |
| Contrastively fine-tuned BERT | 0.43811 |
| Hard-negative BERT | 0.41665 |
| Earlier hybrid retrieval and reranking system | 0.68335 |
| E05 ensemble | 0.71799 |
| E05 + RoBERTa | 0.72424 |
| V7 ensemble | 0.72263 |
| V8 ensemble | 0.72303 |
| Final V9 ensemble | **0.72474** |

The reported scores are public leaderboard results, not private leaderboard results.

The final model was selected using development experiments and grouped out-of-fold evaluation. Repeated use of the development split should be considered when interpreting validation performance.

## 6. Optional Training and Feature Reconstruction

### 6.1. V9 LambdaRank Training

Install the additional training dependencies:

```bash
python -m pip install -r requirements-training.txt
```

Run:

```bash
PYTHONHASHSEED=42 python training/train_v9.py \
  --assets assets \
  --out training_outputs
```

This script uses saved training and validation features, candidate IDs, targets, and labels.

It implements the original four-configuration V9 grouped three-fold OOF training and model selection procedure.

New models are written separately without overwriting the original submission checkpoints.

Retraining is not required for the default V3 inference replay.

### 6.2. Reconstruct the 203 Input Features

The feature reconstruction module is available for experiments using the larger original upstream artifact collection.

```bash
PYTHONHASHSEED=42 python -m data304.rebuild_features \
  --assets /home/ec2-user/SageMaker \
  --data /home/ec2-user/SageMaker/project_release.zip \
  --out ./rebuilt_features
```

This route requires the original V4 feature batches, candidate arrays, and BERT and RoBERTa logits.

A sample reconstruction covering 82 queries and 8,200 candidate pairs reproduced the saved 171-dimensional and 203-dimensional features exactly.

This sample-level result does not establish full-test feature reconstruction parity.

### 6.3. Optional V4 Reconstruction

The original retrieval functions and selected notebook source are included for upstream provenance.

Install additional dependencies:

```bash
python -m pip install -r requirements-upstream.txt
```

A 32-query V4 reconstruction can be attempted using the original embedding caches and category probabilities:

```bash
PYTHONHASHSEED=42 python -m data304.rebuild_v4 \
  --assets /home/ec2-user/SageMaker \
  --data /home/ec2-user/SageMaker/project_release.zip \
  --out ./v4_smoke \
  --max-batches 1
```

This optional route requires additional upstream artifacts that are not included in the default V3 archive.

Candidate alignment must be verified before reusing cached cross-encoder logits.

### 6.4. Optional V6/E05 Checkpoint Reconstruction

The upstream E05 reconstruction module is retained:

```bash
PYTHONHASHSEED=42 python -m data304.rebuild_e05 \
  --assets /home/ec2-user/SageMaker \
  --data /home/ec2-user/SageMaker/project_release.zip \
  --out ./rebuilt_e05
```

During diagnostic testing, the reconstructed feature inputs matched the available reference features, but the historical V6 ensemble scores were not reproduced exactly from the available checkpoints.

Therefore, this optional checkpoint reconstruction is not claimed to be byte-exact.

The default V3 replay instead uses the saved V6 intermediate ensemble scores and independently reconstructs the E05 final ranking.

## 7. Repository Structure

| Path | Purpose |
|---|---|
| `replay_v3.py` | Default V3 reproduction wrapper |
| `data304/replay_e05.py` | Reconstruct E05 ranking from intermediate scores |
| `data304/inference.py` | Final V9 checkpoint inference and CSV generation |
| `data304/ranking.py` | Stable ranking, normalization, fold ensemble, and RRF |
| `data304/io.py` | Dataset loading, random seeds, and artifact integrity verification |
| `data304/features.py` | V5, V6, and V7 feature generation |
| `data304/retrieval.py` | Sparse, dense, category, and E5 retrieval functions |
| `data304/rebuild_v4.py` | Optional upstream V4 reconstruction |
| `data304/rebuild_e05.py` | Optional upstream E05 checkpoint reconstruction |
| `data304/rebuild_features.py` | Optional 203-dimensional feature reconstruction |
| `training/train_v9.py` | V9 grouped OOF LambdaRank training |
| `verification/` | Reproducibility and checkpoint verification utilities |
| `DATA304_verify_v9.py` | Original independent V9 verification |
| `export_assets_v3.py` | V3 artifact packaging and integrity verification |
| `export_assets.py` | Earlier artifact packaging utility |
| `run.sh` | Lower-level cached inference entry point |
| `source_reference/` | Selected original notebook source for provenance |
| `tests/` | Synthetic feature and ranking tests |
| `docs/` | Additional documentation |

Run synthetic tests with:

```bash
python -m unittest discover -s tests -v
```

## 8. Reproducibility Scope and Limitations

The verified V3 reproduction path starts from saved intermediate retrieval scores, cached candidate features, and trained model checkpoints.

The following operations have been verified:

- Integrity of the distributed intermediate artifacts.
- Reconstruction of the E05 final ranking without consuming its saved final ranking.
- RoBERTa rank fusion.
- V9 checkpoint prediction.
- Final ranking fusion.
- Byte-for-byte reproduction of the original final submission CSV.

The following operations are not claimed to have been fully reproduced:

- Complete neural encoder training from raw data.
- Full regeneration of all product and query embeddings.
- Full-test upstream retrieval feature reconstruction.
- Exact historical V6 ensemble prediction from the currently available upstream checkpoints.
- Complete end-to-end reproduction from raw reviews and product metadata alone.

The original source code and optional reconstruction modules are retained to document the upstream methodology and support further verification.

The default replay does not require access to test relevance labels, external inference APIs, or the original final prediction file.

The reported reproducibility result is therefore specifically a verified intermediate-artifact and checkpoint-level reproduction of the final submission.
