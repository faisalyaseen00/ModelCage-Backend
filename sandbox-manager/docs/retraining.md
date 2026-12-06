# Retraining a classifier for ModelCage

Plan and guide for training ModelCage's own One-Class SVM, starting with the
**feature-extraction** category. Status: **built** (`app/classifier.py`, tests in
`tests/test_classifier.py`). A first quick-grid run on 2026-12-03 (1 local trace)
passed every check except calibration on this host (−0.227), so it is not the
default. Next run: full grid with ~50 local feature-extraction traces.

---

## 1. Why retrain

ModelCage scores models with the classifiers published by the DynaHug authors
(`DynaHug-main/classifier/models`). On this machine (verified 2026-12-03):

| Category | Published model | Works here? |
|---|---|---|
| text-generation | `2000_benign_data_presence_frequency_new_logs_std_scaler_nomean_best` | Yes, a known-safe model scores +0.12 to +0.21 |
| text-classification | `2000_benign_data_presence_frequency_new_logs_std_scaler_nomean_best` | Yes, +0.09 to +0.15 |
| feature-extraction | `2000_benign_data_presence_frequency_best` | **No**, every model scores −1.016, so verdicts are `inconclusive` |

The feature-extraction model is an older variant. Its scaler leaves
syscall counts almost raw, and it uses an RBF kernel with γ = 0.1. Our trace of
a safe model is within about 8 `newfstatat` calls (out of about 22,000) of
the nearest training example, and that alone pushes the kernel value to 0.
ModelCage's capture is not the problem:
- Our counts match the pretrained feature-extraction training data, with no missing or extra syscalls and nothing off by more than 2×.
- The two newer models, which use `StandardScaler(with_mean=False)`, accept our traces.

**Fix:** train a new feature-extraction classifier the same way the newer pretrained
models were trained, on the release's benign data plus traces captured on this machine.

---

## 2. Data

All pretrained-release tables live in `DynaHug-main/classifier/data/` (read with pandas/pyarrow
on the host; they are plain tables, not pickles).

| Role | File | Rows |
|---|---|---|
| Benign training | `2000_training_benign_syscall_counts_feature-extraction.parquet` | 2,022 |
| Benign from this machine | `<workspace>/data/training/modelcage_benign_syscall_counts_feature-extraction.csv` | 1 today, aim for 50+ |
| Malicious (real) | `17_MALHUG_malicious_syscall_counts_feature-extraction.parquet` | 17 |
| Malicious (injected) | `1000_MALHUG_injected_malicious_syscall_counts_feature-extraction.parquet` | 1,008 (the paper evaluates the first 1,000) |
| Malicious (injected) | `1000_PyPI_injected_malicious_syscall_counts_feature-extraction.parquet` | 1,008 (the paper evaluates the first 1,000) |
| Benign test (unseen) | `2025_Benign_test_set_benign_syscall_counts_feature-extraction.parquet` | 2,025 (the paper evaluates the first 2,001) |
| Benign test (unseen) | `16_Pickleball_ben_benign_syscall_counts_feature-extraction.parquet` | 16 |
| Internal test set | `DynaHug_internal_test_set_feature-extraction.csv` | 400 (200 benign + 200 malicious) |

ModelCage's own table has the same columns as the release's (`name`, `filename`,
every syscall, `seq_*`, `proc_seq_*`), so the tables can be concatenated directly.

**Collect more traces from this machine first** (benign, real Hugging Face models):

```bash
cd sandbox-manager
.venv/bin/python -m modelcage.hub --workspace hf-strace --category feature_extraction --per-category 50
```

This matters: the local rows teach the model what "normal" looks like on this host.

---

## 3. Method (same as the reference `classifier/svm.py`)

1. **Benign set:** Pretrained-release benign training rows plus ModelCage rows, shuffled with seed 42.
2. **Malicious set:** the 17 real MALHUG rows, plus injected rows sampled with seed 42 so
   that malicious ≈ 20 % of the benign count (`get_mal_data_dist`: `N × 0.2 − real`).
3. **Features** (`extract_features`): for each of the 360 syscalls in
   `app/syscalls.txt`, `presence_<syscall>` (0/1) and `frequency_<syscall>` (count).
   Start with `presence frequency`, the paper default.
4. **Vectorise:** `DictVectorizer(sparse=False)`.
5. **Scale:** `StandardScaler(with_mean=False)` fitted on the training split, applied
   **only to `frequency_*` columns**. This is the step the old feature-extraction model lacks.
6. **Model:** `OneClassSVM`. Grid from `svm.py`:
   kernel ∈ {rbf, linear, sigmoid}, gamma ∈ {scale, auto, 0.01, 0.1, 1},
   nu ∈ 15 values in [0.01, 0.5].
7. **5-fold cross-validation** (`perform_k_fold`): train on benign only (one-class).
   Validate on half of each fold's held-out benign plus the first half of the malicious set.
   Keep the fold with the best F1.
8. **Pick the parameters** with the best mean F1 across folds.
9. **Test** the winner on the held-out benign slice plus the second half of the malicious set.
   Then run it on every evaluation table in section 2.

Library versions match the pinned `uv.lock`: scikit-learn 1.7.1, numpy 2.2.6,
joblib 1.5.2, pandas 2.3.3 (already in `requirements.txt`).

---

## 4. Where to run it (safety)

Training only reads tables, so it can run on the host. **Saving** produces joblib
pickles, and **loading** a pickle must never happen on the host (project rule).
So:

- Train on the host, then write the three files with `joblib.dump`. Writing a pickle is safe; reading one is not.
- Do every load of the result (evaluation, scanning) through the existing runsc
  classifier container (`DynamicAnalyzer.classify` / `evaluate`). These already mount
  `data/classifier/models/` read-only as `/opt/modelcage/models`.

Alternative with zero new training code: run the reference `svm.py --tune-hyperparam`
inside the runner image, with the ModelCage rows appended to the benign parquet.
It needs a writable work directory mounted into the container, and its grid search
also runs SHAP. Porting the core into `app/classifier.py` is cleaner and testable.

---

## 5. Planned command and output

```bash
.venv/bin/python -m modelcage.classifier train \
    --category feature_extraction \
    --feature-types presence frequency \
    --model-type ocsvm \
    --workspace hf-strace
```

Output uses the pretrained release's folder layout, so the existing catalogue picks it up as a
`modelcage:` classifier:

```text
sandbox-manager/data/classifier/models/feature-extraction/
├── current.json        {"id": "modelcage:feature-extraction/<N>_benign_data_presence_frequency_modelcage_best/OneClassSVM/params-…"}
└── <N>_benign_data_presence_frequency_modelcage_best/OneClassSVM/params-<k_v_…>/
    ├── oneclass_svm_model.pkl
    ├── vectorizer.pkl
    ├── scaler.pkl
    ├── k_fold_results_hyperparams.csv
    ├── best_hyperparams.txt
    ├── test_results.csv
    └── training.json   data files used, row counts, seeds, versions, date
```

`current.json` makes it the default for feature-extraction scans
(`DynamicAnalyzer.default_model`). Delete it to fall back to the pretrained paper model.

---

## 6. Acceptance criteria

Make the new classifier the default only if **all** of these hold:

| Check | Command | Pass if |
|---|---|---|
| Calibrates on this host | `python -m modelcage.analysis calibrate` | Known-safe checkpoint scores ≥ 0 in 3/3 runs |
| Internal test set | `python -m modelcage.analysis evaluate --classifier <id>` | Accuracy ≥ 0.95 (paper model: 0.983) |
| Unseen benign (2025 test, PickleBall) | same | False-positive rate ≤ 2 % |
| Malicious (MALHUG real, injected) | same | Recall ≥ 0.90 on each |
| Real scans | `python -m modelcage.analysis scan <file> --category feature_extraction` | Real Hugging Face encoders benign; injected copy malicious |

Record the numbers in `CLAUDE.md` section 6.

---

## 7. Work to build it

| Piece | Where | Size |
|---|---|---|
| `extract_features`, `perform_k_fold`, grid search, metrics (port of `svm.py`) | new `app/classifier.py` | ~200 lines |
| CLI `train` (and optionally `list-data`) | `app/classifier.py` `main()` | small |
| Write `current.json` and `training.json` | `app/classifier.py` | small |
| Unit tests on a tiny synthetic table | `tests/test_classifier.py` | small |
| Live run plus acceptance checks | commands in section 6 | minutes for the grid search |

Already in place: the ModelCage training tables, the `modelcage:` catalogue
source, `default_model` reading `current.json`, runsc scoring with the models folder
mounted, and `evaluate` / `calibrate` accepting any classifier id.

---

## 8. Same process for the other categories

Text-generation and text-classification already work with the paper models. The same
command can retrain them later with ModelCage's own collected data:
- text-generation benign: `new_benign_syscall_counts_text-generation.parquet`; malicious: `new_malicious_syscall_counts_text-generation.parquet` + `injected_malicious_syscall_counts_text-generation.parquet`
- text-classification benign: `new_benign_syscall_counts_text-classification.parquet`; malicious: `new_MALHUG_tc_malicious_syscall_counts_text-classification.parquet` + `new_MALHUG_injected_malicious_syscall_counts_text-classification.parquet`

Keep the paper model as the default unless the retrained one beats it on section 6.
