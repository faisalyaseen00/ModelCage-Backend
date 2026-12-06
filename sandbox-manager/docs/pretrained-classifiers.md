# Pretrained classifiers

ModelCage captures traces the same way as the DynaHug research release (MIT licence), so its published trained
classifiers can score models scanned by ModelCage. Code: `app/analysis.py`,
`app/strace_features.py`. Verification status: see `../../CLAUDE.md` section 6.

## Where the pretrained release comes from

- Folder: `DynaHug-main` next to the `ModelCage-Backend` repo, or `MODELCAGE_PRETRAINED_HOME`.
- Before building anything, `check_upstream` verifies SHA-256 pins (`PINNED`) of
  `src/inference.py`, `utils/utils.py`, `pyproject.toml`, `uv.lock`,
  `requirements.txt`, `.python-version` and `classifier/syscalls.txt` (release
  `8815158`). Any difference is refused.
- `classifier/models` and `classifier/data` are used as they are, mounted
  read-only, never modified.

## Commands

```bash
cd sandbox-manager
.venv/bin/python -m modelcage.analysis setup                       # build modelcage-strace-runner:v2 (+ dynahug-venv volume if missing)
.venv/bin/python -m modelcage.analysis models --category text_generation   # list classifiers; "!" = needs opcode features
.venv/bin/python -m modelcage.analysis models --folds --json       # include per-fold models, JSON for the frontend
.venv/bin/python -m modelcage.analysis evaluate [--category C] [--classifier ID ...] [--output report.json]
.venv/bin/python -m modelcage.analysis calibrate                   # trace a known-safe checkpoint 3 times, mark trusted classifiers
.venv/bin/python -m modelcage.analysis scan path/to/pytorch_model.bin --category text_generation [--classifier ID]
```

Categories: `text_generation`, `text_classification`, `feature_extraction`.

## Capture (same as the pretrained release)

- Image `python:3.10.12-slim` + strace, the release's locked environment (`uv.lock`)
  in the `dynahug-venv` volume, the reference `inference.py` with `--clean_mode true`.
- Two runs per model, each in a fresh runc container:
  1. `strace -f` → full log (sequences, observations)
  2. `strace -c -f` → count table (presence/frequency)
- 120 s timeout per run (`timeout --preserve-status`); exit codes 124/137/143
  are recorded as `timed_out`.
- 4 CPUs pinned (`cpuset 0-3`), because thread counts are part of the features.
- Container hardening and the read-back policy check are described in the README.

## Features (`app/strace_features.py`)

| Key | Source |
|---|---|
| `<syscall>` | `calls` column of the `strace -c` table |
| `seq_<a>_<b>` | syscall 2-grams from the full log (n from the classifier folder name, `_<n>gram`, default 2) |
| `proc_seq_P1:<a>_P2:<b>` | process-aware n-grams; PIDs renamed P1, P2, … in order of first appearance |

Classifier input is built as in the reference `svm.py`: `presence_<key>` (0/1) and
`frequency_<key>` (count) for every vocabulary syscall and every `seq_`/
`proc_seq_` key; the model's `DictVectorizer` keeps only the features it was
trained on; its scaler is applied to `frequency_*` columns only. The vocabulary
is the 360 syscall names (`app/syscalls.txt`, MIT licence in
`app/THIRD_PARTY_LICENSE`).

## Classifiers

- Ids: `pretrained:<path under classifier/models>`, or `modelcage:<path>` for
  ModelCage-trained classifiers in `data/classifier/models/` (none yet; a
  `current.json` there would select the default).
- A classifier folder needs `vectorizer.pkl`, `scaler.pkl`, `oneclass_svm_model.pkl`.
- Default per category: the paper model in `DEFAULT_MODELS`.
- Usable live: `presence`/`frequency`/`sequence`/`proc_seq` models with
  OneClassSVM, SGDOneClassSVM or IsolationForest.
- Not usable live: hybrid/static models (they need pickle-opcode features ModelCage
  does not compute). They are listed with `!` and refused, not scored with missing features.
- All classifier pickles are loaded only inside a runsc container.

## Verdict rules (`verdict` in `app/analysis.py`)

| Condition | Verdict |
|---|---|
| Classifier not calibrated on this host (`calibrate` did not see a known-safe checkpoint score ≥ 0 every run) | `inconclusive` |
| Decision score < 0 | `malicious` (notes when the model also failed to load) |
| Score ≥ 0 but the model failed to load | `inconclusive` |
| strace produced no counts | `inconclusive` |
| Otherwise | `benign` |

## Outputs

- `scan`: `data/scans/<scan_id>/strace_logs.log`, `strace_count.log`, `report.json`.
- `calibrate`: `data/scans/calibration.json`.
- `evaluate`: printed per dataset (samples, flagged, accuracy, F1) next to the
  classifier's published `test_results.csv`; JSON with `--output`.
- Collection runs: see [phase2-collection.md](phase2-collection.md). The
  `data/training/modelcage_benign_syscall_counts_<tag>.csv` tables use the pretrained release's
  `classifier/data` column layout (`name`, `filename`, syscalls, `seq_*`, `proc_seq_*`).
