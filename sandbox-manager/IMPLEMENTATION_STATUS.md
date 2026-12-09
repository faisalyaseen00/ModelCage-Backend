# Implementation status

Current results and verification: see `../CLAUDE.md` section 6. This file only
describes what is implemented.

## Current state (2026-12-03): strace capture

gVisor SecCheck capture has been **removed** (`app/seccheck.py`,
`app/seccheck_proto/`, `app/syscall_names.py`, `app/features.py`,
`docs/runsc-capabilities.json` and the SecCheck tests are gone). Model capture
is now strace only, built to match the pretrained research release:

- `app/analysis.py`: runs the reference `inference.py` (`torch.load(weights_only=False)`)
  twice per model in fresh hardened runc containers from
  `modelcage-strace-runner:v2` (run 1 `strace -f`, run 2 `strace -c -f`, 120 s).
  Also the classifier catalogue, scoring inside runsc, `calibrate`, `evaluate`
  and the `setup|models|evaluate|calibrate|scan` CLI.
- `app/strace_features.py`: adapted from the reference `StraceAnalyzer` (counts,
  `seq_` n-grams, `proc_seq_P1:x_P2:y`).
- `app/modelcage.py`: `ModelCage(tracer=DynamicAnalyzer)` keeps the same stages,
  quarantine, category gate, registry and storage.
- `app/raw_events.py`: stores `raw/<category>/<id>_logs.log`, `<id>_count.log`
  and `features/<category>/<id>.json`.
- `app/datasets.py`: category CSVs over the 360-syscall vocabulary, plus
  `training/modelcage_benign_syscall_counts_<tag>.csv` in the training-table format.
- Categories: `text_generation`, `text_classification`, `feature_extraction`.
  `image_classification` is no longer a category.
- `EXECUTION_PROFILE = "modelcage-strace-881515"`; older gVisor runs are excluded
  from datasets as `unsupported_profile`.
- sudo is no longer required; Docker group membership is enough.

Unit tests use synthetic strace text (`tests/strace_fixtures.py`). Live tests:
`tests/test_analysis.py`, `tests/test_model_poc.py` and the Docker isolation
tests, run by `modelcage.live_validation`.

Still paused: upload hashing (`MODEL_HASHING_ENABLED = False`). Collectors
enable hashing themselves.

ModelCage's own classifier training is built (`app/classifier.py`, `train` and
`accept`), see [docs/retraining.md](docs/retraining.md).

Not built: opcode (static) features for the hybrid/static pretrained classifiers,
SHAP explanations, detection rules, risk
scoring, parallel workers, inference-time capture.

## Scope and next phase

**Current scope.** ModelCage currently performs **dynamic analysis only** (strace
capture + One-Class SVM). **Static analysis** (pickle-opcode features, comparison
with static scanners) and **network analysis** are **not done yet; they are the next
phase.** Today the sandbox simply has no network, and the risk score only does a basic
pickle-import check. The detector has been **tested on 400 models per category**
(internal test set: 200 benign + 200 malicious).

Naming: classifier ids are `pretrained:<path>`, image `modelcage-strace-runner:v2`,
volume `modelcage-venv`, profile `modelcage-strace-881515`, scans in `data/scans/`.

## Earlier work that is still in place

- Disposable Docker sandbox and generic sandbox API (`app/manager.py`,
  `app/policy.py`), web upload UI with live progress (`app/web.py`).
- Quarantine with optional SHA-256 identity, no-overwrite read-only copies and
  re-verification before staging (`app/quarantine.py`).
- Automatic category identification by symbolic pickle inspection
  ([docs/category-identification.md](docs/category-identification.md)).
- Immutable, atomically published per-run artifacts; metadata written last.
- Observation policy (`app/observations.py`), now fed from the strace full log.
- Local reviewed-manifest collector (`app/collection.py`) and Hugging Face
  collector with SHA-256 dedup before download and family quotas (`app/hub.py`),
  plus the collection dashboard (`app/collect_web.py`).

## History

Reports from 2026-10-12 to 2026-11-18 described the gVisor SecCheck capture
path, its runsc control-directory/sudo problems and its live-validation results.
That path no longer exists, so those reports were removed from this file; see
git history (`69b94b3` … `b495e3c`) if needed.
