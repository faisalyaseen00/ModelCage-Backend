# ModelCage Backend

ModelCage is a final-year project: a product whose core module is **dynamic
analysis of untrusted ML model files**. A model is loaded inside a disposable
container, every system call of the load is recorded, and a One-Class SVM decides
whether that behaviour is normal (benign) or anomalous (likely a malicious pickle
that runs code when loaded).

ModelCage's dynamic analysis captures traces exactly the way the published
research system it builds on does, so that system's **pretrained classifiers can
be used directly** to judge models scanned by ModelCage. Credit: DynaHug,
"Learning to Detect Malicious Pre-trained Models via Dynamic Analysis" (MIT
licence, `app/THIRD_PARTY_LICENSE`). Their release (code, 1,005 trained
classifiers, feature tables) lives in `../DynaHug-main`.

Naming: ModelCage's own code does not use the DynaHug name (renamed 2026-12-05).
The name appears only where it refers to that external release: the
`DynaHug-main` folder and its data file names, the licence, the `dynahug-venv`
Docker volume (Docker cannot rename volumes) and `/opt/dynahug` inside the frozen
runner image. Old `dynahug:` classifier ids and the old execution profile name
`dynahug-strace-881515` are still accepted.

All backend code lives in `sandbox-manager/`. Run every command from that folder.
The web frontend is a separate repo: `../ModelCage-Forntend` (React + Vite).

---

## 1. Folders this project depends on

| Path | What it is |
|---|---|
| `ModelCage-Backend/sandbox-manager/` | This backend (Python 3.11/3.12, `.venv`) |
| `ModelCage-Forntend/` | Frontend; its `server/scan_bridge.py` calls this backend |
| `DynaHug-main/` | Pretrained research release (DynaHug) from the authors. Override with `MODELCAGE_PRETRAINED_HOME` |
| `DynaHug-main/classifier/models/` | 1,005 trained classifier folders (3.8 GB): 350 final models + 655 per-fold models |
| `DynaHug-main/classifier/data/` | Feature tables (1.5 GB): benign, MALHUG, PickleBall, injected, HF wild, internal test sets |
| `ModelCage-Backend/third_party/DynaHug` | Old pinned git clone (only 4 models). No longer used; `DynaHug-main` replaced it |

`DynaHug-main`'s code is byte-identical to release commit `8815158`. ModelCage
checks SHA-256 pins of `src/inference.py`, `utils/utils.py`, `pyproject.toml`,
`uv.lock`, `requirements.txt`, `.python-version` and `classifier/syscalls.txt`
(`PINNED` in `app/analysis.py`) before building anything. Models and data are used
as they are, never modified.

---

## 2. How the dynamic analysis works now

```text
model file ─► quarantine (hash, read-only copy) ─► category check (no unpickling on host)
     │
     ▼
 strace runner container  (image modelcage-strace-runner:v2, runc, hardened)
   run 1: strace -f     python inference.py → torch.load(weights_only=False)  → full log
   run 2: strace -c -f  same, fresh container                                 → count table
     │
     ▼
 app/strace_features.py  (adapted from the reference StraceAnalyzer)
   counts {syscall: n} + seq_<a>_<b> + proc_seq_P1:<a>_P2:<b>   = one training-table row
     │
     ├─► datasets: data/features/<category>.csv, data/training/modelcage_benign_syscall_counts_<tag>.csv
     └─► classifier: pretrained or ModelCage-trained (vectorizer.pkl + scaler.pkl + oneclass_svm_model.pkl)
           scored inside a separate runsc container → +1 benign / −1 anomaly, decision score
```

| Step | Code |
|---|---|
| Quarantine, identity, category validation, progress events, storage | `app/modelcage.py` `ModelCage.execute_model` |
| strace runner, two strace runs, container hardening + policy check | `app/analysis.py` `DynamicAnalyzer.trace`, `trace_pair`, `_sandbox` |
| strace parsing, n-grams, process renaming, observation events | `app/strace_features.py` |
| Classifier catalogue, scoring, calibration, evaluation | `app/analysis.py` `catalog`, `classify`, `calibrate`, `evaluate` |
| Immutable per-run artifacts | `app/raw_events.py` `PolicyEventStore.finalize` |
| Category CSVs + training tables | `app/datasets.py` |
| Hugging Face discovery/download (unchanged logic) | `app/hub.py`, `app/collection.py` |

Why it matches the pretrained release exactly:
- Same base image (`python:3.10.12-slim` + strace), same locked Python environment
  (the release's `uv.lock`, in the `dynahug-venv` volume), same `inference.py`.
- Same two strace runs, 120 s timeout, `--clean_mode true`, 4 CPUs pinned
  (thread counts are part of the features).
- Same 360-name syscall vocabulary (`app/syscalls.txt`, copied from
  the release's `classifier/syscalls.txt`, MIT licence in `app/THIRD_PARTY_LICENSE`).
- Same feature construction as the reference `svm.py` (`presence_*`, `frequency_*`,
  `StandardScaler(with_mean=False)` on `frequency_*` only).

### Isolation

- **Trace containers (runc):** no network, read-only root, all capabilities dropped,
  `no-new-privileges`, user `nobody`, 4 GiB memory, 256 PIDs, private `/tmp` tmpfs,
  only the venv volume mounted read-only. The configuration is re-read from Docker
  and verified before the model is staged; any mismatch destroys the container
  without running the model. Containers are removed in `finally` every time.
  runc shares the host kernel, which is weaker than gVisor. This was a deliberate
  choice: the pretrained classifiers only recognise strace traces from a normal kernel.
- **Classifier containers (runsc / gVisor):** classifier `.pkl` files are pickles
  too, so they are only ever loaded inside runsc, with `classifier/models` and
  `classifier/data` mounted read-only.
- The host never `pickle.load`s / `torch.load`s / `joblib.load`s a model or classifier.

### Verdict rules (`app/analysis.py` `verdict`)

| Condition | Verdict |
|---|---|
| Classifier not calibrated on this host (a known-safe checkpoint did not score ≥ 0 every time) | `inconclusive` |
| Decision score < 0 | `malicious` (anomaly; also notes if the model failed to load) |
| Model failed to load, score ≥ 0 | `inconclusive` |
| Otherwise | `benign` |

---

## 3. Using all the pretrained models

```bash
cd sandbox-manager
.venv/bin/python -m modelcage.analysis setup                       # build runner image v2 (+ venv volume if missing)
.venv/bin/python -m modelcage.analysis models --category text_generation   # list every classifier ("!" = needs opcode features)
.venv/bin/python -m modelcage.analysis evaluate                    # reproduce the published evaluation on the release's own data
.venv/bin/python -m modelcage.analysis calibrate                   # trace a known-safe checkpoint, mark trusted classifiers
.venv/bin/python -m modelcage.analysis scan path/to/pytorch_model.bin --category text_generation [--classifier <id>]
```

- Classifier ids look like `pretrained:<path under classifier/models>` (or
  `modelcage:<path>` for classifiers trained by ModelCage later, kept in
  `data/classifier/models/`; `current.json` there selects the default).
- Default per category = the paper's model (`DEFAULT_MODELS` in `app/analysis.py`),
  e.g. `text-generation/2000_benign_data_presence_frequency_new_logs_std_scaler_nomean_best/OneClassSVM/params-gamma_0.1_kernel_rbf_nu_0.01`.
- Supported live: models using `presence`, `frequency`, `sequence_*`, `proc_seq_*`
  features (2/3/4-gram read from the folder name), with OneClassSVM,
  SGDOneClassSVM or IsolationForest. 95 of the 350 final models.
- Not yet supported live: **hybrid / static** models (255 of 350, all
  text-generation). They also need pickle-opcode features from the release's static
  pipeline (`experiments/scripts/`, Fickling). They are listed with `!` and refused
  rather than scored with missing features. `evaluate` can still be extended to them.
- Category `all` (non-clustered) models are listed and selectable by id.

---

## 4. Frontend (`../ModelCage-Forntend`)

- `server/scan-api.ts`: `POST /api/scan?filename=&category=` streams a scan and
  always uses the category's default One-Class SVM (a `classifier` param is
  refused); `GET /api/models?category=` returns the classifier catalogue;
  `GET /api/accuracy` serves `data/accuracy.json` + calibration status. Localhost only. Set `MODELCAGE_BACKEND` if the backend
  is not at `~/Documents/GitHub/ModelCage-Backend/sandbox-manager`.
- `server/scan_bridge.py`: runs `DynamicAnalyzer.scan`, reads the pickle opcodes
  statically (never executes), emits stage/log/report JSON lines. Risk score,
  level and reasons come from the backend's `app/risk.py` (same as the CLI).
- Scan page: category picker; the classifier is shown read-only as
  "One-Class SVM <category> model". Report page: same name, risk score 0-100,
  risk level, reasons. Home page: "Measured Accuracy" panel (`AccuracyPanel.tsx`).
- Run: `npm run dev` in the frontend folder.

---

## 5. Changes made on 2026-12-03 (Claude Code session)

Goal set by the user: make ModelCage's dynamic analysis fully compatible with
the pretrained release so the authors' trained models work, keep the `sandbox-manager/app`
layout, use **strace only** (no gVisor SecCheck capture), use the release's three
categories, update the frontend, and make everything run for real.

Backend (`sandbox-manager/`):

| File | Change |
|---|---|
| `app/analysis.py` | Rewritten. Reads `DynaHug-main` (`MODELCAGE_PRETRAINED_HOME`) with SHA-256 pins instead of the git clone. Image `v2` no longer bakes models in; `classifier/models`, `classifier/data` and ModelCage's own models are mounted read-only into runsc scoring containers. New: `catalog`, `resolve`, `default_model`, `trace_pair`, generic `classify(row, models)` (all DynaHug feature types), per-classifier `calibrate`, `evaluate` (DynaHug's evaluation on their tables, compared with each model's `test_results.csv`), CLI `models` / `evaluate` / `scan --classifier` |
| `app/strace_features.py` | New. Adapted from the reference `StraceAnalyzer`: count-table parser, full-log parser, syscall and `P1/P2` process n-grams, feature-row builder, adapter to the observation format |
| `app/syscalls.txt`, `app/THIRD_PARTY_LICENSE` | New. Syscall vocabulary and MIT licence of the pretrained release |
| `app/modelcage.py` | Capture replaced: `ModelCage(tracer=DynamicAnalyzer)` runs the two strace runs instead of SecCheck. Same stages, quarantine, category gate, registry and storage. Timeouts detected from exit codes 124/137/143 |
| `app/raw_events.py` | `PolicyEventStore.finalize` publishes `raw/<category>/<id>_logs.log`, `_count.log` and `features/<category>/<id>.json` (feature row) |
| `app/datasets.py` | Counts from strace count logs, 360-syscall vocabulary as columns, eligibility uses `strace_verified`/`event_source`, plus `training/modelcage_benign_syscall_counts_<tag>.csv` in the training-table format |
| `app/policy.py` | `EXECUTION_PROFILE = "modelcage-strace-881515"`; old gVisor measurements are excluded as `unsupported_profile` |
| `app/hub.py`, `app/collection.py`, `app/collect_web.py`, `app/web.py`, `app/live_validation.py` | Text and paths updated for strace; dashboard checks Docker + runner image instead of root. **sudo is no longer needed** |
| `app/docker_runtime.py` | Removed `exec_monitored` (SecCheck launcher) |
| `images/strace-runner.Dockerfile` | Model folders are mount points, not copies |
| `pyproject.toml`, `requirements.txt` | Removed protobuf; added scikit-learn 1.7.1, numpy 2.2.6, joblib 1.5.2, pandas 2.3.3, pyarrow (the release's versions) |
| Removed | `app/seccheck.py`, `app/seccheck_proto/`, `app/syscall_names.py`, `app/features.py`, `docs/runsc-capabilities.json`, SecCheck tests |
| Tests | `tests/strace_fixtures.py` (`FakeTracer`, synthetic strace output) replaces the SecCheck fixtures; category, dataset, identification, progress, hub, POC tests ported; new strace-parser, catalogue and live integration tests in `tests/test_analysis.py` |

Frontend (`../ModelCage-Forntend`): `server/scan-api.ts` (`/api/models`,
`classifier` param), `server/scan_bridge.py` (new backend API, classifier in
report), `src/lib/scan/types.ts`, `scan-service.ts`, `scan-store.tsx`,
`src/routes/scan.tsx` (classifier picker), `src/routes/report.tsx`.

## 5b. Changes made on 2026-12-05 (Claude Code session)

| Area | Change |
|---|---|
| Rename | DynaHug name removed from ModelCage's own code (see the naming note at the top) |
| `app/hub.py` | `--discard-checkpoints`: delete each model file after tracing |
| `app/risk.py` (new) | Risk score 0-100, level and reasons (rules: EXEC, NET, SECRETS, WRITE, PICKLE, LOAD + classifier). In every scan report as `risk` |
| `app/demo.py` (new) | `python -m modelcage.demo inject <src> <dst>`: harmless `os.system("id")` injected copy (zip and legacy PyTorch). Demo set in `sandbox-manager/demo/` (git-ignored) |
| `app/analysis.py` | `pretrained:` ids (old `dynahug:` accepted), `data/scans/` workspace, default classifier must be a One-Class SVM, `risk` in scan reports |
| `app/policy.py` | Upload hashing resumed (`MODEL_HASHING_ENABLED = True`) |
| Tests | `tests/test_risk.py`, `tests/test_demo.py`, discard test in `tests/test_hub.py`; `tests/test_category_routing.py` fixed (feature_extraction is never identified from a pickle alone) |
| Feature-extraction classifier | Full grid with 15 local traces: test accuracy 0.989, recall 1.0, but local reference scores −0.02/−0.004/−0.019 and only 7/15 unseen local FE encoders score benign (leave-one-out). **Not accepted**; FE stays `inconclusive`. Weighting local rows or a smoother kernel reached 11/15 at best and lowered recall below 0.90 |
| Frontend | Single One-Class SVM per category, risk score on the report, accuracy panel on the home page |

Nothing has been committed.

---

## 6. Verification status

All checks below were run for real on this machine on 2026-12-03 (Docker, runner
image `modelcage-strace-runner:v2`, `DynaHug-main` release). No simulated data.

| Claim | Status | Evidence |
|---|---|---|
| Pretrained models work inside ModelCage | **Verified** | `python -m modelcage.analysis evaluate` (runsc scoring on the release's own tables). Internal test-set accuracy: text-generation 0.995 (published 0.985), text-classification 0.980 (published 0.980), feature-extraction 0.983 (published 0.980). Text-generation: MALHUG 20/20, PyPI-injected 1000/1000, MALHUG-injected 986/1000, PickleBall 2/2, HF wild 3/3 flagged; 1 of 2,025 benign flagged |
| ModelCage's own strace capture matches the pretrained release | **Verified** for text-generation and text-classification | `calibrate`: a known-safe checkpoint traced on this host scores +0.09…+0.21 with both paper models, 3/3 runs |
| Feature-extraction paper model usable on this host | **No** (verdicts are `inconclusive`) | Scores −1.016 for every model. Our counts match the pretrained FE training data, but this older model (no `std_scaler_nomean`) leaves counts almost unscaled, so ~8 extra `newfstatat` calls out of ~22,000 push the RBF kernel to 0. Fix: train a ModelCage FE classifier (section 7) |
| Real Hugging Face models scanned | **Verified** | `sshleifer/tiny-gpt2` benign (+0.116), `M-FAC/bert-tiny-finetuned-sst2` benign (+0.098), tiny-gpt2 with an injected `os.system` payload **malicious** (−1.349; trace shows `execve("/bin/sh", …)`) |
| Full automated pipeline (hub → download → quarantine → 2× strace → datasets) | **Verified** | `python -m modelcage.hub --workspace hf-strace --per-category 1`: BAAI/bge-small-zh-v1.5 (39,570 syscalls), ProsusAI/finbert (41,174), openai-community/gpt2 (40,808), all `captured`; rows in `hf-strace/data/features/*.csv` and training-table `hf-strace/data/training/modelcage_benign_syscall_counts_<tag>.csv`; 0 containers left |
| Live integration tests | **3 passed** | `pytest -m integration tests/test_model_poc.py tests/test_analysis.py` (real capture + storage + cleanup, published evaluation reproduction, real trace scored by every paper model) |
| Frontend end to end | **Verified** | Scan page lists the live catalogue (341 text-generation classifiers, 86 usable). A real scan via `/api/scan` flagged the injected model; the report page shows verdict, score and classifier |

**Re-checked on 2026-12-05** (after the rename, risk score and hashing changes):

| Claim | Status | Evidence |
|---|---|---|
| Accuracy reproduced, saved for the UI | **Verified** | `python -m modelcage.analysis evaluate --output data/accuracy.json`: internal accuracy text-generation 0.995 (paper 0.985), text-classification 0.980 (0.980), feature-extraction 0.983 (0.980). Malicious caught: 2,011/2,025, 1,989/2,004, 2,007/2,017. False alarms on unseen benign: 1/2,025, 28/2,004, 18/2,017 |
| Calibration on this host | **Verified** text-generation (+0.211), text-classification (+0.149); feature-extraction not (−1.016) |
| Demo set end to end through `/api/scan` | **Verified** | `demo/tiny-gpt2_benign.bin` benign +0.121 risk 0 low; `tiny-gpt2_injected` malicious −1.349 risk 100 critical (EXEC `/bin/sh -c id`, SECRETS `/etc/passwd`, PICKLE `os system`); `bert-tiny_benign` benign +0.044 risk 0; `bert-tiny_injected` malicious −1.068 risk 100 critical |
| Risk rules on stored traces | **Verified** | 40 traces: every benign scores 0; injected 92-100; a classifier false positive (`benign_b`) scores 56 high, not critical |
| Live integration tests | **3 passed** | `pytest -m integration tests/test_model_poc.py tests/test_analysis.py`; 0 containers left |
| Unit tests | **219 passed** | includes `test_risk.py`, `test_demo.py` |
| Website | **Verified in browser** | Scan page shows "One-Class SVM <category> model"; home page "Measured Accuracy" panel shows the numbers above |

**Known limitation found 2026-12-05:** benign checkpoints in PyTorch's *legacy*
(non-zip) format can be flagged by the pretrained classifiers. ProsusAI/finbert
(legacy) scored −1.065 as text-classification although it is benign; the risk
score stays 60 (high, not critical) because no behaviour rule fired. The models
that score benign (tiny-gpt2, bert-tiny) are zip-format. For the demo use the
zip-format files in `demo/`. Mention this limitation in the report.

Unit tests: `.venv/bin/python -m pytest -q tests -m 'not integration and not network'`.
All pass since 2026-12-05 (hashing resumed, routing test fixed). Unit tests
use synthetic strace text and prove parsing/bookkeeping only; live proof comes
from the integration tests and the commands in section 3.

---

## 7. Not built yet / next steps

- Opcode (static) features, to use the 255 hybrid/static pretrained models live.
- ModelCage's own training is **built**: `python -m modelcage.classifier train|accept|default`
  (`app/classifier.py`; plan and acceptance criteria in `sandbox-manager/docs/retraining.md`).
  First feature-extraction run (2026-12-03, quick grid, 1 local trace) passed every
  check except calibration on this host (−0.227), so it is not the default.
  Second run (2026-12-05, full grid, 15 local traces) not accepted either (section 5b).
  **Next:** collect more local feature-extraction traces (aim 50+) once disk space
  is freed: `python -m modelcage.hub --workspace hf-strace --category feature_extraction
  --per-category 40 --scan-limit 1000 --discard-checkpoints`, then
  `python -m modelcage.classifier train --category feature_extraction --workspace hf-strace`
  and `accept`. Collection was stopped at 15 because the disk was full.
- `--discard-checkpoints` (hub collector) deletes each model file after tracing
  and keeps traces, features, hash and the pinned revision. Use it while the disk
  is nearly full.
- Risk score and behaviour rules: **built** (`app/risk.py`).
- Not built: SHAP explanations, parallel workers, comparison with static scanners
  (picklescan, ModelScan, Fickling), non-pickle formats (Keras `.h5` Lambda layers).

---

## 8. Working on this repo

- Python 3.11 or 3.12 (`sandbox-manager/.venv`). 3.13 breaks the `cgi` upload parser.
- Docker must be reachable by your user; runsc must be installed as a Docker runtime (classifier scoring).
- Never `torch.load`, `pickle.load` or `joblib.load` a collected model or a classifier on the host.
- Changing the runner image or its libraries changes syscall profiles: bump `IMAGE` in `app/analysis.py` and `EXECUTION_PROFILE` in `app/policy.py`, then re-run `calibrate` and `evaluate`.
- Old runs in `data/` and `hf-data/` were captured with gVisor SecCheck; they stay on disk but are excluded from datasets. Collect again to rebuild datasets.
- Web UI: `.venv/bin/python -m modelcage.web` → http://127.0.0.1:8080. Collection dashboard: `.venv/bin/python -m modelcage.collect_web --workspace hf-data` → http://127.0.0.1:8090.
- `hf-data/` was created by root (old sudo runs). Use a new workspace (e.g. `--workspace hf-strace`) or `sudo chown -R $USER hf-data` first.
- History before this change: see git log (`69b94b3` … `b495e3c`), built by Faisal Yaseen and Waseem Sajjad across earlier sessions.
