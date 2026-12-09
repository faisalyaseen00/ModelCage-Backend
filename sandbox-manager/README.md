# ModelCage backend (sandbox-manager)

## Dynamic analysis = strace capture + pretrained classifiers

ModelCage loads an untrusted model file in a disposable container, records every
system call of the load with **strace**, and turns the trace into the same feature
row the pretrained research classifiers use, so they can score that row.

> **Current scope.** ModelCage currently performs **dynamic analysis only** (strace
> capture + One-Class SVM). **Static analysis** (pickle-opcode features, comparison
> with static scanners) and **network analysis** are **not done yet; they are the next
> phase.** Today the sandbox simply has no network, and the risk score only does a basic
> pickle-import check. The detector has been **tested on 400 models per category**
> (internal test set: 200 benign + 200 malicious).

```text
model file ─► quarantine ─► category check (symbolic, no unpickling on host)
     ▼
 runner container (image modelcage-strace-runner:v2, runc, hardened)
   run 1: strace -f     reference inference.py → torch.load(weights_only=False) → full log
   run 2: strace -c -f  same, in a fresh container                           → count table
     ▼
 app/strace_features.py (adapted from the reference StraceAnalyzer)
   {syscall: count} + seq_<a>_<b> + proc_seq_P1:<a>_P2:<b>
     ├─► category datasets (data/features, data/training)
     └─► classifier (pretrained or ModelCage-trained), scored inside a runsc container → benign / malicious / inconclusive
```

- Capture code: `app/analysis.py` (`DynamicAnalyzer.trace`, `trace_pair`), orchestrated by
  `ModelCage.execute_model` in `app/modelcage.py`.
- Categories: `text_generation`, `text_classification`, `feature_extraction` (the pretrained release's three).
- Timeout 120 s per run. `EXECUTION_PROFILE = "modelcage-strace-881515"` (`app/policy.py`).
- No sudo: a user in the `docker` group is enough. runsc must be installed as a
  Docker runtime for classifier scoring.
- The pretrained research release (MIT licence) is read from `pretrained/` (override with `MODELCAGE_PRETRAINED_HOME`) and
  checked against SHA-256 pins before use.

Details, commands and verdict rules: [docs/pretrained-classifiers.md](docs/pretrained-classifiers.md).
Verification status: see `../CLAUDE.md` section 6.

## Setup and run

Use Python 3.11 or 3.12 (3.13 removes the `cgi` upload parser).

```bash
cd sandbox-manager
.venv/bin/pip install -r requirements.txt
.venv/bin/pip install -e .
.venv/bin/python -m modelcage.analysis setup      # builds modelcage-strace-runner:v2 and the modelcage-venv volume
.venv/bin/python -m modelcage.web                # http://127.0.0.1:8080
```

Upload a `.pkl`, `.pickle`, `.bin`, `.pt` or `.pth` file (up to 1 GiB). The UI
redirects to `/?analysis=<uuid>` and polls `GET /analyses/<uuid>` once per second;
it shows real backend events (quarantine, category, both strace runs, counts,
observations, storage, cleanup). The server runs at most two analyses at once.

## Quarantine and hashing

Uploads are copied into a private, read-only quarantine before anything else;
the host never deserializes a model.

Every upload is identified by SHA-256 (`MODEL_HASHING_ENABLED = True` in
`app/policy.py`, resumed 2026-12-05). Set it to `False` to pause upload hashing;
uploads then run with hashing status `paused` and manifests with an expected
digest are rejected. The Hugging Face and local-manifest collectors always hash.

With hashing on: SHA-256 is computed while streaming into
`quarantine/<sha256>.pkl`, identical bytes share one copy, copies are never
overwritten, and the bytes are re-verified before staging into the container.
SQLite `model_artifacts` keeps one identity per digest and `model_submissions`
keeps every submission. SHA-256 proves byte identity, not safety or category.

## Risk score and reasons (`app/risk.py`)

Every scan report has `risk = {score, level, reasons}`. The classifier says
*whether* the load looked abnormal; the rules say *what* the model did, read
from the full strace log:

| Reason | Points |
|---|---|
| Classifier verdict malicious | 50, +up to 10 as the score falls below 0 |
| Classifier verdict inconclusive | 20 |
| `EXEC` started another program (execve after the runner) | 40 |
| `NET` outbound connect/sendto to an internet address | 35 |
| `SECRETS` read `/etc/passwd`, `.ssh`, `.aws`, other processes' environ, docker.sock | 20 |
| `WRITE` wrote a file outside `/tmp` | 15 |
| `PICKLE` pickle imports code-running functions (static read, web scan only) | 10 |
| `LOAD` model failed to load | 5 |

Capped at 100. Level: 70+ critical, 40+ high, 20+ medium, else low. Checked on
40 stored traces: every benign model scores 0; injected models score 92-100.
The harmless start-up calls every model makes (`bind(AF_INET6, port 0)`,
reading `/proc/self/environ`) are ignored.

## Demo models (`app/demo.py`)

```bash
.venv/bin/python -m modelcage.demo inject <benign pytorch_model.bin> demo/<name>_injected.bin
```

Writes a copy of a real checkpoint with a harmless payload (`os.system("id")`)
in front of its first pickle, the way the research datasets build injected
samples. Works for zip and legacy PyTorch files and never loads the model.
`demo/` (git-ignored) holds two real Hugging Face models and their injected copies:

| File | Category | Result (2026-12-05) |
|---|---|---|
| `tiny-gpt2_benign.bin` (sshleifer/tiny-gpt2) | text_generation | benign, risk 0 low |
| `tiny-gpt2_injected.bin` | text_generation | malicious, risk 100 critical |
| `bert-tiny_benign.bin` (M-FAC/bert-tiny-finetuned-sst2) | text_classification | benign, risk 0 low |
| `bert-tiny_injected.bin` | text_classification | malicious, risk 100 critical |

Use zip-format checkpoints for demos: legacy-format files such as
ProsusAI/finbert can be flagged by the pretrained classifiers although benign.

## Category identification

Category is identified automatically from bounded, symbolic pickle inspection
(no `pickle.load`, no imports, no reducers) plus optional model-config metadata.
Conflicting, unsupported or missing evidence ends as `pending_review` before any
container is created. Image models and other tasks outside the three categories
are `unsupported`. See [docs/category-identification.md](docs/category-identification.md).

## Isolation

- **Trace containers (runc):** no network, read-only root, all capabilities
  dropped, `no-new-privileges`, user `nobody`, 4 GiB memory, 256 PIDs, CPUs 0-3
  pinned, private `/tmp` tmpfs, only the venv volume mounted read-only.
  The configuration is read back from Docker and checked before the model is
  staged; a mismatch destroys the container without running the model. Each
  container is removed in `finally`.
- runc shares the host kernel, which is weaker than gVisor. This is deliberate:
  the pretrained classifiers only recognise strace traces from a normal kernel.
- **Classifier containers (runsc):** classifier `.pkl` files are pickles too, so
  they are only loaded inside runsc, with the model and data folders read-only.

The older generic sandbox API (`app/manager.py`, runsc, 60 s, 1 CPU, 64 PIDs) is
still in the code and its tests, but it is not the model-capture path.

## Stored artifacts

Paths are relative to the database's parent folder (default `sandbox-manager/`):

```text
data/raw/<category>/<analysis_id>_logs.log     strace -f full log (immutable)
data/raw/<category>/<analysis_id>_count.log    strace -c -f count table (immutable)
data/features/<category>/<analysis_id>.json    feature row (counts + seq_ + proc_seq_)
data/features/<category>.csv                   one row per complete capture, 360-syscall vocabulary
data/features/<category>.normalized.csv        same rows divided by the row total
data/training/                                 strict training view + modelcage_benign_syscall_counts_<tag>.csv
data/metadata/<analysis_id>.json               run metadata (written last)
data/observations/<analysis_id>.jsonl          observations derived from the full log
data/progress/<analysis_id>.progress.jsonl     lifecycle events
data/metadata.csv                              one row per run, every outcome
data/scans/                                  calibration.json and one-off scan reports
modelcage.sqlite, quarantine/
```

Artifacts are published with fsync and atomic no-overwrite links, read-only.
Runs captured with the old gVisor profile stay on disk but are excluded from
datasets (`unsupported_profile`). Dataset format: [docs/phase2-collection.md](docs/phase2-collection.md).

## Observations

`app/observations.py` turns the parsed strace log into evidence (process
execution, network attempts, file writes, sensitive paths, privilege operations,
writable+executable memory). These are observations, not verdicts. Groups can be
configured:

```python
from modelcage.modelcage import ModelCage
from modelcage.observations import ObservationPolicy
cage = ModelCage(observation_policy=ObservationPolicy(enabled_groups=("network", "privilege")))
```

## Collection

- Hugging Face: `.venv/bin/python -m modelcage.hub --workspace hf-strace --per-category 5`
  ([docs/automated-dataset-pipeline.md](docs/automated-dataset-pipeline.md)).
- Dashboard: `.venv/bin/python -m modelcage.collect_web --workspace hf-strace` → http://127.0.0.1:8090.
- Local reviewed manifest: `.venv/bin/python -m modelcage.collection manifest.json --workspace ...`.

`hf-data/` was created by root during old sudo runs; use a new workspace or
`sudo chown -R $USER hf-data` first.

## Tests

```bash
.venv/bin/python run_tests.py                                         # every test, one result per line
.venv/bin/python -m pytest -q tests -m 'not integration and not network'
.venv/bin/python -m modelcage.live_validation --output /tmp/modelcage-live-$(date +%s)   # integration suite
```

Unit tests use synthetic strace text (`tests/strace_fixtures.py`, `FakeTracer`);
they prove parsing and bookkeeping, not live capture. Live proof comes from the
integration tests ([docs/live-validation.md](docs/live-validation.md)). Known
failures from the hashing pause and current results: see `../CLAUDE.md` section 6.
