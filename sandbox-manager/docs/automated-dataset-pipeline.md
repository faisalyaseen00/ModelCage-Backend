# ModelCage automated dataset pipeline

How ModelCage collects models from Hugging Face, loads each one under strace in
the strace runner container, and builds the three category datasets.
Run every command from `sandbox-manager/`. Verification status: see
`../../CLAUDE.md` section 6.

---

## 1. Overview

```text
Hugging Face listing (per category, ranked by downloads)
  ├─ 1. Category check      hub metadata: pipeline tag, config architectures, tags, library
  ├─ 2. Checkpoint pick     single pytorch_model.bin ≤ 1 GiB with LFS SHA-256 and size
  ├─ 3. Already processed?  SHA-256 in registry → duplicate; family quota full → skip   (no download)
  ├─ 4. Download            pinned revision; size and SHA-256 must match the hub
  ├─ 5. Quarantine          private, read-only, content-addressed copy; re-verified before use
  ├─ 6. Trace run 1         fresh hardened runc container, strace -f, reference inference.py → full log
  ├─ 7. Trace run 2         fresh container, strace -c -f → syscall count table
  ├─ 8. Store               raw logs + feature row + metadata (immutable)
  ├─ 9. Datasets            category CSVs and training tables rebuilt
  ├─ 10. Destroy            each container removed in finally
  └─ 11. Registry + folder  status recorded, model kept under models/<category>/
```

| Category | Hugging Face pipeline tag | Accepted architectures |
|---|---|---|
| `text_generation` | `text-generation` | causal-LM heads, e.g. `GPT2LMHeadModel`, `OPTForCausalLM` |
| `text_classification` | `text-classification` | sequence-classification heads, e.g. `BertForSequenceClassification` |
| `feature_extraction` | `feature-extraction` | base encoders, e.g. `BertModel`, `RobertaModel`, `MPNetModel` |

Lists: `ARCHITECTURES` and `FEATURE_ENCODERS` in `app/categories.py`. A base
encoder counts only together with the `feature-extraction` pipeline tag.

---

## 2. One-time setup

| Requirement | Check |
|---|---|
| Docker, usable by your user (docker group) | `docker info` |
| runsc registered as a Docker runtime (classifier scoring only) | `docker info --format '{{json .Runtimes}}'` |
| Python 3.11 or 3.12 venv | `.venv/bin/python --version` |
| `pretrained/` in this repo, or `MODELCAGE_PRETRAINED_HOME` | `ls pretrained` |
| Internet on the host | only the host downloads; containers are offline |

```bash
.venv/bin/pip install -r requirements.txt
.venv/bin/pip install -e .
.venv/bin/python -m modelcage.analysis setup
```

`setup` checks the pinned file hashes of the pretrained release, builds `modelcage-strace-runner:v2`
(`python:3.10.12-slim` + strace) and fills the `modelcage-venv` volume from
the pinned `uv.lock` if it is missing. No sudo is needed.

Optional: `HF_TOKEN` if Hugging Face rate-limits anonymous requests.

---

## 3. Commands

### 3.1 Preview (no download)

```bash
.venv/bin/python -m modelcage.hub --workspace hf-strace --dry-run --scan-limit 20
```

### 3.2 Confirm capture works

```bash
.venv/bin/python -m modelcage.live_validation --output /tmp/modelcage-live-$(date +%s)
```

Must report `validated: true` ([live-validation.md](live-validation.md)).

### 3.3 Collect

```bash
.venv/bin/python -m modelcage.hub --workspace hf-strace --per-category 5
.venv/bin/python -m modelcage.hub --workspace hf-strace --category feature_extraction --per-category 10
.venv/bin/python -m modelcage.hub --workspace hf-strace \
  --category text_generation --category text_classification --per-category 20 --scan-limit 500
```

| Option | Default | Meaning |
|---|---|---|
| `--workspace` | required | Folder for this collection |
| `--category` | all three | Repeat to select several |
| `--per-category` | 5 | Stop after this many **new** successful models per category in this run |
| `--scan-limit` | 100 | Hub models examined per category (maximum 1000) |
| `--family-limit` | 20 | Maximum successful models per family (config `model_type`) per category |
| `--retry-failed` | off | Re-run failed or interrupted models |
| `--dry-run` | off | List and validate only |

The terminal shows every HTTP request, decision, download, SHA-256 check,
both strace runs, syscall counts and cleanup. Stop with Ctrl+C.

Use one OS user per workspace. `hf-data/` was created by root during old sudo
runs: use a new workspace or `sudo chown -R $USER hf-data` first.

### 3.4 Browser dashboard

```bash
.venv/bin/python -m modelcage.collect_web --workspace hf-strace
```

<http://127.0.0.1:8090> (localhost only). Starts and stops runs (including dry
runs), shows each model's steps, the live log, dataset row counts and the
registry, and downloads the dataset CSVs (never raw traces, quarantine or
models). It checks that Docker answers and the runner image exists; without
them only dry runs work.

### 3.5 Resume

Run the same command again. Repositories already `succeeded`, `rejected` or
`duplicate` at the same revision are skipped; registered SHA-256 values are
skipped before download; runs left `running` become `interrupted` (rerun with
`--retry-failed`); a lock stops two collectors on one workspace.

### 3.6 Rebuild datasets offline

```bash
.venv/bin/python -m modelcage.datasets --data hf-strace/data
```

Rebuilds every CSV from the stored count logs, metadata and feature rows
without running any model.

---

## 4. What happens to each model

### 4.1 Category check (before download)

Accepted for category *C* only if all hold: public, not gated or disabled;
`library_name` is `transformers`; `pipeline_tag` equals *C*'s tag;
`config.architectures` has a recognised head for *C*; and the combined hub
evidence resolves to *C* alone. The reason is stored as `category_acceptance`
in the registry, metadata and `model.json`. Rejections go to `hub_candidates`.

Common rejection reasons: wrong library (`timm`, `sentence-transformers`),
pipeline tag mismatch, no recognised head, safetensors only (cannot run code on
load), sharded checkpoint, larger than 1 GiB, private/gated.

### 4.2 Deduplication and diversity (before download)

- SHA-256 from the hub's LFS metadata already registered → `duplicate`.
- Same SHA-256 registered under another category → rejected.
- Family at `--family-limit` successful models → `quota_skipped`.

### 4.3 Download and quarantine

Streamed from `huggingface.co/<repo>/resolve/<revision>/pytorch_model.bin`;
size and SHA-256 must match. Copied to `quarantine/<sha256>.pkl` (read-only,
never overwritten) and re-verified before staging. The host never imports,
unpickles or loads a model; category inspection is symbolic only.

### 4.4 Tracing (`app/analysis.py`)

| Setting | Value |
|---|---|
| Image | `modelcage-strace-runner:v2` |
| Runtime | `runc` (the pretrained classifiers expect strace traces from a normal kernel) |
| Program | the reference `inference.py` → `torch.load(..., weights_only=False)`, `--clean_mode true` |
| Runs | 1: `strace -f` full log; 2: `strace -c -f` counts; each in a fresh container |
| Timeout | 120 s per run |
| Network | `none` |
| Root filesystem | read-only; private `/tmp` tmpfs |
| Privileges | all capabilities dropped, `no-new-privileges`, user `nobody` |
| Memory / PIDs / CPUs | 4 GiB / 256 / CPUs 0-3 pinned |
| Mounts | only the `modelcage-venv` volume, read-only |

The container's settings are read back from Docker before the model is
staged; any mismatch removes it without running the model. Containers are
removed in `finally` after every run, including errors and timeouts.

The trace covers interpreter start-up, imports and deserialization, not
inference on an input.

---

## 5. Output files

```text
hf-strace/
├── models/<category>/<org>__<model>/
│   ├── pytorch_model.bin              read-only hard link to the quarantined copy
│   └── model.json                     repo, revision, SHA-256, category reason, status, log paths
├── quarantine/<sha256>.pkl
├── registry.sqlite
├── modelcage.sqlite
├── collection-report.json
└── data/
    ├── raw/<category>/<analysis_id>_logs.log     strace -f full log
    ├── raw/<category>/<analysis_id>_count.log    strace -c -f count table
    ├── observations/<analysis_id>.jsonl
    ├── progress/<analysis_id>.progress.jsonl
    ├── metadata/<analysis_id>.json
    ├── metadata.csv
    ├── frequencies/<analysis_id>.csv
    ├── features/
    │   ├── <category>.csv                        counts, one row per complete capture
    │   ├── <category>.normalized.csv
    │   ├── <category>/<analysis_id>.json         feature row
    │   └── schema.json
    ├── datasets/                                 complete-capture CSVs + quality.json
    └── training/                                 strict view + modelcage_benign_syscall_counts_<tag>.csv
```

Column layout and the training tables: [phase2-collection.md](phase2-collection.md).

---

## 6. Registry (`registry.sqlite`)

| Table | Purpose |
|---|---|
| `models` | One row per distinct SHA-256: category, family, analysis_id, status, details (model ID, architecture, provider, source, revision, checkpoint, category acceptance) |
| `hub_candidates` | Every repository examined, including rejections, with reason |
| `attempts` | Every attempt in order |

### Result statuses

| Status | Meaning | Dataset row? |
|---|---|---|
| `succeeded` | Loaded in both runs, counts and full log captured | yes |
| `failed` | Model failed to load, or a pipeline error | no (kept in metadata and raw logs) |
| `timed_out` | A run exceeded 120 s | no |
| `incomplete` | Load succeeded but counts or full log missing | no |
| `pending_review` | Category could not be confirmed; not run | no |
| `rejected` / `duplicate` / `quota_skipped` | Not downloaded | no |
| `interrupted` | Collector stopped mid-run | no |

---

## 7. Dataset quality and the training view

`data/datasets/quality.json` and `data/training/quality.json` report rows per
category, families, architectures, exclusion counts and `identical_vectors`
(runs with exactly equal counts). `data/training/` includes a run only if it
passes every check in `eligibility()` (`app/datasets.py`): succeeded, captured
with `strace_verified`, `event_source` = `strace`, containers destroyed,
SHA-256 present, category validated, benign-selection record present, profile
`modelcage-strace-881515`, one of the three categories, count log present and
consistent with metadata, first copy of each SHA-256.

Hub models carry the benign-selection record "automated: public, ungated
Hugging Face transformers model ranked by downloads; not manually reviewed for
benignness". Review the registry before training on them.

---

## 8. Troubleshooting

| Symptom | Cause and fix |
|---|---|
| `Pretrained release not found` / `differs from pinned release` | Set `MODELCAGE_PRETRAINED_HOME`, or restore the pinned `pretrained/` files |
| Dashboard says runner unavailable | Docker not reachable by your user, or run `python -m modelcage.analysis setup` |
| `failed` with a missing class or dependency | The checkpoint needs code not in the pinned environment; the outcome is recorded |
| Many `timed_out` | Large checkpoints; the 120 s limit matches the training data and changing it breaks compatibility |
| Permission denied in a workspace | Created by another user (e.g. root); use a new workspace |
| HTTP 429 | Set `HF_TOKEN` or retry later |
| `BlockingIOError` | Another collector holds the workspace lock |

---

## 9. Configuration

| Setting | Where | Value |
|---|---|---|
| `IMAGE`, `VOLUME` | `app/analysis.py` | `modelcage-strace-runner:v2`, `modelcage-venv` |
| `TIMEOUT` | `app/analysis.py` | 120 s |
| `HARDENING` | `app/analysis.py` | container limits above |
| `EXECUTION_PROFILE` | `app/policy.py` | `modelcage-strace-881515` |
| `MAX_MODEL_BYTES` | `app/policy.py` | 1 GiB |
| `MODEL_HASHING_ENABLED` | `app/policy.py` | `False` for uploads (collectors force it on) |

Changing the runner image or its libraries changes syscall profiles: bump
`IMAGE` and `EXECUTION_PROFILE`, then re-run `calibrate` and `evaluate`.

---

## 10. Limitations

- Static analysis and network analysis are not done yet (next phase).
- Detector tested on 400 models per category (internal test set: 200 benign + 200 malicious).
- Loading only; no inference-time behaviour.
- Single-file `pytorch_model.bin` from Transformers repositories only.
- One model at a time; no parallel workers.
- runc shares the host kernel (hardened, but weaker than gVisor).
- Hub models are popular and ungated, not manually reviewed.
- Only exactly identical vectors are flagged; no clustering.
