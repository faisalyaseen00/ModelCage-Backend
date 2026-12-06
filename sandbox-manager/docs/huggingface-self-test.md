# Testing the Hugging Face pipeline yourself

Run every command from `sandbox-manager/` as your normal user (Docker group;
no sudo). Use a fresh workspace: `hf-data/` was created by root in old runs.

## 0. Prerequisites (once)

```bash
.venv/bin/pip install -e .
.venv/bin/python -m modelcage.analysis setup
```

## 1. See what would be picked (no download)

```bash
.venv/bin/python -m modelcage.hub --workspace hf-test --dry-run --category text_classification --scan-limit 10
```

Each line shows `would_download` with the size and the metadata that justified
the category, or `rejected` with the reason (wrong library, wrong pipeline tag,
no `pytorch_model.bin`, too large, gated…). Nothing is written.

## 2. Check that capture works

```bash
.venv/bin/python -m modelcage.live_validation --output /tmp/modelcage-live-$(date +%s)
```

It must report `validated: true` ([live-validation.md](live-validation.md)).

## 3. Collect one real model

```bash
.venv/bin/python -m modelcage.hub --workspace hf-test --category text_classification --per-category 1
```

This validates the category, checks the registry by SHA-256, downloads
`pytorch_model.bin`, verifies its hash, runs it twice under strace (full log,
then counts) in fresh offline runc containers, stores the results and removes
the containers. The result should show `"status": "succeeded"` and a `model_folder`.

## 4. Inspect what was stored

```text
hf-test/
  models/text_classification/<org>__<model>/
    pytorch_model.bin        downloaded checkpoint (read-only, same bytes as quarantine)
    model.json               repo, revision, SHA-256, category reason, status, analysis_id, log paths
  quarantine/<sha256>.pkl    the quarantined original
  data/raw/text_classification/<analysis_id>_logs.log    strace -f full log
  data/raw/text_classification/<analysis_id>_count.log   strace -c -f count table
  data/features/text_classification/<analysis_id>.json   feature row
  data/features/text_classification.csv                  one row per model (syscall counts)
  data/metadata.csv                                      execution and identity metadata
  registry.sqlite                                        models / attempts / hub_candidates
  collection-report.json                                 this run's results
```

```bash
cat hf-test/models/text_classification/*/model.json
head -c 600 hf-test/data/features/text_classification.csv
sqlite3 hf-test/registry.sqlite 'SELECT repo_id, status, reason FROM hub_candidates'
```

## 5. Check deduplication

Run step 3 again. The first model is skipped without re-downloading (its
revision is recorded) and the next suitable model is collected
(`--per-category` counts new successes per run). A different repository with
identical bytes is reported as `duplicate` before download.

The models folder holds untrusted checkpoints. Never `torch.load` them on the
host; only the runner container loads them.
