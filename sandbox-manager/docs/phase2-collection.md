# Backend collection and dataset formats

## Upload workflow

1. Upload a `.pkl`, `.pickle`, `.bin`, `.pt` or `.pth` file (≤ 1 GiB) at
   http://127.0.0.1:8080 (`.venv/bin/python -m modelcage.web`). No sudo.
2. The file is quarantined (SHA-256 only when hashing is enabled; it is
   currently paused for uploads) and its bytes are verified.
3. The category is identified symbolically ([category-identification.md](category-identification.md)).
4. the reference `inference.py` loads the model twice in fresh hardened runc
   containers: `strace -f` (full log), then `strace -c -f` (counts). 120 s each.
5. Logs, the feature row, observations and metadata are published; the
   CSVs are rebuilt automatically. No download step is needed.

## Files

Relative to the database's parent folder (normally `sandbox-manager/`):

```text
data/
  raw/<category>/<analysis_id>_logs.log
  raw/<category>/<analysis_id>_count.log
  metadata/<analysis_id>.json
  metadata.csv
  frequencies/<analysis_id>.csv
  features/
    text_generation.csv, text_classification.csv, feature_extraction.csv
    <category>.normalized.csv
    <category>/<analysis_id>.json
    schema.json
  datasets/        complete-capture CSVs, metadata.csv, schema.json, quality.json
  training/        strict view of the same + modelcage_benign_syscall_counts_<tag>.csv
```

### Category CSV (`features/<category>.csv`)

One row per complete capture (also measurements where loading failed but
capture was complete; see `metadata.csv` for status). Columns: `Model`,
`Category`, `Family`, then `read`, `write`, `openat`, `execve`, `connect`, then
the rest of the 360-name syscall vocabulary, then `analysis_id`.

```csv
Model,Category,Family,read,write,openat,execve,connect,...,analysis_id
model-01.pkl,text_generation,Unknown,115,5,40,1,0,...,9c1e…
```

- Values are the `calls` column of the `strace -c -f` table; absent syscalls are 0.
- Syscalls outside the vocabulary stay in the raw log and are listed in
  metadata (`trace_summary.unknown_syscalls`); the pretrained classifiers ignore them.
- `<category>.normalized.csv` divides each row by its total.
- `Model`, `Category`, `Family`, `analysis_id` are identifiers, not features.

### feature row (`features/<category>/<analysis_id>.json`)

Format `modelcage-strace-row-v1`: raw counts plus `seq_<a>_<b>` (syscall 2-grams)
and `proc_seq_P1:<a>_P2:<b>` (process-aware 2-grams) from the full log. Keys
match the pretrained release's tables. See [pretrained-classifiers.md](pretrained-classifiers.md).

### Training tables

`training/modelcage_benign_syscall_counts_<tag>.csv` (`<tag>` = `text-generation`,
`text-classification`, `feature-extraction`) uses the pretrained release's `classifier/data`
layout: `name`, `filename`, every vocabulary syscall, every `seq_*`/`proc_seq_*`
column seen in that category, `analysis_id`. Only rows that pass the strict
training checks are included.

## Eligibility

`metadata.csv` has one row per run with `dataset_eligible`,
`feature_row_included` and `exclusion_reasons`. Reasons (`app/datasets.py`):
`execution_not_successful`, `capture_incomplete`, `not_strace_capture`,
`cleanup_incomplete`, `hashing_paused_or_missing`, `category_not_validated`,
`benign_not_reviewed`, `unsupported_profile`, `unsupported_category`,
`raw_events_missing`, `invalid_raw_events`, `event_count_mismatch`,
`duplicate_sha256`, `duplicate_category_conflict`.

- `features/` and `datasets/` hold complete measurements (hashing, review and
  success are not required there).
- `training/` requires every check, so it is empty for manual uploads while
  hashing is paused.
- Runs from the old gVisor profile are excluded as `unsupported_profile`.

CSVs are rebuilt under a lock and replaced atomically, so rebuilds never
duplicate rows. Rebuild without running models:

```bash
.venv/bin/python -m modelcage.datasets --data data
```

Use the same OS user that captured the traces.

## Reviewed local manifest

For local files, a JSON array:

```json
[
  {
    "model_id": "your-model-id",
    "path": "models/your-model.bin",
    "category": "text_generation",
    "family": "documented-family",
    "architecture": "documented-architecture",
    "source": "provenance reference",
    "benign_review": "reviewer/date and reason",
    "category_evidence": {"task": "text_generation", "reference": "model card/config", "reviewed_by": "reviewer"}
  }
]
```

`category` and `category_evidence.task` may be omitted when the artifact or its
`metadata` config identifies the category. Paths are relative to the manifest.

```bash
.venv/bin/python -m modelcage.collection reviewed-models.json --workspace collection-local --family-limit 20
```

This collector always hashes, skips registered SHA-256 values, applies family
quotas, continues after failures and needs `--retry-failed` to rerun failures.

## Hugging Face collection

`.venv/bin/python -m modelcage.hub --workspace hf-strace --per-category 5` builds the
same datasets from Hugging Face. Full guide: [automated-dataset-pipeline.md](automated-dataset-pipeline.md).

## Tests

Unit tests use synthetic strace output (`tests/strace_fixtures.py`) and cover
counts, normalization, rebuilds, eligibility, dedup, quotas, category routing
and HTTP uploads; they are not live evidence. Live tests: [live-validation.md](live-validation.md).
Results: `../../CLAUDE.md` section 6.
