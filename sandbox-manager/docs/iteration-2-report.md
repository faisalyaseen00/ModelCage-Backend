# ModelCage, Iteration 2

Scope of this iteration:

1. Automated dataset collection
2. Feature engineering of raw system calls
3. Training of the ML detector (One-Class SVM)
4. Testing and results of the detector

> Citation note: the labelled benchmark tables and the reference detectors used for
> text-generation and text-classification come from published prior work. Cite that
> work once in the bibliography where marked **[R1]**. Everything else here
> (collection pipeline, sandbox, feature extraction code, training and acceptance
> pipeline, risk scoring) is ModelCage's own implementation.

---

## 1. Implementation

Iteration 2 turns ModelCage from a single-model sandbox into a full **data → features →
detector → verdict** pipeline. Its job is to decide whether an untrusted machine-learning
model file (a PyTorch pickle checkpoint) behaves normally when it is loaded, or whether
loading it runs hidden code.

The idea rests on one observation. A benign checkpoint, when loaded, only reads its
own weights. Its system-call behaviour is therefore very regular. A malicious pickle
also starts a shell, opens sensitive files or connects to the network, and those
actions show up as unusual system calls. Malicious samples are rare and keep changing,
so we learn only what *normal* looks like (anomaly detection) instead of learning every
attack (signature detection).

### 1.1 Automated dataset collection

We built a collector that gathers benign behaviour from real public models with no
manual work:

1. **Discovery.** It queries the Hugging Face Hub API for public, ungated
   `transformers` models in each supported task (text-generation, text-classification,
   feature-extraction), ranked by downloads.
2. **Category validation.** It decides the model's category from the hub metadata
   (pipeline tag, `config.json` architectures, tags, library). A model whose
   architecture contradicts its tag is rejected.
3. **Deduplication before download.** It reads the checkpoint's SHA-256 from the hub's
   LFS metadata and skips the model if that hash is already in our registry. A
   per-family quota (default 20) stops one model family from dominating the dataset.
4. **Verified download.** Only `pytorch_model.bin` single-file checkpoints are fetched.
   The bytes are hashed while streaming and must match the expected hash and size.
5. **Quarantine.** The file is copied read-only into a quarantine store and named by its
   hash. The host never unpickles it.
6. **Two traced runs.** The checkpoint is loaded twice inside disposable sandbox
   containers under `strace` (section 2.2).
7. **Storage.** Raw logs, the count table, the feature row, metadata (repository,
   pinned revision, hash, category, exit code) and the outcome are stored per run, and
   the run is recorded in an SQLite registry.
8. **Dataset tables.** Per-category CSV tables and a training table
   (`modelcage_benign_syscall_counts_<category>.csv`) are rebuilt automatically. A run
   enters the training table only if its capture is verified, it uses the current
   execution profile, and it is not a duplicate.
9. **Disk-saving mode.** `--discard-checkpoints` deletes each checkpoint after tracing
   and keeps only the trace, features, hash and pinned revision. This lets collection
   continue on a machine with little free disk.

A web dashboard (`modelcage.collect_web`) shows collection progress, and the CSV tables
can be downloaded from it.

### 1.2 Feature engineering of raw system calls

Each model produces two raw artefacts:

| Artefact | strace mode | Used for |
|---|---|---|
| Count table | `strace -c -f` | How many times each syscall was called |
| Full log | `strace -f` | Order of calls and which process made them |

These are turned into one fixed-schema feature row (section 2.3): syscall counts,
syscall bigrams, and process-aware bigrams over a fixed vocabulary of 360 Linux system
calls. For the detector, each count becomes a **presence** bit and a **frequency**
value.

### 1.3 Training of the ML detector (OCSVM)

We implemented a complete training module (`python -m modelcage.classifier train`). It
does the following:

- loads benign and malicious feature tables
- extracts presence and frequency features
- runs a 225-combination hyper-parameter grid search with 5-fold cross-validation
- picks the best One-Class SVM by mean F1
- tests it on a held-out split
- saves the vectoriser, scaler and model

An acceptance step (`accept`) then decides whether the new detector may replace the
current one (section 3.6).

### 1.4 Testing and results

The detector was evaluated in four ways:

- **offline** on labelled benchmark tables
- **on-host calibration** with a known-safe checkpoint
- **live** on real Hugging Face models and on deliberately injected copies
- **automated tests**: 219 unit tests and 3 live integration tests

Results are in section 3.7.

---

## 2. Technical Implementation

### 2.1 System architecture

```text
Hugging Face Hub ──HTTPS──► Collector (host: download, hash, validate, never unpickle)
                                 │
                                 ▼
                     Quarantine (SHA-256 named, read-only)
                                 │
              ┌──────────────────┴──────────────────┐
              ▼                                     ▼
  Trace container #1 (runc)              Trace container #2 (runc)
  strace -f python loader.py             strace -c -f python loader.py
  → full syscall log                     → syscall count table
              └──────────────────┬──────────────────┘
                                 ▼
             Feature extraction (strace_features.py)
       counts + seq_<a>_<b> + proc_seq_P1:<a>_P2:<b>  → one row
                                 │
            ┌────────────────────┼─────────────────────┐
            ▼                    ▼                     ▼
   Dataset tables         Training module        Scoring container (gVisor runsc)
   (datasets.py)          (classifier.py)        vectoriser → scaler → OCSVM
                                                 → +1 benign / −1 anomaly, score
                                                         │
                                                         ▼
                                       Verdict + risk score (analysis.py, risk.py)
                                                         │
                                                         ▼
                                       Web UI (React) via scan API
```

### 2.2 Sandboxed capture

Every model load happens in a fresh Docker container built from
`modelcage-strace-runner:v2`. That image is `python:3.10.12-slim` with `strace` and a
locked Python environment (PyTorch etc.). The loader calls
`torch.load(..., weights_only=False)`, which is how an unsafe consumer would load the
file. Container hardening:

| Control | Setting |
|---|---|
| Network | `none` |
| Root filesystem | read-only |
| Capabilities | all dropped |
| Privilege escalation | `no-new-privileges` |
| User | `nobody` |
| Resources | 4 GiB memory, 256 PIDs, 4 pinned CPUs |
| Writable space | private `/tmp` tmpfs only |
| Mounts | Python environment only, read-only |
| Timeout | 120 s per run |

Before the model is copied in, the container configuration is read back from Docker and
compared with this policy. On any mismatch, the container is destroyed without running
the model. Containers are always removed in a `finally` block, so no container
survives a crash or timeout. Exit codes 124, 137 and 143 are recorded as timeouts.

The trace containers use the normal runc runtime, because the detector must see the
real kernel's system calls. The **detector itself** is also a pickle (joblib files), so
it is loaded only inside a separate **gVisor (runsc)** container, with the models and
data mounted read-only. The host never deserialises any model or classifier file.

### 2.3 Feature extraction pipeline (`app/strace_features.py`)

1. **Count parser.** Reads the `strace -c` table and returns `{syscall: calls}`. Header,
   separator and total lines, and incomplete `...>` lines, are skipped.
2. **Log parser.** Each line `PID syscall(args) = ret` (or `[pid N] ...`) becomes
   `(pid, syscall, args, return)`. Signal lines and `<... resumed>` lines are ignored.
   Arguments are truncated (512 chars) to bound memory.
3. **Process renaming.** Real PIDs differ on every run, so they are replaced by the
   order in which each process first appears: `P1`, `P2`, …. Runs then compare
   cleanly, and a child process (for example a shell spawned by the payload) becomes a
   stable feature.
4. **N-grams.**
   - syscall bigrams over the global call order: `seq_<a>_<b>`
   - process-aware bigrams: `proc_seq_P1:<a>_P2:<b>`
5. **Row builder.** Produces a dict with:
   - one column per syscall in the 360-name vocabulary (`syscalls.txt`)
   - every observed `seq_*` and `proc_seq_*` key
   - identity columns (`name`, `filename`, category)

   The schema is identical to the benchmark tables, so our rows and benchmark rows
   concatenate directly.
6. **Observation events.** The same parsed calls are converted into structured events
   (paths, flags, address families). The risk rules use these (section 3.5).

### 2.4 Dataset building (`app/datasets.py`)

- One CSV per category: `data/features/<category>.csv`, one row per traced model.
- One training table per category: `data/training/modelcage_benign_syscall_counts_<category>.csv`.
- Eligibility checks remove the following runs from training:
  - unverified captures
  - runs from an older execution profile, because changing the runner image changes
    syscall profiles
  - duplicates
  - category conflicts
- Each run's raw artefacts are published immutably: `raw/<category>/<id>_logs.log`,
  `_count.log` and `features/<category>/<id>.json`.

### 2.5 Training module (`app/classifier.py`)

| Step | Implementation |
|---|---|
| Load data | Benchmark benign table **[R1]** plus our own collected benign rows (any number of workspaces) |
| Leakage control | Rows that belong to the internal test set are removed from training by `(name, filename)` |
| Malicious set | All real malicious rows, plus injected rows sampled (seed 42) so malicious ≈ 20 % of benign |
| Features | `presence_<syscall>` (0/1) and `frequency_<syscall>` (count); optional sequence and process-sequence features |
| Vectorise | `DictVectorizer(sparse=False)` |
| Scale | `StandardScaler(with_mean=False)` on `frequency_*` columns only |
| Model | `OneClassSVM` (or `IsolationForest` for comparison) |
| Search | Full grid (225 OCSVM combinations) or quick grid (9) |
| Validation | 5-fold cross-validation, training on benign only |
| Output | `vectorizer.pkl`, `scaler.pkl`, `oneclass_svm_model.pkl`, `k_fold_results_hyperparams.csv`, `test_results.csv`, `best_hyperparams.txt`, `training.json` (sources, row counts, seed, library versions, date) |

Training reads only tables (Parquet or CSV), so it runs on the host. Its outputs are
pickles, so every later load of them (evaluation, calibration, scanning) happens inside
the runsc container.

### 2.6 Scoring, verdict and risk

`DynamicAnalyzer.scan` runs the two traces, builds the feature row, scores it with the
category's default One-Class SVM inside runsc, and then applies the verdict rules
(section 3.4) and the risk rules (section 3.5). The report holds:

- verdict and decision score
- risk score 0–100, risk level and reasons
- classifier and category
- syscall summary
- exit code

The React frontend streams progress and shows the report.

---

## 3. Algorithms and Technical Decisions

### 3.1 Why dynamic analysis

Static scanners look for dangerous imports in the pickle opcodes. Attackers can hide
these through indirection, obfuscation and unusual opcodes. Dynamic analysis observes
what loading the file actually *does*. Whatever the obfuscation, `os.system` still ends
in an `execve` of `/bin/sh`.

**Decision:** behaviour is measured at the system-call level, the lowest level that is
still independent of the programming language.

### 3.2 Why strace, and why two runs

`strace -c` gives exact per-syscall counts with low overhead. `strace -f` gives the full
ordered log, including child processes, which is needed for sequences. Running both in
one pass changes the timing and the counts, so each runs in its own fresh container.

**Decision:** two runs per model. This costs double the time but gives clean counts.

### 3.3 Feature design

| Feature | Formula | Why |
|---|---|---|
| Presence | `1 if count(s) > 0 else 0` for each of 360 syscalls | A malicious payload often adds syscalls a benign load never makes (`execve` of a child, `connect`, `socket`) |
| Frequency | `count(s)` | Captures changes in volume, for example extra file reads |
| Syscall bigram | count of `(sᵢ, sᵢ₊₁)` | Order matters: `clone → execve` is very different from `openat → read` |
| Process bigram | count of `((Pₐ, sᵢ), (P_b, sᵢ₊₁))` | Shows *which* process made the call; a new child process doing `execve` is a strong signal |

- **Fixed 360-name vocabulary.** A fixed column set keeps rows from different machines
  and different times comparable. Unknown syscalls are ignored.
- **Scaling only the frequency columns** with `StandardScaler(with_mean=False)`:
  - Raw counts range from 1 to over 20,000 (`newfstatat`). Unscaled, a handful of huge
    columns dominate the RBF distance.
  - Mean-centring would destroy the sparsity of the many zero columns and change what
    "absent" means.
  - Presence bits are already 0/1.

  We measured this directly. A detector without this scaling rejected every safe model
  on our host: about 8 extra `newfstatat` calls out of about 22,000 drove the RBF
  kernel to 0.

### 3.4 One-Class SVM

The One-Class SVM learns a boundary around the benign class only. With kernel
`k(x, x') = exp(−γ‖x − x'‖²)`, it solves

```text
min_{w, ξ, ρ}  ½‖w‖² + (1 / (ν·n)) Σ ξᵢ − ρ
subject to     ⟨w, φ(xᵢ)⟩ ≥ ρ − ξᵢ,   ξᵢ ≥ 0
```

Decision function: `f(x) = Σ αᵢ k(xᵢ, x) − ρ`. If `f(x) ≥ 0` the model is inside the
benign region (+1). If `f(x) < 0` it is an anomaly (−1). The signed value is the
**decision score** shown in the report.

- `ν` is an upper bound on the fraction of training points treated as outliers and a
  lower bound on the fraction of support vectors. A small ν gives a tight boundary.
- `γ` controls how local the RBF kernel is.

**Why a one-class model, not a binary classifier:**

- Benign models are plentiful and can be collected automatically.
- Real malicious models are rare (17 real feature-extraction samples).
- New attacks will not look like old ones.

A one-class model needs no malicious training examples. Malicious data is used only to
*choose* hyper-parameters and to *test*.

**Hyper-parameter search algorithm:**

```text
shuffle benign and malicious rows (seed 42); extract features once
for params in grid(kernel ∈ {rbf, linear, sigmoid},
                   gamma ∈ {scale, auto, 0.01, 0.1, 1},
                   nu    ∈ 15 values in [0.01, 0.5]):          # 225 combinations
    for fold k in 1..5:
        train   = benign rows outside fold k                     # one-class: benign only
        val     = first half of fold k's benign + first half of malicious
        fit vectoriser, scaler, OCSVM on train; record accuracy/precision/recall/F1/ROC-AUC on val
    score(params) = mean F1 over 5 folds
best = argmax score;  test on second half of the best fold's benign + second half of malicious
```

The malicious class is treated as the positive class, so recall means "malicious models
caught".

**Verdict rules (fail-closed):**

| Condition | Verdict |
|---|---|
| Detector not calibrated on this host | `inconclusive` |
| Score < 0 | `malicious` |
| Model failed to load and score ≥ 0 | `inconclusive` |
| Otherwise | `benign` |

**Calibration:** a known-safe checkpoint is traced and scored three times on the
deployment host. The detector is trusted only if all three scores are ≥ 0. This catches
the case where the host's environment (kernel, library versions) shifts the syscall
profile enough that every model would look anomalous.

### 3.5 Risk score (explainability layer)

The SVM score alone does not say *why* a model is suspicious. We added rule-based
evidence taken from the parsed trace:

| Rule | Trigger | Points |
|---|---|---|
| CLASSIFIER | OCSVM says anomaly | 50 + min(10, \|score\|×10) |
| CLASSIFIER | Inconclusive | 20 |
| EXEC | Any `execve` after the loader's own start | 40 |
| NET | `connect`/`sendto`/`sendmsg` to an IPv4/IPv6 address, or `listen`/`accept` | 35 |
| SECRETS | Open of `/etc/passwd`, `/etc/shadow`, `.ssh`, `.aws`, `/root/`, `/home/`, other processes' `environ`, `docker.sock` | 20 |
| WRITE | File opened for writing outside `/tmp`, `/dev`, `/proc/self` | 15 |
| PICKLE | Dangerous import found statically in the pickle (`os.system`, `subprocess`, …) | 10 |
| LOAD | Model failed to load | 5 |

Score = sum, capped at 100. Level: ≥ 70 critical, ≥ 40 high, ≥ 20 medium, else low.

The rules were tuned on our stored traces. Behaviour every benign load shows (binding an
IPv6 socket to port 0, reading its own `/proc/self/environ`) is excluded, so benign
models score 0.

### 3.6 Acceptance criteria for a new detector

A newly trained detector becomes the default only if **all** of these pass:

| Check | Threshold |
|---|---|
| Calibration on this host | known-safe checkpoint ≥ 0 in 3/3 runs |
| Internal test set accuracy | ≥ 0.95 |
| False-positive rate on each unseen benign set | ≤ 2 % |
| Recall on each malicious set (real and injected) | ≥ 0.90 |

### 3.7 Results

**(a) Our trained feature-extraction One-Class SVM**

- Training data: 1,837 benign rows, of which 15 are traces we collected on our host, and
  367 malicious rows.
- Grid: 225 combinations.
- Best parameters: `kernel = rbf, γ = 0.1, ν = 0.01`.
- Mean 5-fold F1: 0.981.

Held-out test (370 samples):

| Accuracy | Precision | Recall | F1 | ROC-AUC | TP | TN | FP | FN |
|---|---|---|---|---|---|---|---|---|
| 0.989 | 0.979 | 1.000 | 0.989 | 0.9998 | 184 | 182 | 4 | 0 |

Acceptance checks:

| Check | Result | Pass |
|---|---|---|
| Internal test set accuracy | 0.980 | ✔ |
| Unseen Hugging Face benign (2,025) false-positive rate | 0.85 % | ✔ |
| PickleBall benign false-positive rate | 0 % | ✔ |
| MALHUG real malicious recall | 0.941 | ✔ |
| MALHUG-injected recall | 1.000 | ✔ |
| PyPI-injected recall | 1.000 | ✔ |
| Calibration on our host | −0.022 | ✘ |

The detector was therefore **not accepted**, and feature-extraction scans stay
`inconclusive` instead of guessing. A leave-one-out test on our 15 local encoders showed
only 7/15 scored benign. Re-weighting the local rows or using a smoother kernel reached
11/15 at best, but recall fell below 0.90.

**Conclusion:** the detector learns the benchmark distribution well but needs more
traces from the deployment host. The target is 50+, which is limited by disk space.
This shows why the calibration gate exists: offline accuracy alone would have shipped a
detector that rejects real safe models on our machine.

**(b) Deployed detectors for text-generation and text-classification**

For these two categories ModelCage uses the reference One-Class SVMs **[R1]**
(presence + frequency, `StandardScaler(with_mean=False)`, RBF γ = 0.1, ν = 0.01),
re-evaluated inside our own sandbox and scoring pipeline.

| Category | Internal test accuracy (ours / published) | Malicious caught | False alarms on unseen benign |
|---|---|---|---|
| Text generation | **0.995** / 0.985 | 2,011 / 2,025 | 1 / 2,025 |
| Text classification | **0.980** / 0.980 | 1,989 / 2,004 | 28 / 2,004 |
| Feature extraction (reference) | 0.983 / 0.980 | 2,007 / 2,017 | 18 / 2,017 |

On-host calibration (known-safe checkpoint, 3/3 runs):

| Category | Score | Calibrated |
|---|---|---|
| Text generation | +0.211 | ✔ |
| Text classification | +0.149 | ✔ |
| Feature extraction (reference) | −1.016 | ✘ |

**(c) Live scans through the full pipeline**

| Model | Verdict | Decision score | Risk | Evidence |
|---|---|---|---|---|
| `sshleifer/tiny-gpt2` | benign | +0.121 | 0 low | none |
| tiny-gpt2 + injected `os.system("id")` | malicious | −1.349 | 100 critical | `execve("/bin/sh", ["sh","-c","id"])`, opened `/etc/passwd`, `os.system` in pickle |
| `M-FAC/bert-tiny-finetuned-sst2` | benign | +0.044 | 0 low | none |
| bert-tiny + injected payload | malicious | −1.068 | 100 critical | same as above |

The full automated pipeline (hub → download → quarantine → 2× strace → datasets) was
also run end to end on real models, for example:

| Model | Syscalls captured |
|---|---|
| `BAAI/bge-small-zh-v1.5` | 39,570 |
| `ProsusAI/finbert` | 41,174 |
| `openai-community/gpt2` | 40,808 |

All rows landed in the dataset tables and no container was left behind.

**(d) Automated tests**

- **219 unit tests pass.** They cover the strace parsers, n-grams and process renaming,
  feature rows, the container policy check (any mismatch destroys the container without
  starting the model), verdict rules, risk rules, dataset eligibility, the hub
  collector, the training code and the injection tool.
- **3 live integration tests pass.** They cover real capture, storage and cleanup,
  reproduction of the benchmark evaluation, and a real trace scored by every default
  detector.

**(e) Known limitation**

Benign checkpoints saved in PyTorch's older *legacy* (non-zip) format can be flagged.
`ProsusAI/finbert` scored −1.065. Its risk score stays at 60 (high, not critical)
because no behaviour rule fired, so the rule layer separates it from true attacks
(100). Legacy-format files load through a different code path, and that changes their
syscall profile.

---

## 4. Tools, Frameworks and Technologies

| Area | Tool / technology | Role in ModelCage |
|---|---|---|
| Language | Python 3.11/3.12 (host), Python 3.10.12 (sandbox) | Backend, collector, feature extraction, training |
| Containers | Docker Engine + Docker SDK | Disposable, policy-checked sandbox containers |
| Sandbox runtime (tracing) | runc | Runs model loads so real kernel syscalls are observed |
| Sandbox runtime (scoring) | gVisor `runsc` | User-space kernel isolation for loading classifier pickles |
| Syscall tracing | strace (`-f`, `-c -f`) | Raw behaviour capture |
| Base image | `python:3.10.12-slim` + locked environment | Reproducible runner (`modelcage-strace-runner:v2`) |
| Model loading | PyTorch `torch.load(weights_only=False)` | Loads the untrusted checkpoint inside the sandbox |
| Data source | Hugging Face Hub REST API (HTTPS, `urllib`) | Model discovery, metadata, LFS hashes, downloads |
| Machine learning | scikit-learn 1.7.1 | `OneClassSVM`, `IsolationForest`, `DictVectorizer`, `StandardScaler`, `ParameterGrid`, metrics |
| Numerics / data | NumPy 2.2.6, pandas 2.3.3, PyArrow | Feature tables (CSV, Parquet), cross-validation |
| Model persistence | joblib 1.5.2 | Saving the vectoriser, scaler and SVM (loaded only in runsc) |
| Storage | SQLite, JSON, CSV | Hash registry, run metadata, dataset and training tables |
| Integrity | SHA-256 (`hashlib`) | Quarantine naming, deduplication, download verification |
| Static check | `pickletools` (opcode reading, no execution) | Detects dangerous imports for the PICKLE rule and the demo injector |
| Testing | pytest (unit + `integration` marker) | 219 unit tests, 3 live tests |
| Frontend | React, TypeScript, Vite, Node.js | Scan page, live progress stream, report page, accuracy panel |
| Dashboards | Python `http.server` web UIs | Collection dashboard and CSV download |
| OS | Linux (Ubuntu, kernel 6.8) | Host for Docker, runc and gVisor |
