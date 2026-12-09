# Live validation

`modelcage.live_validation` runs every `integration`-marked test against real
Docker, the strace runner image and the pretrained release (`pretrained/`), and keeps an auditable
result. No sudo is needed; your user must be able to use Docker, and runsc must
be installed as a Docker runtime (classifier scoring).

Prerequisites:

```bash
cd sandbox-manager
.venv/bin/python -m modelcage.analysis setup     # runner image modelcage-strace-runner:v2 + modelcage-venv volume
```

Run (choose a **new** output folder each time; it must not exist):

```bash
.venv/bin/python -m modelcage.live_validation --output /tmp/modelcage-live-$(date +%s)
```

The output folder gets `pytest.log`, `junit.xml`, `summary.json` and the test
artifacts. `summary.json` has `validated: true` only when pytest exits 0, at
least one test ran, and every test passed. A skip, failure, missing report or
interrupted run counts as not validated. There is no fallback tracer and no
simulated capture in this suite.

Scope (from the test files):

- `tests/test_model_poc.py`: real strace capture of controlled pickles,
  both runs captured, files written, containers removed.
- `tests/test_analysis.py`: the paper classifiers reproduce the published internal
  test set, and a reference trace is scored by every default classifier.
- `tests/test_sandbox.py`, `tests/test_environment.py`: Docker isolation and
  cleanup of the generic sandbox.

These are controlled fixtures, not a broad set of real models. Results: see
`../../CLAUDE.md` section 6.
