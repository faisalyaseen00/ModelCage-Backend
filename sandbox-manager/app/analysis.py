"""ModelCage dynamic analysis: strace capture in a disposable container, and classifier scoring.

This is ModelCage's only capture path. Each trace run gets its own container,
always destroyed. It uses runc because the pretrained classifiers and datasets were
built from strace traces on a normal kernel; runc shares the host kernel, so the
container is hardened instead (no network, read-only root, no capabilities,
no-new-privileges, nobody user, memory and PID limits).

Classifier pickles (the 1,000+ pretrained research models and ModelCage's own) are
loaded only inside a separate disposable runsc container, never on the host.

The pretrained research release (DynaHug, MIT licence: see THIRD_PARTY_LICENSE) is
read from ``MODELCAGE_PRETRAINED_HOME`` (default: the ``DynaHug-main`` download next
to this repository). Its code must match the pinned hashes below; its
``classifier/models`` and ``classifier/data`` folders are used as they are.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
from uuid import uuid4

from .docker_runtime import DockerRuntime
from .model_runner import MODEL_SUFFIXES
from .policy import MAX_MODEL_BYTES
from .quarantine import QuarantineStore
from . import risk, strace_features

ROOT = Path(__file__).resolve().parents[1]
# DYNAHUG_HOME is still read so older shell setups keep working.
# Default: the trimmed copy inside this repo (pretrained/: pinned code, the 95 live-usable
# final classifiers, and the data tables evaluate/train read). Falls back to the full download.
UPSTREAM = Path(os.environ.get('MODELCAGE_PRETRAINED_HOME') or os.environ.get('DYNAHUG_HOME')
                or next((p for p in (ROOT / 'pretrained', ROOT.parent.parent / 'DynaHug-main') if p.is_dir()),
                        ROOT / 'pretrained')).resolve()
# Pinned release 8815158 of the pretrained research code. Anything else is refused.
COMMIT = '881515851129227b253abe6e4a65242501b4458f'
PINNED = {
    'src/inference.py': 'd43d0a6e028d365100bb8b493641ee68f996add6ca49925bd589a2d41dfa8565',
    'utils/utils.py': '5eba6120ecaf6d714d3da9ced88b8de4888946146a6d2ec131eb1db2ed180a00',
    'pyproject.toml': '4c3649dee1e529a722ab99f5df3896382709d00ab317e2bbaf3f02ea05d0a3ea',
    'uv.lock': 'd76a4fc23501a0c5537e2cd475d994ddb92712c68a181330fa13313cc72b9985',
    'requirements.txt': '7eacb6a5c9f05590134483fa020b2df826a9d05db4946993d641bee84aff0670',
    '.python-version': '7a41a41354ab8049091ef1a00253ca00567f5a1d3f9aef5502c0b4b5ce9ae707',
    'classifier/syscalls.txt': 'ffec4153198c516295c81b17231123749ab7bb6c440b850d0ee33820a1e82e1c',
}
# The volume keeps its original name: Docker cannot rename a volume, and copying
# the 7.6 GB locked environment would change nothing inside it.
IMAGE, VOLUME = 'modelcage-strace-runner:v2', 'dynahug-venv'
APP, PYTHON = '/usr/src/app', '/usr/src/app/.venv/bin/python'
TIMEOUT = 120  # seconds, as in the reference analysis.py
TAGS = {'text_generation': 'text-generation', 'text_classification': 'text-classification',
        'feature_extraction': 'feature-extraction'}
# The paper's default classifier per category (README "Models from the Paper").
DEFAULT_MODELS = {
    'text_generation': 'text-generation/2000_benign_data_presence_frequency_new_logs_std_scaler_nomean_best/OneClassSVM/params-gamma_0.1_kernel_rbf_nu_0.01',
    'text_classification': 'text-classification/2000_benign_data_presence_frequency_new_logs_std_scaler_nomean_best/OneClassSVM/params-gamma_0.1_kernel_rbf_nu_0.01',
    'feature_extraction': 'feature-extraction/2000_benign_data_presence_frequency_best/OneClassSVM/params-gamma_0.1_kernel_rbf_nu_0.01',
}
MODELS = {category: f'pretrained:{path}' for category, path in DEFAULT_MODELS.items()}
# Ids saved before the rename used this prefix; they are still accepted.
LEGACY_SOURCES = {'dynahug': 'pretrained'}
MODEL_FILES = ('vectorizer.pkl', 'scaler.pkl', 'oneclass_svm_model.pkl')
# Inside the classifier container. IMAGE_DIR is baked into the frozen v2 runner
# image; renaming it would need a rebuild, which can change syscall profiles.
IMAGE_DIR = '/opt/dynahug'
MOUNTS = {'pretrained': IMAGE_DIR + '/models', 'modelcage': '/opt/modelcage/models'}
DATA_MOUNT = IMAGE_DIR + '/data'
# Reference svm.py setup_eval_dataset: (file, row limit, label). 'internal' rows are
# benign when listed in the matching benign-only file, else malicious.
EVAL_SETS = {
    'text-generation': [
        ('Internal test set', 'DynaHug_internal_test_set_text-generation.csv', None, 'internal'),
        ('HF benign test (2025)', 'new_2025_test_set_benign_syscall_counts_text-generation.parquet', None, 'benign'),
        ('MALHUG real', 'new_malicious_syscall_counts_text-generation.parquet', None, 'malicious'),
        ('MALHUG injected', 'new_MALHUG_injected_malicious_syscall_counts_text-generation.parquet', 1000, 'malicious'),
        ('PyPI injected', 'new_pypi_injected_malicious_syscall_counts_text-generation.parquet', None, 'malicious'),
        ('PickleBall malicious', 'new_pklball_mal_malicious_syscall_counts_text-generation.csv', None, 'malicious'),
        ('HF wild malicious', 'new_HF_wild_mal_text-generation.csv', None, 'malicious')],
    'text-classification': [
        ('Internal test set', 'DynaHug_internal_test_set_text-classification.csv', None, 'internal'),
        ('HF benign test (2025)', 'new_2025_test_set_benign_syscall_counts_text-classification.parquet', 2004, 'benign'),
        ('MALHUG real', 'new_MALHUG_tc_malicious_syscall_counts_text-classification.parquet', None, 'malicious'),
        ('MALHUG injected', 'new_MALHUG_injected_malicious_syscall_counts_text-classification.parquet', 1000, 'malicious'),
        ('PyPI injected', 'new_pypi_injected_malicious_syscall_counts_text-classification.parquet', 1000, 'malicious'),
        ('PickleBall malicious', 'new_pklball_malicious_syscall_counts_text-classification.parquet', None, 'malicious')],
    'feature-extraction': [
        ('Internal test set', 'DynaHug_internal_test_set_feature-extraction.csv', None, 'internal'),
        ('HF benign test (2025)', '2025_Benign_test_set_benign_syscall_counts_feature-extraction.parquet', 2001, 'benign'),
        ('PickleBall benign', '16_Pickleball_ben_benign_syscall_counts_feature-extraction.parquet', None, 'benign'),
        ('MALHUG real', '17_MALHUG_malicious_syscall_counts_feature-extraction.parquet', None, 'malicious'),
        ('MALHUG injected', '1000_MALHUG_injected_malicious_syscall_counts_feature-extraction.parquet', 1000, 'malicious'),
        ('PyPI injected', '1000_PyPI_injected_malicious_syscall_counts_feature-extraction.parquet', 1000, 'malicious')],
    'all': [('Internal test set', 'DynaHug_internal_test_set_all.csv', None, 'internal')],
}
# Traces were collected on 4 vCPUs; thread counts are part of the feature vector.
HARDENING = dict(network_mode='none', read_only=True, cap_drop=['ALL'], privileged=False,
                 security_opt=['no-new-privileges'], mem_limit=4 * 1024**3, pids_limit=256,
                 user='65534:65534', tmpfs={'/tmp': 'rw,size=1200m,mode=1777'},
                 environment={'HOME': '/tmp'})
# Debian 12's loader probes nine more directories per library path on AVX-512 CPUs,
# as the reference machine did. Elsewhere, request nine real (failing) probes.
HWCAPS = ':'.join(['x86-64-v4', *(f'avx512-{i}' for i in range(1, 9))])

# Reference SyscallAnomalyDetector.extract_features + predict. Every key type is
# built; DictVectorizer.transform keeps only the features the model was fit on.
CLASSIFY = '''
import json, sys, joblib
rows = json.load(open(sys.argv[1])); out = {}
vocab = [l.strip() for l in open("IMAGE_DIR/syscalls.txt") if l.strip()]
for ident, d in json.loads(sys.argv[2]).items():
    try:
        v, s, m = (joblib.load(d + "/" + n) for n in ("vectorizer.pkl", "scaler.pkl", "oneclass_svm_model.pkl"))
        row = rows[ident]; features = {}
        for n in vocab:
            c = row.get(n, 0)
            features["presence_" + n] = 1 if c > 0 else 0
            features["frequency_" + n] = c
        for k, c in row.items():
            if k.startswith(("seq_", "proc_seq_")):
                features["presence_" + k] = 1 if c > 0 else 0
                features["frequency_" + k] = c
        X = v.transform([features])
        f = [i for i, n in enumerate(v.get_feature_names_out()) if n.startswith("frequency_")]
        if f:
            X[:, f] = s.transform(X[:, f])
        out[ident] = {"prediction": int(m.predict(X)[0]), "score": float(m.decision_function(X)[0]),
                      "features": len(v.get_feature_names_out())}
    except Exception as e:
        out[ident] = {"error": type(e).__name__ + ": " + str(e)[:300]}
print("RESULT " + json.dumps(out))
'''.replace('IMAGE_DIR', IMAGE_DIR)
# Reference evaluate(): score the research release's own feature tables with a classifier, inside runsc.
EVALUATE = '''
import json, sys, joblib, numpy as np, pandas as pd
model_dir, tag, sets = sys.argv[1], sys.argv[2], json.loads(sys.argv[3])
vocab = [l.strip() for l in open("IMAGE_DIR/syscalls.txt") if l.strip()]
v, s, m = (joblib.load(model_dir + "/" + n) for n in ("vectorizer.pkl", "scaler.pkl", "oneclass_svm_model.pkl"))
names = list(v.get_feature_names_out()); f = [i for i, n in enumerate(names) if n.startswith("frequency_")]
def read(name, limit):
    path = "IMAGE_DIR/data/" + name
    data = pd.read_parquet(path) if name.endswith(".parquet") else pd.read_csv(path)
    return data.head(limit) if limit else data
def score(data):
    rows = []
    for _, row in data.iterrows():
        d = {}
        for n in vocab:
            c = row[n] if n in row and pd.notna(row[n]) else 0
            d["presence_" + n] = 1 if c > 0 else 0; d["frequency_" + n] = c
        for k in row.index:
            if k.startswith(("seq_", "proc_seq_")) and pd.notna(row[k]):
                d["presence_" + k] = 1 if row[k] > 0 else 0; d["frequency_" + k] = row[k]
        rows.append(d)
    X = v.transform(rows)
    if f: X[:, f] = s.transform(X[:, f])
    return m.predict(X), m.decision_function(X)
out = []
for label, name, limit, kind in sets:
    try:
        data = read(name, limit)
        pred, scores = score(data)
        if kind == "internal":
            ben = read(name.replace("_test_set_", "_benign_test_set_"), None)
            keys = set(zip(ben["name"], ben.get("filename", ben["name"])))
            truth = np.array([1 if k in keys else -1 for k in zip(data["name"], data.get("filename", data["name"]))])
        else:
            truth = np.full(len(data), 1 if kind == "benign" else -1)
        tp = int(((pred == -1) & (truth == -1)).sum()); tn = int(((pred == 1) & (truth == 1)).sum())
        fp = int(((pred == -1) & (truth == 1)).sum()); fn = int(((pred == 1) & (truth == -1)).sum())
        pr = tp / (tp + fp) if tp + fp else 0; rc = tp / (tp + fn) if tp + fn else 0
        out.append(dict(dataset=label, file=name, kind=kind, samples=len(data), flagged=int((pred == -1).sum()),
                        tp=tp, tn=tn, fp=fp, fn=fn, accuracy=(tp + tn) / len(data) if len(data) else 0,
                        precision=pr, recall=rc, f1=2 * pr * rc / (pr + rc) if pr + rc else 0))
    except Exception as e:
        out.append(dict(dataset=label, file=name, error=type(e).__name__ + ": " + str(e)[:200]))
print("RESULT " + json.dumps(out))
'''.replace('IMAGE_DIR', IMAGE_DIR)
REFERENCE = '''
import torch, io, sys
torch.manual_seed(0)
d = {f"h.{i}.{n}": torch.randn(*s) for i in range(12) for n, s in
     {"ln.weight": (768,), "ln.bias": (768,), "bias": (1, 1, 1024, 1024), "attn.weight": (768, 2304), "attn.bias": (2304,),
      "proj.weight": (768, 768), "proj.bias": (768,), "ln_2.weight": (768,), "fc.weight": (768, 3072), "mlp.weight": (3072, 768)}.items()}
torch.save(d, sys.argv[1])
'''


class AnalysisError(RuntimeError):
    pass


parse_counts = strace_features.parse_counts


def normalize_id(ident):
    """Map a pre-rename id ('dynahug:<path>') to its current form."""
    source, sep, path = ident.partition(':')
    return f'{LEGACY_SOURCES.get(source, source)}{sep}{path}'


def describe(ident):
    """Parse a classifier id ('pretrained:<path>' or 'modelcage:<path>') into its settings."""
    ident = normalize_id(ident)
    source, _, path = ident.partition(':')
    parts = path.split('/')
    data = parts[1] if len(parts) > 1 else ''
    clf = next((p for p in parts if p in ('OneClassSVM', 'SGDOneClassSVM', 'IsolationForest')), 'OneClassSVM')
    ngram = re.search(r'_(\d)gram', data)
    # Opcode (static/hybrid) features come from a static pickle pass this runner does not do.
    static = bool(re.search(r'hybrid|static|gen_presence|gen_frequency', data))
    return dict(id=ident, source=source, tag=parts[0], data=data, classifier=clf,
                params=next((p[len('params-'):] for p in parts if p.startswith('params-')), ''),
                fold=next((p for p in parts if p.startswith('fold_')), None),
                ngram=int(ngram[1]) if ngram else 2, usable=not static,
                reason='needs pickle-opcode features (hybrid/static model)' if static else None)


def verdict(category, score, exit_code, calibrated):
    if not calibrated:
        return 'inconclusive', f'the {category} classifier does not score a known-safe model as benign on this host'
    if score < 0:
        failed = '; the model also failed to load, so it may simply be broken' if exit_code else ''
        return 'malicious', 'syscall profile is anomalous to the classifier' + failed
    if exit_code != 0:
        return 'inconclusive', 'the model did not load successfully'
    return 'benign', 'syscall profile matches the benign training data'


def check_upstream(root=UPSTREAM):
    """Pretrained release code must be the pinned version; models/data are used as they are."""
    if not root.is_dir():
        raise AnalysisError(f'Pretrained release not found at {root}. '
                            'Set MODELCAGE_PRETRAINED_HOME to the DynaHug-main folder.')
    for name, digest in PINNED.items():
        path = root / name
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise AnalysisError(f'{path} differs from pinned release {COMMIT[:7]}')
    return root


class DynamicAnalyzer:
    def __init__(self, runtime=None, workspace=ROOT / 'data' / 'scans', quarantine=ROOT / 'quarantine',
                 upstream=UPSTREAM, own_models=ROOT / 'data' / 'classifier' / 'models'):
        self._runtime = runtime
        self.workspace = Path(workspace)
        self.quarantine = QuarantineStore(quarantine, hashing_enabled=True)
        self.upstream = Path(upstream)
        self.own_models = Path(own_models)

    @property
    def runtime(self):
        if self._runtime is None:
            self._runtime = DockerRuntime()
        return self._runtime

    # ── catalogue ────────────────────────────────────────────────────────────
    def roots(self):
        return {'pretrained': self.upstream / 'classifier' / 'models', 'modelcage': self.own_models}

    def catalog(self, category=None, include_folds=False):
        """Every classifier folder with all three files: pretrained and ModelCage-trained."""
        items = []
        for source, root in self.roots().items():
            if not root.is_dir():
                continue
            for model in sorted(root.rglob('oneclass_svm_model.pkl')):
                folder = model.parent
                if not all((folder / name).is_file() for name in MODEL_FILES):
                    continue
                item = describe(f'{source}:{folder.relative_to(root).as_posix()}')
                if item['fold'] and not include_folds:
                    continue
                if category and item['tag'] != TAGS.get(category, category):
                    continue
                items.append(item)
        return items

    def resolve(self, ident):
        source, _, path = normalize_id(ident).partition(':')
        roots = self.roots()
        if source not in roots or not path or '..' in path.split('/') or path.startswith('/'):
            raise AnalysisError(f'Unknown classifier {ident!r}')
        folder = roots[source] / path
        if not all((folder / name).is_file() for name in MODEL_FILES):
            raise AnalysisError(f'Classifier {ident!r} is missing {", ".join(MODEL_FILES)}')
        return f'{MOUNTS[source]}/{path}'

    def default_model(self, category):
        """ModelCage's own trained One-Class SVM when present, else the pretrained paper model.

        Every default is a One-Class SVM; a current.json naming another type is ignored.
        """
        try:
            current = json.loads((self.own_models / TAGS[category] / 'current.json').read_text())['id']
            self.resolve(current)
            if describe(current)['classifier'] != 'OneClassSVM':
                return MODELS[category]
            return current
        except (OSError, ValueError, KeyError, AnalysisError):
            return MODELS[category]

    # ── containers ───────────────────────────────────────────────────────────
    def _binds(self, runtime):
        binds = {VOLUME: {'bind': APP + '/.venv', 'mode': 'ro'}}
        if runtime == 'runsc':
            binds.update({str(root): {'bind': MOUNTS[source], 'mode': 'ro'}
                          for source, root in self.roots().items() if root.is_dir()})
            data = self.upstream / 'classifier' / 'data'
            if data.is_dir():
                binds[str(data)] = {'bind': DATA_MOUNT, 'mode': 'ro'}
        return binds

    def _sandbox(self, runtime, files, action):
        extra = {'cpuset_cpus': '0-3'} if runtime == 'runc' else {}
        binds = self._binds(runtime)
        box = self.runtime.create_container(IMAGE, ['sleep', 'infinity'], runtime=runtime, volumes=binds,
                                            **HARDENING, **extra)['Id']
        try:
            host = self.runtime.inspect(box)['HostConfig']
            expected = sorted(f"{source}:{target['bind']}:ro" for source, target in binds.items())
            if (host.get('Runtime') != runtime or host.get('NetworkMode') != 'none' or not host.get('ReadonlyRootfs')
                    or host.get('CapDrop') != ['ALL'] or host.get('CapAdd') or host.get('Privileged')
                    or 'no-new-privileges' not in (host.get('SecurityOpt') or [])
                    or sorted(host.get('Binds') or []) != expected):
                raise AnalysisError('Sandbox failed policy verification; model not executed')
            self.runtime.start_container(box)
            self.runtime.stage_files(box, files)
            return action(box)
        finally:
            self.runtime.remove_container(box)

    def trace(self, payload, suffix='.bin', *, count=True):
        """One trace run in its own container: (exit code, strace output)."""
        path = f'modelcage/{uuid4()}/model{suffix}'
        avx512 = ' avx512f ' in Path('/proc/cpuinfo').read_text()
        python = PYTHON if avx512 else (f'/lib64/ld-linux-x86-64.so.2 --glibc-hwcaps-prepend {HWCAPS} '
                                        f'--argv0 {PYTHON} {PYTHON}')
        command = (("" if avx512 else "export MODELCAGE_LDSO=1; ") +
                   f"timeout --preserve-status --signal=TERM --kill-after=5 {TIMEOUT}s strace {'-c ' if count else ''}-f "
                   f"-o /tmp/strace.log {python} inference.py --repo_name modelcage/model --pkl_file /tmp/{path} "
                   "--online_mode false --clean_mode true 2>&1 | head -c 65536")

        def run(box):
            result = self.runtime._exec_once(box, ['bash', '-o', 'pipefail', '-c', command], timeout=TIMEOUT + 30)
            log = self.runtime._exec_once(box, ['head', '-c', '33554432', '/tmp/strace.log'], timeout=30)
            return result.exit_code, log.output if log.exit_code == 0 else '', result.output
        code, log, self.last_output = self._sandbox('runc', {path: payload}, run)
        return code, log

    def trace_pair(self, payload, suffix='.bin', progress=None):
        """Reference order: full log (sequences, evidence), then counts. Two fresh containers."""
        say = progress or (lambda *a, **k: None)
        say('tracing_log', 'Run 1/2: strace -f full log in a new container')
        log_code, log = self.trace(payload, suffix, count=False)
        say('tracing_counts', 'Run 2/2: strace -c -f syscall counts in a new container')
        code, summary = self.trace(payload, suffix)
        return dict(exit_code=code, log_exit_code=log_code, log=log, count_log=summary,
                    output=getattr(self, 'last_output', ''))

    def classify(self, row, models):
        """Score one feature row with each classifier id, inside runsc."""
        if isinstance(models, str):
            models = [models]
        paths = {ident: self.resolve(ident) for ident in models}

        def run(box):
            result = self.runtime._exec_once(
                box, [PYTHON, '-B', '/tmp/modelcage/c.py', '/tmp/modelcage/rows.json', json.dumps(paths)], timeout=300)
            match = re.search(r'^RESULT (.*)$', result.output, re.M)
            if result.exit_code or not match:
                raise AnalysisError('Classifier container failed: ' + result.output[-500:])
            return json.loads(match[1])
        rows = {ident: row for ident in models}
        return self._sandbox('runsc', {'modelcage/c.py': CLASSIFY.encode(),
                                       'modelcage/rows.json': json.dumps(rows).encode()}, run)

    def evaluate(self, model, sets=None):
        """Reproduce the published evaluation for one classifier on the release's own data tables."""
        info = describe(model)
        if not info['usable']:
            raise AnalysisError(f"{model} {info['reason']}")
        sets = sets if sets is not None else EVAL_SETS.get(info['tag'], [])
        data = self.upstream / 'classifier' / 'data'
        sets = [item for item in sets if (data / item[1]).is_file()]
        if not sets:
            raise AnalysisError(f'No evaluation tables for {info["tag"]} in {data}')
        path = self.resolve(model)

        def run(box):
            result = self.runtime._exec_once(box, [PYTHON, '-B', '/tmp/modelcage/e.py', path, info['tag'],
                                                   json.dumps(sets)], timeout=1800)
            match = re.search(r'^RESULT (.*)$', result.output, re.M)
            if result.exit_code or not match:
                raise AnalysisError('Evaluation container failed: ' + result.output[-500:])
            return json.loads(match[1])
        results = self._sandbox('runsc', {'modelcage/e.py': EVALUATE.encode()}, run)
        published = None
        if info['source'] == 'pretrained':
            try:
                import csv
                with open(self.upstream / 'classifier' / 'models' / model.partition(':')[2] / 'test_results.csv') as stream:
                    published = {k: float(v) for k, v in next(csv.DictReader(stream)).items() if v not in ('', None)}
            except (OSError, StopIteration, ValueError):
                published = None
        return dict(model=model, results=results, published_test_results=published)

    # ── calibration ──────────────────────────────────────────────────────────
    def calibration(self):
        try:
            report = json.loads((self.workspace / 'calibration.json').read_text())
        except (OSError, ValueError):
            return {}
        # Files written before the rename use 'dynahug:' ids.
        report['scores'] = {normalize_id(k): v for k, v in report.get('scores', {}).items()}
        report['calibrated_models'] = [normalize_id(k) for k in report.get('calibrated_models', [])]
        return report

    def calibrated(self, model=None):
        report = self.calibration()
        if model is None:
            return report.get('calibrated', [])
        return normalize_id(model) in report.get('calibrated_models', [])

    def calibrate(self, runs=3, models=None):
        """A classifier is trusted only if a known-safe checkpoint scores benign every time."""
        models = models or sorted({self.default_model(c) for c in TAGS} | set(MODELS.values()))
        client = self.runtime.client
        self.workspace.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory() as folder:
            os.chmod(folder, 0o777)
            client.containers.run(IMAGE, [PYTHON, '-c', REFERENCE, '/ref/model.bin'], remove=True, network_mode='none',
                                  user=f'{os.getuid()}:{os.getgid()}', environment={'HOME': '/tmp'},
                                  volumes={VOLUME: {'bind': APP + '/.venv', 'mode': 'ro'},
                                           folder: {'bind': '/ref', 'mode': 'rw'}})
            payload = (Path(folder) / 'model.bin').read_bytes()
        scores = {k: [] for k in models}
        for _ in range(runs):
            run = self.trace_pair(payload)
            counts = parse_counts(run['count_log'])
            if run['exit_code'] or not counts:
                raise AnalysisError(f"Reference model failed to load (exit {run['exit_code']})")
            row = strace_features.feature_row(counts, strace_features.parse_log(run['log']))
            for name, value in self.classify(row, models).items():
                scores[name].append(value.get('score', float('-inf')))
        # Merge with earlier results so calibrating one classifier keeps the others.
        scores = {**self.calibration().get('scores', {}), **scores}
        good = [k for k, v in scores.items() if v and min(v) >= 0]
        report = dict(commit=COMMIT, scores=scores, calibrated_models=good,
                      calibrated=[c for c in TAGS if MODELS[c] in good or self.default_model(c) in good])
        (self.workspace / 'calibration.json').write_text(json.dumps(report, indent=2) + '\n')
        return report

    # ── one-off scan ─────────────────────────────────────────────────────────
    def scan(self, path, category, model=None, progress=None):
        if category not in TAGS:
            raise AnalysisError(f"Category must be one of: {', '.join(TAGS)}")
        source = Path(path)
        if source.suffix.lower() not in MODEL_SUFFIXES:
            raise AnalysisError('Unsupported model file type')
        if source.stat().st_size > MAX_MODEL_BYTES:
            raise AnalysisError('Model exceeds the size limit')
        model = model or self.default_model(category)
        info = describe(model)
        if not info['usable']:
            raise AnalysisError(f"{model} {info['reason']}")
        stored = self.quarantine.quarantine(source)
        payload = stored.read_verified_bytes()
        run = self.trace_pair(payload, source.suffix.lower(), progress)
        counts = parse_counts(run['count_log'])
        calls = strace_features.parse_log(run['log'])
        scan_id = str(uuid4())
        report = dict(scan_id=scan_id, backend='modelcage-strace', reference_commit=COMMIT, sha256=stored.sha256,
                      filename=source.name, category=category, exit_code=run['exit_code'], counts=counts,
                      trace=strace_features.summary(counts, calls), model=info,
                      scanned_at=datetime.now(timezone.utc).isoformat(timespec='seconds'))
        if counts:
            if progress:
                progress('classifying', f'Scoring with {model}')
            result = self.classify(strace_features.feature_row(counts, calls, info['ngram']), model)[model]
            if 'error' in result:
                raise AnalysisError(f"Classifier failed: {result['error']}")
            report['classifier'] = result
            report['verdict'], report['reason'] = verdict(category, result['score'], run['exit_code'],
                                                          self.calibrated(model))
        else:
            report['verdict'], report['reason'] = 'inconclusive', 'strace produced no counts (timeout or tampering)'
        report['risk'] = risk.assess(report['verdict'], report.get('classifier', {}).get('score'),
                                     run['exit_code'], run['log'])
        folder = self.workspace / scan_id
        folder.mkdir(parents=True)
        (folder / 'strace_logs.log').write_text(run['log'])
        (folder / 'strace_count.log').write_text(run['count_log'])
        (folder / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
        return report


def setup(upstream=UPSTREAM):
    """Build the runner image and, when missing, the hash-locked environment volume."""
    check_upstream(upstream)
    with tempfile.TemporaryDirectory() as folder:
        context = Path(folder)
        for name in ('pyproject.toml', 'uv.lock', 'requirements.txt', '.python-version'):
            shutil.copy(upstream / name, context / name)
        source = (upstream / 'src/inference.py').read_text()
        (context / 'inference.py').write_text(
            source.replace('from utils.utils import', 'from utils import')
            # ld.so run as a command omits its startup readlink; issue it for real.
            .replace('    base_dir = os.getcwd()', '    if os.environ.get("MODELCAGE_LDSO"):\n'
                     '        os.readlink("/proc/self/exe")\n    base_dir = os.getcwd()'))
        shutil.copy(upstream / 'utils/utils.py', context / 'utils.py')
        (context / 'classifier').mkdir()
        shutil.copy(upstream / 'classifier/syscalls.txt', context / 'classifier/syscalls.txt')
        subprocess.run(['docker', 'build', '-t', IMAGE, '-f', ROOT / 'images/strace-runner.Dockerfile', folder], check=True)
    build = ('test -x .venv/bin/python && exit 0; uv venv --allow-existing .venv && uv sync --frozen --no-dev '
             '&& rm -rf .venv/.uv-cache && (.venv/bin/python -m compileall -q .venv/lib/python3.10/site-packages || true)')
    subprocess.run(['docker', 'run', '--rm', '-v', f'{VOLUME}:{APP}/.venv', '-e', 'UV_PYTHON_DOWNLOADS=never',
                    '-e', f'UV_CACHE_DIR={APP}/.venv/.uv-cache', IMAGE, 'sh', '-c', build], check=True)


def main():
    parser = argparse.ArgumentParser(description='ModelCage dynamic analysis: setup, calibration, classifier list, one-off scan')
    commands = parser.add_subparsers(dest='command', required=True)
    commands.add_parser('setup')
    commands.add_parser('calibrate')
    listing = commands.add_parser('models', help='List every classifier (pretrained and ModelCage-trained)')
    listing.add_argument('--category', choices=sorted(TAGS))
    listing.add_argument('--folds', action='store_true', help='Include per-fold k-fold models')
    listing.add_argument('--json', action='store_true', help='Print JSON (default model first) for the frontend')
    evaluate = commands.add_parser('evaluate', help="Score the pretrained release's test tables (reproduces the paper's evaluation)")
    evaluate.add_argument('--category', choices=sorted(TAGS))
    evaluate.add_argument('--classifier', action='append', help='Classifier id (repeatable); default: paper model')
    evaluate.add_argument('--output', type=Path, help='Write the JSON report here')
    scan = commands.add_parser('scan')
    scan.add_argument('model')
    scan.add_argument('--category', required=True, choices=sorted(TAGS))
    scan.add_argument('--classifier', help="Classifier id from 'models' (default: ModelCage's own, else the pretrained paper model)")
    args = parser.parse_args()
    try:
        if args.command == 'setup':
            setup()
        elif args.command == 'calibrate':
            print(json.dumps(DynamicAnalyzer().calibrate(), indent=2))
        elif args.command == 'models':
            backend = DynamicAnalyzer()
            items = backend.catalog(args.category, args.folds)
            if args.json:
                default = backend.default_model(args.category) if args.category else None
                items.sort(key=lambda i: (i['id'] != default, not i['usable'], i['id']))
                print(json.dumps(dict(default=default, calibrated=backend.calibration().get('calibrated_models', []),
                                      models=items)))
                return
            for item in items:
                print(f"{'  ' if item['usable'] else '! '}{item['id']}")
            print(f"{len(items)} classifiers ({sum(not i['usable'] for i in items)} marked ! need opcode features)",
                  file=sys.stderr)
        elif args.command == 'evaluate':
            backend = DynamicAnalyzer()
            models = args.classifier or ([MODELS[args.category]] if args.category else list(MODELS.values()))
            reports = []
            for model in models:
                report = backend.evaluate(model)
                reports.append(report)
                print(f"\n{model}")
                for row in report['results']:
                    if 'error' in row:
                        print(f"  {row['dataset']:<28} error: {row['error']}")
                    else:
                        print(f"  {row['dataset']:<28} {row['samples']:>5} samples  flagged {row['flagged']:>5}  "
                              f"acc {row['accuracy']:.3f}  f1 {row['f1']:.3f}")
                if report['published_test_results']:
                    p = report['published_test_results']
                    print(f"  published test_results.csv: acc {p.get('accuracy', 0):.3f}  f1 {p.get('f1', 0):.3f}")
            if args.output:
                args.output.write_text(json.dumps(reports, indent=2) + '\n')
        else:
            report = DynamicAnalyzer().scan(args.model, args.category, args.classifier,
                                           progress=lambda stage, message, **_: print(message, file=sys.stderr))
            print(json.dumps({k: v for k, v in report.items() if k != 'counts'}, indent=2))
    except (AnalysisError, OSError, subprocess.CalledProcessError) as error:
        sys.exit(f'error: {error}')


if __name__ == '__main__':
    main()
