"""Train ModelCage's own classifiers (adapted from the DynaHug research
code, classifier/svm.py, MIT licence: see THIRD_PARTY_LICENSE).

Plan, data and acceptance criteria: docs/retraining.md.

``train`` fits on the host. It only reads feature *tables* (parquet/CSV, never
pickles) and only *writes* joblib files. ``accept`` checks a saved classifier
through the runsc container (calibrate + the published evaluation tables) and makes
it the category default via ``current.json`` only when every criterion passes.
The host never loads a classifier pickle.
"""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

from .analysis import TAGS, UPSTREAM, DynamicAnalyzer, AnalysisError, normalize_id
from .strace_features import SYSCALLS

ROOT = Path(__file__).resolve().parents[1]
OWN_MODELS = ROOT / 'data' / 'classifier' / 'models'
SEED = 42
FEATURE_TYPES = ('presence', 'frequency', 'sequence_presence', 'sequence_frequency',
                 'proc_seq_presence', 'proc_seq_frequency')
# Reference svm.py setup_train_dataset (dynamic): benign, real malicious, injected malicious.
TRAIN_SETS = {
    'text-generation': ('new_benign_syscall_counts_text-generation.parquet',
                        'new_malicious_syscall_counts_text-generation.parquet',
                        'injected_malicious_syscall_counts_text-generation.parquet'),
    'text-classification': ('new_benign_syscall_counts_text-classification.parquet',
                            'new_MALHUG_tc_malicious_syscall_counts_text-classification.parquet',
                            'new_MALHUG_injected_malicious_syscall_counts_text-classification.parquet'),
    'feature-extraction': ('2000_training_benign_syscall_counts_feature-extraction.parquet',
                           '17_MALHUG_malicious_syscall_counts_feature-extraction.parquet',
                           '1000_MALHUG_injected_malicious_syscall_counts_feature-extraction.parquet'),
}
GRIDS = {
    'ocsvm': lambda np: {'kernel': ['rbf', 'linear', 'sigmoid'], 'gamma': ['scale', 'auto', 0.01, 0.1, 1],
                         'nu': [round(v, 2) for v in np.linspace(0.01, 0.5, 15).tolist()]},
    'isoforest': lambda np: {'n_estimators': [50, 75, 100, 125, 150], 'max_samples': [128, 256, 512, 1000],
                             'contamination': [0.001, 0.01, 0.1, 'auto'], 'random_state': [SEED]},
}
# A smaller grid around the paper's chosen values, for quick runs.
QUICK = {'ocsvm': {'kernel': ['rbf'], 'gamma': ['scale', 0.01, 0.1], 'nu': [0.01, 0.05, 0.1]},
         'isoforest': {'n_estimators': [100], 'max_samples': [256], 'contamination': ['auto'], 'random_state': [SEED]}}
CLASS_NAMES = {'ocsvm': 'OneClassSVM', 'isoforest': 'IsolationForest'}
# docs/retraining.md section 6.
CRITERIA = dict(internal_accuracy=0.95, benign_false_positive_rate=0.02, malicious_recall=0.90)


class TrainingError(RuntimeError):
    pass


def read_table(path):
    import pandas as pd
    path = Path(path)
    return pd.read_parquet(path) if path.suffix == '.parquet' else pd.read_csv(path)


def mal_data_dist(num_benign, num_real, split=0.2):
    """Reference get_mal_data_dist: injected rows so malicious ≈ 20 % of benign."""
    return max(0, int(num_benign * split - num_real))


def extract_features(data, feature_types):
    """Reference SyscallAnomalyDetector.extract_features (dynamic feature types)."""
    import pandas as pd
    rows = []
    sequence = [c for c in data.columns if c.startswith('seq_')]
    process = [c for c in data.columns if c.startswith('proc_seq_')]
    if {'sequence_presence', 'sequence_frequency'} & set(feature_types) and not sequence:
        raise TrainingError('No sequence features found in the data')
    if {'proc_seq_presence', 'proc_seq_frequency'} & set(feature_types) and not process:
        raise TrainingError('No process sequence features found in the data')
    for _, row in data.iterrows():
        features = {}
        for name in SYSCALLS:
            value = 0 if name not in row or pd.isna(row[name]) else row[name]
            if 'presence' in feature_types:
                features[f'presence_{name}'] = 1 if value > 0 else 0
            if 'frequency' in feature_types:
                features[f'frequency_{name}'] = value
        for columns, kind in ((sequence, 'sequence'), (process, 'proc_seq')):
            for column in columns:
                value = row[column]
                if f'{kind}_presence' in feature_types:
                    features[f'presence_{column}'] = 1 if pd.notna(value) and value > 0 else 0
                if f'{kind}_frequency' in feature_types and pd.notna(value):
                    features[f'frequency_{column}'] = value
        rows.append(features)
    return rows


class Detector:
    """Vectorizer + scaler (frequency_* only) + one-class model, as in the reference code."""

    def __init__(self, model_type, params):
        self.model_type, self.params = model_type, params

    def _model(self):
        if self.model_type == 'ocsvm':
            from sklearn.svm import OneClassSVM
            return OneClassSVM(kernel=self.params.get('kernel', 'rbf'), gamma=self.params.get('gamma', 'scale'),
                               nu=self.params.get('nu', 0.05))
        from sklearn.ensemble import IsolationForest
        return IsolationForest(n_estimators=self.params.get('n_estimators', 100),
                               max_samples=self.params.get('max_samples', 'auto'),
                               contamination=self.params.get('contamination', 'auto'),
                               random_state=self.params.get('random_state', SEED))

    def fit(self, rows):
        from sklearn.feature_extraction import DictVectorizer
        from sklearn.preprocessing import StandardScaler
        self.vectorizer = DictVectorizer(sparse=False)
        self.scaler = StandardScaler(with_mean=False)
        X = self.vectorizer.fit_transform(rows)
        self.frequency = [i for i, n in enumerate(self.vectorizer.get_feature_names_out()) if n.startswith('frequency_')]
        if self.frequency:
            X[:, self.frequency] = self.scaler.fit_transform(X[:, self.frequency])
        self.model = self._model()
        # max_samples cannot exceed the training size.
        if self.model_type == 'isoforest' and isinstance(self.params.get('max_samples'), int):
            self.model.set_params(max_samples=min(self.params['max_samples'], len(rows)))
        self.model.fit(X)
        return self

    def predict(self, rows):
        X = self.vectorizer.transform(rows)
        if self.frequency:
            X[:, self.frequency] = self.scaler.transform(X[:, self.frequency])
        return self.model.predict(X), self.model.decision_function(X)

    def save(self, folder):
        import joblib
        folder.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.model, folder / 'oneclass_svm_model.pkl')
        joblib.dump(self.vectorizer, folder / 'vectorizer.pkl')
        joblib.dump(self.scaler, folder / 'scaler.pkl')


def metrics(truth, predictions, scores):
    """Reference analyze_samples: −1 (malicious) is the positive class."""
    import numpy as np
    from sklearn.metrics import roc_auc_score
    truth, predictions = np.asarray(truth), np.asarray(predictions)
    tp = int(((predictions == -1) & (truth == -1)).sum()); tn = int(((predictions == 1) & (truth == 1)).sum())
    fp = int(((predictions == -1) & (truth == 1)).sum()); fn = int(((predictions == 1) & (truth == -1)).sum())
    precision = tp / (tp + fp) if tp + fp else 0
    recall = tp / (tp + fn) if tp + fn else 0
    total = len(truth)
    return dict(accuracy=(tp + tn) / total if total else 0, precision=precision, recall=recall,
                f1=2 * precision * recall / (precision + recall) if precision + recall else 0,
                tp=tp, tn=tn, fp=fp, fn=fn,
                roc_auc=float(roc_auc_score((truth == 1).astype(int), scores)) if len(set(truth)) > 1 else None,
                total_samples=total)


def shuffled_features(benign, malicious, feature_types):
    """Shuffle (seed 42, as the reference code) and extract features once; reused by every grid point."""
    benign = benign.sample(frac=1, random_state=SEED).reset_index(drop=True)
    malicious = malicious.sample(frac=1, random_state=SEED).reset_index(drop=True)
    return extract_features(benign, feature_types), extract_features(malicious, feature_types)


def k_fold(benign, malicious, model_type, params, k=5):
    """Reference perform_k_fold on pre-shuffled feature rows: one-class training on benign,
    validation on the fold's benign half + the first half of the malicious set."""
    import numpy as np
    fold_size = len(benign) // k
    mal_val, mal_test = malicious[:len(malicious) // 2], malicious[len(malicious) // 2:]
    results, best = [], None
    for fold in range(k):
        val_start = fold * fold_size
        val_end = val_start + fold_size // 2
        test_end = val_start + fold_size if fold < k - 1 else len(benign)
        ben_val, ben_test = benign[val_start:val_end], benign[val_end:test_end]
        detector = Detector(model_type, params).fit(benign[:val_start] + benign[test_end:])
        truth = np.concatenate([np.ones(len(ben_val)), -np.ones(len(mal_val))])
        predictions, scores = detector.predict(ben_val + mal_val)
        result = dict(fold=fold + 1, **metrics(truth, predictions, scores))
        results.append(result)
        if best is None or result['f1'] > best['result']['f1']:
            best = dict(result=result, detector=detector, test=ben_test + mal_test,
                        test_truth=np.concatenate([np.ones(len(ben_test)), -np.ones(len(mal_test))]))
    return results, best


def load_training(category, upstream, workspaces, max_benign=None):
    """Pretrained-release benign + ModelCage benign rows, real malicious + sampled injected rows."""
    import pandas as pd
    tag = TAGS[category]
    data = Path(upstream) / 'classifier' / 'data'
    benign_file, real_file, injected_file = TRAIN_SETS[tag]
    missing = [name for name in TRAIN_SETS[tag] if not (data / name).is_file()]
    if missing:
        raise TrainingError(f'Missing pretrained-release tables in {data}: {", ".join(missing)}')
    benign = read_table(data / benign_file)
    if max_benign:
        benign = benign.head(max_benign)
    sources = {benign_file: len(benign)}
    own = []
    for workspace in workspaces:
        table = Path(workspace) / 'data' / 'training' / f'modelcage_benign_syscall_counts_{tag}.csv'
        if table.is_file():
            rows = read_table(table)
            if len(rows):
                own.append(rows)
                sources[str(table)] = len(rows)
    if own:
        benign = pd.concat([benign, *own], ignore_index=True)
    real = read_table(data / real_file)
    injected = read_table(data / injected_file)
    # Keep the release's internal test set out of training and model selection, so the
    # acceptance check on it (docs/retraining.md section 6) measures unseen data.
    held_out = data / f'DynaHug_internal_test_set_{tag}.csv'
    excluded = 0
    if held_out.is_file():
        keys = set(zip(*(read_table(held_out)[c].astype(str) for c in ('name', 'filename'))))
        def keep(frame):
            if not {'name', 'filename'} <= set(frame.columns):
                return frame
            mask = [k not in keys for k in zip(frame['name'].astype(str), frame['filename'].astype(str))]
            return frame[mask]
        before = len(benign) + len(real) + len(injected)
        benign, real, injected = keep(benign), keep(real), keep(injected)
        excluded = before - len(benign) - len(real) - len(injected)
        sources['excluded_internal_test_rows'] = excluded
    count = mal_data_dist(len(benign), len(real))
    injected = injected.sample(min(count, len(injected)), random_state=SEED)
    malicious = pd.concat([real, injected], ignore_index=True)
    sources.update({real_file: len(real), injected_file: len(injected)})
    return benign.reset_index(drop=True), malicious, sources, sum(len(t) for t in own)


def train(category, feature_types=('presence', 'frequency'), model_type='ocsvm', grid='full',
          workspaces=(), upstream=UPSTREAM, output=OWN_MODELS, max_benign=None, progress=print):
    """Reference --tune-hyperparam: grid search × 5-fold, keep the best mean F1, test, save."""
    import numpy as np
    from sklearn.model_selection import ParameterGrid
    if category not in TAGS:
        raise TrainingError(f"Category must be one of: {', '.join(TAGS)}")
    unknown = set(feature_types) - set(FEATURE_TYPES)
    if unknown:
        raise TrainingError(f'Unsupported feature types: {", ".join(sorted(unknown))}')
    benign, malicious, sources, own_rows = load_training(category, upstream, workspaces, max_benign)
    progress(f'{len(benign)} benign rows ({own_rows} from ModelCage traces), {len(malicious)} malicious rows')
    combos = list(ParameterGrid(GRIDS[model_type](np) if grid == 'full' else QUICK[model_type]))
    benign_rows, malicious_rows = shuffled_features(benign, malicious, feature_types)
    best = None
    for index, params in enumerate(combos, 1):
        results, fold = k_fold(benign_rows, malicious_rows, model_type, params)
        f1 = float(np.mean([r['f1'] for r in results]))
        progress(f'[{index}/{len(combos)}] {params} mean F1 {f1:.4f}')
        if best is None or f1 > best['f1']:
            best = dict(f1=f1, params=params, results=results, fold=fold)
    detector = best['fold']['detector']
    predictions, scores = detector.predict(best['fold']['test'])
    test = metrics(best['fold']['test_truth'], predictions, scores)
    tag = TAGS[category]
    params = '_'.join(str(item) for pair in best['params'].items() for item in pair)
    relative = (f"{tag}/{len(benign)}_benign_data_{'_'.join(feature_types)}_modelcage_best/"
                f"{CLASS_NAMES[model_type]}/params-{params}")
    folder = Path(output) / relative
    detector.save(folder)
    import csv
    with (folder / 'k_fold_results_hyperparams.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(best['results'][0]))
        writer.writeheader(); writer.writerows(best['results'])
    with (folder / 'test_results.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(test))
        writer.writeheader(); writer.writerow(test)
    (folder / 'best_hyperparams.txt').write_text(str(best['params']) + '\n')
    import joblib, numpy, pandas, sklearn
    info = dict(id=f'modelcage:{relative}', category=category, feature_types=list(feature_types),
                model_type=model_type, grid=grid, combinations=len(combos), seed=SEED, sources=sources,
                benign_rows=len(benign), modelcage_rows=own_rows, malicious_rows=len(malicious),
                mean_fold_f1=best['f1'], test_results=test,
                versions=dict(sklearn=sklearn.__version__, numpy=numpy.__version__, pandas=pandas.__version__,
                              joblib=joblib.__version__),
                trained_at=datetime.now(timezone.utc).isoformat(timespec='seconds'))
    (folder / 'training.json').write_text(json.dumps(info, indent=2) + '\n')
    return info


def accept(ident, backend=None, set_default=True, runs=3):
    """docs/retraining.md section 6, all checks in runsc. Writes current.json only on success."""
    backend = backend or DynamicAnalyzer()
    ident = normalize_id(ident)
    info = backend.catalog()
    entry = next((item for item in info if item['id'] == ident), None)
    if entry is None:
        raise TrainingError(f'Unknown classifier {ident!r}')
    category = next(c for c, t in TAGS.items() if t == entry['tag'])
    calibration = backend.calibrate(runs=runs, models=[ident])
    scores = calibration['scores'][ident]
    evaluation = backend.evaluate(ident)
    checks = [dict(check='calibrates on this host', value=min(scores), passed=min(scores) >= 0,
                   detail=f'{runs} reference runs, scores {[round(s, 4) for s in scores]}')]
    for row in evaluation['results']:
        if 'error' in row:
            checks.append(dict(check=row['dataset'], value=None, passed=False, detail=row['error']))
        elif row['kind'] == 'internal':
            checks.append(dict(check=row['dataset'] + ' accuracy', value=row['accuracy'],
                               passed=row['accuracy'] >= CRITERIA['internal_accuracy'], detail=row))
        elif row['kind'] == 'benign':
            rate = row['flagged'] / row['samples'] if row['samples'] else 1
            checks.append(dict(check=row['dataset'] + ' false-positive rate', value=rate,
                               passed=rate <= CRITERIA['benign_false_positive_rate'], detail=row))
        else:
            checks.append(dict(check=row['dataset'] + ' recall', value=row['recall'],
                               passed=row['recall'] >= CRITERIA['malicious_recall'], detail=row))
    passed = all(check['passed'] for check in checks)
    report = dict(id=ident, category=category, passed=passed, criteria=CRITERIA, checks=checks,
                  checked_at=datetime.now(timezone.utc).isoformat(timespec='seconds'))
    folder = backend.own_models / ident.partition(':')[2]
    if entry['source'] == 'modelcage':
        (folder / 'acceptance.json').write_text(json.dumps(report, indent=2, default=str) + '\n')
    if passed and set_default and entry['source'] == 'modelcage':
        (backend.own_models / TAGS[category] / 'current.json').write_text(json.dumps({'id': ident}) + '\n')
        report['default'] = True
    return report


def main():
    parser = argparse.ArgumentParser(description="Train and accept ModelCage's own classifiers (docs/retraining.md)")
    commands = parser.add_subparsers(dest='command', required=True)
    fit = commands.add_parser('train', help='Grid search + 5-fold on pretrained-release tables and ModelCage traces')
    fit.add_argument('--category', required=True, choices=sorted(TAGS))
    fit.add_argument('--feature-types', nargs='+', default=['presence', 'frequency'], choices=FEATURE_TYPES)
    fit.add_argument('--model-type', default='ocsvm', choices=sorted(GRIDS))
    fit.add_argument('--grid', default='full', choices=['full', 'quick'])
    fit.add_argument('--workspace', action='append', default=[], type=Path,
                     help='ModelCage workspace(s) whose benign traces are added (repeatable)')
    fit.add_argument('--max-benign', type=int, help='Use only the first N pretrained-release benign rows')
    check = commands.add_parser('accept', help='Calibrate + evaluate in runsc; make default if all checks pass')
    check.add_argument('classifier')
    check.add_argument('--no-default', action='store_true')
    commands.add_parser('default', help='Show the default classifier per category')
    args = parser.parse_args()
    try:
        if args.command == 'train':
            info = train(args.category, tuple(args.feature_types), args.model_type, args.grid, args.workspace,
                         max_benign=args.max_benign)
            print(json.dumps({k: info[k] for k in ('id', 'benign_rows', 'modelcage_rows', 'malicious_rows',
                                                   'mean_fold_f1', 'test_results')}, indent=2))
            print(f"\nNext: python -m modelcage.classifier accept '{info['id']}'", file=sys.stderr)
        elif args.command == 'accept':
            report = accept(args.classifier, set_default=not args.no_default)
            for check in report['checks']:
                value = '-' if check['value'] is None else f"{check['value']:.4f}"
                print(f"  {'PASS' if check['passed'] else 'FAIL'}  {check['check']:<45} {value}")
            print(f"\n{'ACCEPTED' if report['passed'] else 'NOT ACCEPTED'}"
                  + (' and set as the default' if report.get('default') else ''))
            sys.exit(0 if report['passed'] else 1)
        else:
            backend = DynamicAnalyzer()
            for category in TAGS:
                print(f'{category:<20} {backend.default_model(category)}')
    except (TrainingError, AnalysisError, OSError) as error:
        sys.exit(f'error: {error}')


if __name__ == '__main__':
    main()
