"""Classifier training on small synthetic tables (no Docker, no pickles loaded)."""
import json
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest

from app import classifier
from app.classifier import TrainingError, accept, extract_features, mal_data_dist, train


def rows(count, seed, malicious=False):
    rng = np.random.default_rng(seed)
    data = {'name': [f"{'m' if malicious else 'b'}{seed}-{i}" for i in range(count)],
            'filename': ['pytorch_model.bin'] * count,
            'read': rng.normal(1000, 20, count).round(), 'openat': rng.normal(500, 10, count).round(),
            'mmap': rng.normal(300, 5, count).round(), 'seq_read_openat': rng.integers(1, 5, count)}
    if malicious:
        data['execve'] = rng.integers(2, 6, count)
        data['socket'] = rng.integers(1, 3, count)
    return pd.DataFrame(data)


@pytest.fixture
def upstream(tmp_path):
    folder = tmp_path / 'DynaHug-main' / 'classifier' / 'data'
    folder.mkdir(parents=True)
    benign_file, real_file, injected_file = classifier.TRAIN_SETS['feature-extraction']
    rows(120, 1).to_parquet(folder / benign_file)
    rows(5, 2, True).to_parquet(folder / real_file)
    rows(60, 3, True).to_parquet(folder / injected_file)
    internal = pd.concat([rows(120, 1).head(10), rows(5, 2, True).head(2)])
    internal.to_csv(folder / 'DynaHug_internal_test_set_feature-extraction.csv', index=False)
    return tmp_path / 'DynaHug-main'


def test_features_follow_reference_presence_and_frequency():
    features = extract_features(rows(2, 1, True), ['presence', 'frequency', 'sequence_presence'])
    assert features[0]['presence_execve'] == 1 and features[0]['frequency_execve'] >= 2
    assert features[0]['presence_connect'] == 0 and features[0]['frequency_connect'] == 0
    assert features[0]['presence_seq_read_openat'] == 1
    assert 'frequency_seq_read_openat' not in features[0]
    with pytest.raises(TrainingError):
        extract_features(rows(1, 1), ['proc_seq_presence'])


def test_malicious_share_matches_reference():
    assert mal_data_dist(2000, 17) == 383
    assert mal_data_dist(10, 5) == 0


def test_train_writes_training_layout_and_holds_out_internal_rows(tmp_path, upstream):
    workspace = tmp_path / 'ws'
    (workspace / 'data' / 'training').mkdir(parents=True)
    rows(3, 9).to_csv(workspace / 'data' / 'training' / 'modelcage_benign_syscall_counts_feature-extraction.csv',
                      index=False)
    info = train('feature_extraction', grid='quick', workspaces=[workspace], upstream=upstream,
                 output=tmp_path / 'models', progress=lambda *_: None)
    assert info['modelcage_rows'] == 3
    assert info['sources']['excluded_internal_test_rows'] == 12
    assert info['benign_rows'] == 120 - 10 + 3
    folder = tmp_path / 'models' / info['id'].partition(':')[2]
    assert info['id'].startswith('modelcage:feature-extraction/113_benign_data_presence_frequency_modelcage_best/OneClassSVM/params-')
    for name in ('oneclass_svm_model.pkl', 'vectorizer.pkl', 'scaler.pkl', 'k_fold_results_hyperparams.csv',
                 'test_results.csv', 'best_hyperparams.txt', 'training.json'):
        assert (folder / name).is_file(), name
    assert info['test_results']['recall'] > 0.9  # the synthetic malicious rows call execve/socket


def test_missing_tables_fail_clearly(tmp_path):
    with pytest.raises(TrainingError, match='Missing pretrained-release tables'):
        train('feature_extraction', upstream=tmp_path, output=tmp_path / 'm', progress=lambda *_: None)


def backend_with(tmp_path, scores, results):
    backend = Mock()
    backend.own_models = tmp_path / 'own'
    ident = 'modelcage:feature-extraction/x/OneClassSVM/params-a'
    (backend.own_models / 'feature-extraction/x/OneClassSVM/params-a').mkdir(parents=True)
    backend.catalog.return_value = [dict(id=ident, source='modelcage', tag='feature-extraction')]
    backend.calibrate.return_value = {'scores': {ident: scores}}
    backend.evaluate.return_value = {'results': results}
    return backend, ident


GOOD = [dict(dataset='Internal test set', kind='internal', accuracy=0.97, samples=400, flagged=200, recall=0.97),
        dict(dataset='HF benign test (2025)', kind='benign', accuracy=0.99, samples=1000, flagged=10, recall=0),
        dict(dataset='MALHUG real', kind='malicious', accuracy=0.95, samples=20, flagged=19, recall=0.95)]


def test_accept_sets_default_only_when_every_check_passes(tmp_path):
    backend, ident = backend_with(tmp_path, [0.1, 0.2, 0.15], GOOD)
    report = accept(ident, backend)
    assert report['passed'] and report['default']
    assert json.loads((backend.own_models / 'feature-extraction' / 'current.json').read_text())['id'] == ident
    backend.calibrate.assert_called_once_with(runs=3, models=[ident])


@pytest.mark.parametrize('scores,results', [
    ([0.1, -0.01, 0.2], GOOD),                                             # not calibrated
    ([0.1, 0.1, 0.1], [dict(GOOD[0], accuracy=0.9), *GOOD[1:]]),           # internal accuracy too low
    ([0.1, 0.1, 0.1], [GOOD[0], dict(GOOD[1], flagged=50), GOOD[2]]),      # 5 % false positives
    ([0.1, 0.1, 0.1], [*GOOD[:2], dict(GOOD[2], recall=0.5)]),             # misses malicious
    ([0.1, 0.1, 0.1], [*GOOD, dict(dataset='PyPI injected', error='boom')]),
])
def test_failed_acceptance_never_changes_the_default(tmp_path, scores, results):
    backend, ident = backend_with(tmp_path, scores, results)
    report = accept(ident, backend)
    assert not report['passed']
    assert not (backend.own_models / 'feature-extraction' / 'current.json').exists()
    assert (backend.own_models / ident.partition(':')[2] / 'acceptance.json').is_file()
