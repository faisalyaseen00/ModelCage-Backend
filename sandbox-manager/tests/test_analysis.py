from unittest.mock import Mock
import pytest
from app.analysis import APP, DynamicAnalyzer, AnalysisError, VOLUME, describe, parse_counts, verdict
from app import strace_features
from tests.strace_fixtures import COUNT, LOG
from app.hub import validate_hub_model
from tests.test_hub import info

SUMMARY = '''% time     seconds  usecs/call     calls    errors syscall
------ ----------- ----------- --------- --------- ----------------
 60.00    0.1          4        22597     9000 newfstatat
 40.00    0.1          4          2           write
------ ----------- ----------- --------- --------- ----------------
100.00    0.2          4     22599      9000 total
'''


def test_counts_parse_like_reference():
    assert parse_counts(SUMMARY) == {'newfstatat': 22597, 'write': 2}
    assert parse_counts('') == {}


@pytest.mark.parametrize('score,code,calibrated,expected', [
    (0.1, 0, True, 'benign'), (-0.1, 0, True, 'malicious'),
    (0.1, 1, True, 'inconclusive'), (0.1, 0, False, 'inconclusive'), (-1, 0, False, 'inconclusive')])
def test_verdict_fails_closed(score, code, calibrated, expected):
    assert verdict('text_generation', score, code, calibrated)[0] == expected


def backend(tmp_path, **override):
    host = dict(Runtime='runc', NetworkMode='none', ReadonlyRootfs=True, CapDrop=['ALL'], CapAdd=None, Privileged=False,
                SecurityOpt=['no-new-privileges'], Binds=[f'{VOLUME}:{APP}/.venv:ro'])
    runtime = Mock()
    runtime.create_container.return_value = {'Id': 'box'}
    runtime.inspect.return_value = {'HostConfig': {**host, **override}}
    return DynamicAnalyzer(runtime, tmp_path / 'w', tmp_path / 'q', upstream=tmp_path / 'up', own_models=tmp_path / 'own'), runtime


@pytest.mark.parametrize('override', [dict(NetworkMode='bridge'), dict(Privileged=True), dict(CapDrop=[]),
                                      dict(ReadonlyRootfs=False), dict(Runtime='runsc'), dict(Binds=['/:/host'])])
def test_policy_mismatch_never_starts_model_and_destroys_container(tmp_path, override):
    item, runtime = backend(tmp_path, **override)
    with pytest.raises(AnalysisError):
        item.trace(b'x')
    runtime.start_container.assert_not_called()
    runtime.remove_container.assert_called_once_with('box')


def test_container_is_destroyed_when_execution_fails(tmp_path):
    item, runtime = backend(tmp_path)
    runtime._exec_once.side_effect = RuntimeError('timeout')
    with pytest.raises(RuntimeError):
        item.trace(b'x')
    runtime.remove_container.assert_called_once_with('box')


def test_hub_accepts_encoder_only_for_feature_extraction():
    model = info('o/m', b'x', task='feature-extraction', architecture='BertModel')
    assert validate_hub_model(model, 'feature_extraction')[0]['architecture'] == 'BertModel'
    assert validate_hub_model(model, 'text_classification')[0] is None


def test_strace_rows_match_reference_feature_keys():
    counts, calls = strace_features.parse_counts(COUNT), strace_features.parse_log(LOG)
    assert counts == {'execve': 1, 'openat': 1, 'read': 1, 'close': 1}
    assert [c[1] for c in calls] == ['execve', 'openat', 'read', 'close', 'exit_group']
    row = strace_features.feature_row(counts, calls)
    assert row['seq_execve_openat'] == 1 and row['proc_seq_P1:openat_P1:read'] == 1
    assert len(strace_features.SYSCALLS) == len(set(strace_features.SYSCALLS)) == 360


def test_process_names_follow_first_appearance():
    calls = strace_features.parse_log('7 clone(child_stack=NULL, flags=CLONE_VM) = 9\n9 execve("/bin/sh", ["sh"], 0x0) = 0\n')
    assert strace_features.sequences(calls)[1] == {(('P1', 'clone'), ('P2', 'execve')): 1}
    records = strace_features.events(calls, 'a')
    assert records[0]['arguments']['flags'] == 0 and records[2]['arguments']['pathname'] == '/bin/sh'


def test_catalog_lists_every_complete_model_and_flags_hybrid(tmp_path):
    item, _ = backend(tmp_path)
    for path in ('text-generation/2000_benign_data_presence_frequency_best/OneClassSVM/params-a',
                 'text-generation/1000_benign_data_presence_hybrid_best/OneClassSVM/params-b',
                 'text-generation/2000_benign_data_presence_frequency_best/OneClassSVM/fold_1'):
        folder = tmp_path / 'up' / 'classifier' / 'models' / path
        folder.mkdir(parents=True)
        for name in ('vectorizer.pkl', 'scaler.pkl', 'oneclass_svm_model.pkl'):
            (folder / name).write_bytes(b'x')
    items = item.catalog('text_generation')
    assert [i['usable'] for i in items] == [False, True]
    assert len(item.catalog(include_folds=True)) == 3
    assert item.resolve(items[1]['id']).startswith('/opt/pretrained/models/text-generation/')
    with pytest.raises(AnalysisError):
        item.resolve('pretrained:../../etc')


def test_describe_reads_ngram_and_classifier():
    info = describe('pretrained:text-generation/2000_x_3gram/IsolationForest/params-n_50')
    assert info['ngram'] == 3 and info['classifier'] == 'IsolationForest' and info['usable']


@pytest.mark.integration
def test_live_paper_models_reproduce_published_internal_test_set():
    """Real runsc container + pretrained release data: published metrics must be reproduced."""
    from app.analysis import MODELS, UPSTREAM
    if not (UPSTREAM / 'classifier' / 'data').is_dir():
        pytest.skip('pretrained classifier/data not present')
    backend = DynamicAnalyzer()
    for category, model in MODELS.items():
        report = backend.evaluate(model)
        internal = next(r for r in report['results'] if r['dataset'] == 'Internal test set')
        published = report['published_test_results']
        assert 'error' not in internal, internal
        assert internal['samples'] == 400
        if published:
            assert abs(internal['accuracy'] - published['accuracy']) < 0.05, (category, internal, published)


@pytest.mark.integration
def test_live_reference_trace_is_scored_by_every_default_classifier():
    """Real strace capture of a known-safe checkpoint, scored by each paper model."""
    backend = DynamicAnalyzer()
    report = backend.calibrate(runs=1)
    assert set(report['scores']) >= set(MODELS_LIST())
    # calibrate() keeps earlier results for other classifiers; check only the ones scored now.
    assert all(len(report['scores'][m]) == 1 and report['scores'][m][0] != float('-inf') for m in MODELS_LIST())


def MODELS_LIST():
    from app.analysis import MODELS
    return list(MODELS.values())
