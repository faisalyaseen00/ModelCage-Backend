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