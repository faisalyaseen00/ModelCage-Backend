"""Lifecycle/API unit tests; these never require Docker."""
import json
import hashlib
import logging
import pickle
from concurrent.futures import ThreadPoolExecutor
from threading import Thread
from urllib.request import urlopen
from unittest.mock import Mock

import pytest

from app.docker_runtime import DockerExecutionResult, DockerRuntime, DockerRuntimeError
from app.analysis import AnalysisError
from app.execution_events import ExecutionEvents
from app.modelcage import ModelCage
from app.web import ModelCageWebServer
from tests.strace_fixtures import FakeTracer

TRACE = '1700000000.001 openat(AT_FDCWD, "/tmp/model.pkl", O_RDONLY) = 3\n'


@pytest.fixture
def setup_cage(tmp_path):
    tracer = FakeTracer()
    cage = ModelCage(tmp_path / "traces.sqlite", tracer=tracer)
    artifact = tmp_path / "input.pkl"
    artifact.write_bytes(pickle.dumps({"harmless": True}))
    return cage, tracer, artifact


def test_terminal_journal_and_reconnect_snapshot_match(setup_cage, caplog):
    cage, tracer, artifact = setup_cage
    with caplog.at_level(logging.INFO, logger="modelcage.lifecycle"):
        result = cage.execute_model(artifact, "text_generation")
    snapshot = cage.events.snapshot(result.execution_id)
    assert snapshot["status"] == "succeeded"
    assert snapshot["capture_status"] == "captured"
    assert snapshot["event_count"] == 4
    assert snapshot["cleanup_status"] == "destroyed"
    assert snapshot["storage_status"] == "saved"
    assert snapshot["hashing_status"] == "calculated"
    assert snapshot["model_sha256"] == hashlib.sha256(artifact.read_bytes()).hexdigest()
    assert snapshot["identity_verified"] is True
    assert [r.message.split("] ", 1)[1] for r in caplog.records] == [e["message"] for e in snapshot["events"]]
    reloaded = ExecutionEvents(cage.events.root)
    assert reloaded.snapshot(result.execution_id) == snapshot
    stages = [e["stage"] for e in snapshot["events"]]
    assert stages.index("identified") < stages.index("identity_verified") < stages.index("creating")
    assert stages.index("creating") < stages.index("tracing_log") < stages.index("tracing_counts")
    assert stages.index("capture_stopped") < stages.index("destroyed") < stages.index("stored") < stages.index("finalized")
    assert tracer.calls == [(artifact.read_bytes(), ".pkl")]


def test_sandbox_policy_failure_is_recorded_and_nothing_is_stored(setup_cage):
    cage, tracer, artifact = setup_cage
    tracer.error = AnalysisError("Sandbox failed policy verification; model not executed")
    analysis = cage.events.begin(category="text_generation")
    with pytest.raises(AnalysisError):
        cage.execute_model(artifact, "text_generation", analysis_id=analysis)
    snapshot = cage.events.snapshot(analysis)
    assert snapshot["status"] == "failed" and "policy verification" in snapshot["failure_reason"]
    assert snapshot["cleanup_status"] == "destroyed"
    assert not (cage.policy_store.root / "raw" / "text_generation").exists()


def test_timeout_keeps_partial_capture(setup_cage):
    cage, tracer, artifact = setup_cage
    tracer.exit_code = 143  # timeout --preserve-status after SIGTERM
    result = cage.execute_model(artifact, "text_generation")
    snapshot = cage.events.snapshot(result.execution_id)
    assert snapshot["status"] == "timed_out"
    assert snapshot["capture_status"] == "partial"
    log = cage.policy_store.root / "raw" / "text_generation" / f"{result.execution_id}_logs.log"
    assert "openat" in log.read_text()


def test_storage_failure_finalizes_truthfully(setup_cage):
    cage, tracer, artifact = setup_cage
    cage.policy_store.finalize = Mock(side_effect=OSError("private contents"))
    analysis = cage.events.begin(category="text_generation")
    with pytest.raises(OSError):
        cage.execute_model(artifact, "text_generation", analysis_id=analysis)
    snapshot = cage.events.snapshot(analysis)
    assert snapshot["status"] == "failed"
    assert snapshot["cleanup_status"] == "destroyed"
    assert "private contents" not in json.dumps(snapshot)


def test_concurrent_analyses_never_mix_events(setup_cage):
    cage, tracer, artifact = setup_cage
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(lambda _: cage.execute_model(artifact, "feature_extraction"), range(2)))
    assert len({r.execution_id for r in results}) == 2
    for result in results:
        snapshot = cage.events.snapshot(result.execution_id)
        assert {event["analysis_id"] for event in snapshot["events"]} == {result.execution_id}
        assert snapshot["event_count"] == 4
    assert len(tracer.calls) == 2


@pytest.mark.network
def test_http_status_recovers_events_for_late_client(setup_cage, tmp_path):
    cage, _, artifact = setup_cage
    result = cage.execute_model(artifact, "text_classification")
    server = ModelCageWebServer(("127.0.0.1", 0), cage, tmp_path)
    thread = Thread(target=server.serve_forever)
    thread.start()
    try:
        with urlopen(f"http://127.0.0.1:{server.server_port}/analyses/{result.execution_id}") as response:
            assert json.load(response) == cage.events.snapshot(result.execution_id)
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


def test_tracer_capability_failure_does_not_launch_model():
    runtime = DockerRuntime(client=Mock())
    runtime._has_strace = Mock(return_value=True)
    runtime._exec_once = Mock(side_effect=[DockerExecutionResult(1, "denied"), DockerExecutionResult(0, "")])
    progress = Mock()
    with pytest.raises(DockerRuntimeError, match="probe failed"):
        runtime.exec("sandbox", ["python3", "model.py"], timeout=30, progress=progress)
    assert all("model.py" not in call.args[1] for call in runtime._exec_once.call_args_list)
    assert any(call.args[0] == "instrumentation_failed" for call in progress.call_args_list)


def test_empty_final_trace_does_not_claim_capture_success():
    runtime = DockerRuntime(client=Mock())
    runtime._has_strace = Mock(return_value=True)
    runtime._exec_once = Mock(side_effect=[DockerExecutionResult(0, ""), DockerExecutionResult(0, TRACE),
                                          DockerExecutionResult(0, ""), DockerExecutionResult(0, "")])
    result = runtime.exec("sandbox", ["true"], timeout=30)
    assert result.capture_status == "empty"


def test_journal_disk_failure_cannot_prevent_cleanup(setup_cage, monkeypatch):
    cage, tracer, artifact = setup_cage
    import app.execution_events as event_module
    original = tracer.trace_pair
    def trace_pair(*args, **kwargs):
        result = original(*args, **kwargs)
        monkeypatch.setattr(event_module.os, "fsync", Mock(side_effect=OSError("disk error")))
        return result
    tracer.trace_pair = trace_pair
    analysis = cage.events.begin(category="text_generation")
    with pytest.raises(OSError):
        cage.execute_model(artifact, "text_generation", analysis_id=analysis)
    assert len(tracer.calls) == 1
    snapshot = cage.events.snapshot(analysis)
    assert snapshot["stage"] == "finalized"
    assert snapshot["status"] == "failed"
    assert snapshot["cleanup_status"] == "destroyed"
    assert snapshot["progress_storage_status"] == "failed"


@pytest.mark.parametrize('category,manifest',[(None,None),('text_generation',{'task_category':'feature_extraction'})])
def test_category_review_stops_before_sandbox_creation(setup_cage, category, manifest):
    cage, tracer, artifact = setup_cage
    analysis=cage.events.begin(category=category)
    assert cage.execute_model(artifact,category,analysis_id=analysis,manifest=manifest) is None
    assert not tracer.calls
    state=cage.events.snapshot(analysis)
    assert state['status']=='pending_review'
    assert not (cage.policy_store.root/'raw'/'text_generation'/f'{analysis}_logs.log').exists()
