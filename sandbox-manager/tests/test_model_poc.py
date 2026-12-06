"""Phase 6A pickle POC tests, including safe generated model artifacts."""

import pickle
import pickletools
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sqlite3
from unittest.mock import Mock
from zipfile import ZipFile

import pytest

from app.modelcage import ModelCage, ModelInputError
from app.models import CommandResult
from app.telemetry import TelemetryCollector
from app.docker_runtime import DockerRuntime, DockerRuntimeError
from tests.strace_fixtures import FakeTracer


class HarmlessMarker:
    """A test-only pickle payload that creates an in-sandbox /tmp marker."""

    def __reduce__(self):
        return (Path.touch, (Path("/tmp/modelcage-malicious-marker"),))


@pytest.fixture
def model_artifacts(tmp_path):
    benign = tmp_path / "benign_model.pkl"
    malicious = tmp_path / "malicious_test_model.pkl"
    alternate = tmp_path / "benign_model.pickle"
    for path, value in ((benign, {"model": "benign"}), (alternate, [1, 2, 3])):
        path.write_bytes(pickle.dumps(value))
    malicious.write_bytes(pickle.dumps(HarmlessMarker()))
    return benign, malicious, alternate


def test_accepts_pkl_and_pickle_and_sends_verified_bytes_to_runner(model_artifacts, tmp_path):
    tracer = FakeTracer()
    poc = ModelCage(tmp_path / "traces.sqlite", tracer=tracer)
    for artifact in (model_artifacts[0], model_artifacts[2]):
        result = poc.execute_model(artifact, category="text_generation")
        assert result.execution_id is not None
    assert tracer.calls == [(model_artifacts[0].read_bytes(), ".pkl"), (model_artifacts[2].read_bytes(), ".pickle")]


@pytest.mark.parametrize("suffix", [".bin", ".pt", ".pth"])
def test_torch_checkpoints_keep_their_suffix(tmp_path, suffix):
    tracer = FakeTracer()
    poc = ModelCage(tmp_path / "traces.sqlite", tracer=tracer)
    artifact = tmp_path / f"pytorch_model{suffix}"
    artifact.write_bytes(pickle.dumps({"weight": [0.0]}))
    poc.execute_model(artifact, category="text_classification")
    assert tracer.calls[-1][1] == suffix


def test_runner_uses_torch_load_only_for_torch_suffixes():
    from app.model_runner import RUNNER_SOURCE
    assert 'endswith((".bin", ".pt", ".pth"))' in RUNNER_SOURCE
    assert "weights_only=False" in RUNNER_SOURCE
    assert "pickle.load(model_file)" in RUNNER_SOURCE


def test_phase6a_rejects_unsupported_and_traversal_paths(tmp_path):
    poc = ModelCage(tmp_path / "traces.sqlite", tracer=FakeTracer())
    unsupported = tmp_path / "model.onnx"
    unsupported.write_bytes(b"not a pickle")
    with pytest.raises(ModelInputError, match="accepts only .pkl"):
        poc.execute_model(unsupported)
    with pytest.raises(ModelInputError, match="existing regular file"):
        poc.execute_model(tmp_path / "../missing.pkl")


def test_phase6a_persists_runner_only_syscalls_and_exports(model_artifacts, tmp_path):
    poc = ModelCage(tmp_path / "traces.sqlite", tracer=FakeTracer())
    result = poc.execute_model(model_artifacts[0], category="text_generation")
    rows = poc.store.syscall_events(result.execution_id)
    assert [row["syscall"] for row in rows] == ["execve", "openat", "read", "close", "exit_group"]
    assert {row["pid"] for row in rows} == {42}
    assert [row["return_value"] for row in rows][:2] == ["0", "3"]
    assert "Sequence,PID,Timestamp,Syscall,Arguments,Return Value" in poc.export_csv(result.execution_id)
    with ZipFile(__import__("io").BytesIO(poc.export_xlsx(result.execution_id))) as workbook:
        assert "xl/worksheets/sheet1.xml" in workbook.namelist()
    with sqlite3.connect(tmp_path / "traces.sqlite") as connection:
        assert connection.execute("SELECT count(*) FROM executions").fetchone()[0] == 1


def test_phase6a_trace_reloads_after_manager_and_sandbox_are_gone(model_artifacts, tmp_path):
    database = tmp_path / "persistent.sqlite"
    poc = ModelCage(database, tracer=FakeTracer())
    result = poc.execute_model(model_artifacts[0], category="text_generation")

    reloaded = ModelCage(database, tracer=FakeTracer())
    trace = reloaded.get_trace(result.execution_id)
    assert trace.execution_id == result.execution_id
    assert trace.syscalls[0].execution_id == result.execution_id


def test_phase6a_staging_rejects_traversal():
    runtime = DockerRuntime(client=Mock())
    with pytest.raises(DockerRuntimeError, match="under /tmp/modelcage"):
        runtime.stage_files("container", {"modelcage/../escape": b"x"})


def test_phase6a_syscall_schema_preserves_order_and_runner_pid():
    collector = TelemetryCollector()
    trace = collector.start("sandbox", "model.pkl")
    collector.add_strace_output(
        trace,
        "1700000000.001 execve(\"/tmp/model_runner.py\", [\"python3\"], 0x0) = 0\n"
        "1700000000.002 openat(AT_FDCWD, \"/tmp/model.pkl\", O_RDONLY) = 3\n",
        default_pid=77,
    )
    assert [event.order for event in trace.syscalls] == [1, 2]
    assert {event.pid for event in trace.syscalls} == {77}
    assert [event.return_value for event in trace.syscalls] == ["0", "3"]
    assert all(event.execution_id == trace.execution_id for event in trace.syscalls)


def test_phase6a_malicious_test_artifact_is_pickle_based(model_artifacts):
    assert any(op.name == "REDUCE" for op, _, _ in pickletools.genops(model_artifacts[1].read_bytes()))


@pytest.mark.integration
def test_real_strace_capture(model_artifacts, tmp_path):
    """Real Docker + strace runner: both runs captured, files written, containers gone."""
    try:
        poc = ModelCage(tmp_path / "live-traces.sqlite")
        poc.tracer.runtime
    except DockerRuntimeError as error:
        pytest.skip(f"Docker daemon unavailable: {error}")
    benign = poc.execute_model(model_artifacts[0], category="text_generation")
    marker = poc.execute_model(model_artifacts[1], category="feature_extraction")
    for result, category in ((benign, "text_generation"), (marker, "feature_extraction")):
        trace = poc.get_trace(result.execution_id)
        assert trace.capture_status == "captured" and trace.syscalls
        assert trace.syscalls[0].name == "execve"
        root = poc.policy_store.root
        assert "execve(" in (root / "raw" / category / f"{result.execution_id}_logs.log").read_text()
        assert "total" in (root / "raw" / category / f"{result.execution_id}_count.log").read_text()
        assert json.loads((root / "metadata" / f"{result.execution_id}.json").read_text())["task_category"] == category
    names = poc.tracer.runtime.client.containers.list(all=True, filters={"ancestor": "modelcage-strace-runner:v2"})
    assert names == []
