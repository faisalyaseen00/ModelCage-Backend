"""Controlled pickle execution: quarantine, category check, strace capture, datasets."""

from pathlib import Path
from dataclasses import replace
import json

from .categories import identify_category, CategoryAssignment, VALID_CATEGORY_STATUSES
from .observations import observe
from .raw_events import PolicyEventStore
from .telemetry import ExecutionTrace, SyscallEvent, utc_timestamp

from .analysis import DynamicAnalyzer, IMAGE as RUNNER_IMAGE, TIMEOUT as TRACE_TIMEOUT
from .execution_events import ExecutionEvents
from .instrumentation import (
    InstrumentationInputError,
    ModelCategory,
    ModelMetadata,
    require_category,
)
from .model_runner import MODEL_SUFFIXES, loading_failure
from .models import CommandResult
from .policy import EXECUTION_PROFILE
from .quarantine import QuarantineError, QuarantineStore
from . import strace_features
from .storage import TraceStore

EVENT_SOURCE = "strace"
# timeout --preserve-status reports the TERM/KILL signal status.
TIMEOUT_EXIT_CODES = {124, 137, 143}


class ModelInputError(ValueError):
    """Raised for unsupported or unsafe model input paths."""


class ModelCage:
    """Execute a pickle only through the strace runner, traced with strace."""

    def __init__(
        self,
        database_path: str = "modelcage.sqlite",
        tracer: DynamicAnalyzer | None = None,
        quarantine_path: str | Path | None = None,
        raw_events_path: str | Path | None = None,
        observation_policy=None,
    ):
        self.store = TraceStore(database_path)
        database = Path(database_path)
        self.tracer = tracer or DynamicAnalyzer(workspace=database.parent / "data" / "scans")
        self.events = ExecutionEvents(database.parent / "data" / "progress")
        self.observation_policy = observation_policy
        self.policy_store = PolicyEventStore(Path(raw_events_path).parent if raw_events_path else database.parent / "data")
        self.quarantine = QuarantineStore(
            quarantine_path if quarantine_path is not None else database.parent / "quarantine"
        )

    def execute_model(self, model_path, category=None, *, analysis_id=None, manifest=None,
                      collection_context=None, original_filename=None, expected_sha256=None):
        analysis_id = analysis_id or self.events.begin(category=category)
        if self.events.snapshot(analysis_id)["stage"] != "requested":
            raise ValueError("Analysis has already started")

        def emit(stage, message, **fields):
            return self.events.publish(analysis_id, stage, message, **fields)

        run = result = model_metadata = quarantined = None
        failure = None
        status = "failed"
        capture_status = "not_started"
        cleanup_status = "not_needed"
        assignment = CategoryAssignment(None, "none", "unclassified")
        started = utc_timestamp()
        counts, calls, records = {}, [], []
        reason = None
        identity_registered = False
        try:
            source = Path(model_path)
            suffix = source.suffix.lower()
            if suffix not in MODEL_SUFFIXES:
                raise ModelInputError("ModelCage accepts only .pkl, .pickle, .bin, .pt and .pth files.")
            hashing_status = "enabled" if self.quarantine.hashing_enabled else "paused"
            emit("identifying",
                 "Calculating model SHA-256 and quarantining input" if self.quarantine.hashing_enabled
                 else "Hashing paused; quarantining a fresh upload copy",
                 hashing_status=hashing_status)
            try:
                if expected_sha256 is None and isinstance(manifest, dict):
                    expected_sha256 = manifest.get('sha256')
                quarantined = self.quarantine.quarantine(source, expected_sha256=expected_sha256)
            except QuarantineError as error:
                raise ModelInputError(str(error)) from error
            emit("identified", "Model bytes quarantined and SHA-256 identified" if quarantined.sha256 else "Model bytes quarantined without hashing",
                 model_sha256=quarantined.sha256, size_bytes=quarantined.size_bytes,
                 quarantine_reused=quarantined.reused,
                 hashing_status="calculated" if quarantined.sha256 else "paused")
            if quarantined.sha256 is not None:
                self.store.identify(quarantined, analysis_id, original_filename or source.name, started)
                identity_registered = True
            # Inspect precisely the verified bytes that will be sent to the sandbox.
            payload = quarantined.read_verified_bytes()
            emit("identity_verified", "Quarantine bytes verified before sandbox execution",
                 identity_verified=quarantined.sha256 is not None)
            assignment = identify_category(payload, category, manifest)
            emit("category_validated", assignment.metadata['category_reason'], **assignment.to_dict(),
                 model_sha256=quarantined.sha256,
                 hashing_status="calculated" if quarantined.sha256 is not None else "paused")
            if assignment.validation_status not in VALID_CATEGORY_STATUSES:
                status = "pending_review"
                reason = assignment.metadata['category_reason']
                emit("category_review", reason, level="WARNING")
            else:
                model_metadata = ModelMetadata(quarantined.sha256, original_filename or quarantined.original_name,
                                               suffix, require_category(assignment.task_category))
                emit("creating", "Creating disposable runc sandbox (no network, read-only, no capabilities) for strace")
                cleanup_status = "pending"

                def progress(stage, message, **fields):
                    emit(stage, message, **fields)
                    if stage == "tracing_counts":
                        emit("capturing", "Run 1/2 finished; full strace log retrieved, container destroyed")

                run = self.tracer.trace_pair(payload, suffix, progress)
                cleanup_status = "destroyed"  # each run's container is removed in a finally block
                counts = strace_features.parse_counts(run["count_log"])
                calls = strace_features.parse_log(run["log"])
                records = strace_features.events(calls, analysis_id)
                exit_code = run["exit_code"]
                emit("capturing", f"Syscall entries received: {sum(counts.values())}",
                     event_count=sum(counts.values()))
                if exit_code in TIMEOUT_EXIT_CODES or run["log_exit_code"] in TIMEOUT_EXIT_CODES:
                    status, reason = "timed_out", f"Model load exceeded the {TRACE_TIMEOUT} s trace timeout"
                elif exit_code == 0:
                    status = "succeeded"
                else:
                    reason = loading_failure(run.get("output", ""), exit_code)
                capture_status = ("captured" if counts and calls else "partial" if counts or calls else "empty")
                if status == "timed_out" and capture_status == "captured":
                    capture_status = "partial"
                if capture_status != "captured" and status == "succeeded":
                    status = "incomplete"
                result = CommandResult(exit_code=exit_code, output=run.get("output", ""),
                                       execution_id=analysis_id, capture_status=capture_status)
                emit("workload_completed" if exit_code == 0 else "workload_failed",
                     "Model load finished in both strace runs" if exit_code == 0 else reason,
                     exit_code=exit_code, failure_reason=reason, level="INFO" if exit_code == 0 else "WARNING")
                emit("capture_stopped", "strace collection finished", capture_status=capture_status,
                     event_count=sum(counts.values()), record_count=len(calls), reported_losses=0)
                emit("destroyed", "Disposable sandboxes destroyed", cleanup_status=cleanup_status)
        except Exception as error:
            failure = error
            status = "failed"
            if cleanup_status == "pending":
                cleanup_status = "destroyed"  # the tracer removes its container on every path
            reason = str(error) if isinstance(error, (ModelInputError, QuarantineError)) else (
                f"{type(error).__name__}: {str(error)[:300]}")
            emit("operation_failed", reason, level="ERROR", capture_status=capture_status, failure_reason=reason,
                 cleanup_status=cleanup_status)
        finally:
            observations = []
            try:
                observations = observe(records, self.observation_policy)
                for observation in observations[:100]:
                    emit("observation", observation["reason_code"], observation=observation)
                if len(observations) > 100:
                    emit("observations_batched", "Additional observations retained in the observation artifact")
                emit("storing", "Saving strace logs, feature row and metadata")
                metadata = dict(analysis_id=analysis_id, sandbox_id=None, runtime="runc", event_source=EVENT_SOURCE,
                    filename=original_filename or (quarantined.original_name if quarantined else source.name),
                    artifact_format=source.suffix.lower(), execution_profile=EXECUTION_PROFILE,
                    runner_image=RUNNER_IMAGE, collection=collection_context or {},
                    runtime_verified=run is not None, strace_verified=bool(counts),
                    model_sha256=quarantined.sha256 if quarantined else None,
                    hash_algorithm="sha256" if quarantined and quarantined.sha256 else None,
                    size_bytes=quarantined.size_bytes if quarantined else None,
                    quarantined_file=str(quarantined.path) if quarantined else None,
                    quarantine_reused=quarantined.reused if quarantined else False,
                    identity_verified=self.events.snapshot(analysis_id).get('identity_verified', False),
                    hashing_status="calculated" if quarantined and quarantined.sha256 is not None else "paused" if not self.quarantine.hashing_enabled else "not_calculated",
                    start_time=started, end_time=utc_timestamp(), status=status, capture_status=capture_status,
                    exit_code=result.exit_code if result is not None else None,
                    cleanup_status=cleanup_status, failure_reason=reason, observation_count=len(observations),
                    event_count=sum(counts.values()), record_count=len(calls), reported_losses=0 if run else None,
                    trace_summary=strace_features.summary(counts, calls) if run else {})
                if run is not None and model_metadata is not None:
                    trace = ExecutionTrace(analysis_id, "modelcage-runc", quarantined.sha256, started,
                                           end_time=metadata["end_time"], exit_code=result.exit_code,
                                           termination_reason="timeout" if status == "timed_out" else
                                           "completed" if result.exit_code == 0 else "non_zero_exit",
                                           timed_out=status == "timed_out", event_source=EVENT_SOURCE,
                                           capture_status=capture_status)
                    trace.syscalls = [SyscallEvent(i + 1, metadata["end_time"], name, pid=pid, arguments=arguments,
                                                   return_value=value, execution_id=analysis_id)
                                      for i, (pid, name, arguments, value) in enumerate(calls)]
                    self.store.save(trace, model=model_metadata)
                self.policy_store.finalize(analysis_id, assignment, run, metadata, observations)
                from .datasets import DatasetBuilder
                DatasetBuilder(self.policy_store.root).build()
                emit("features_stored", "Category syscall feature CSVs and metadata CSV saved",
                     feature_directory=str(self.policy_store.root / 'features'),
                     frequency_directory=str(self.policy_store.root / 'frequencies'),
                     metadata_csv=str(self.policy_store.root / 'metadata.csv'))
                emit("stored", "Immutable artifacts and metadata saved", storage_status="saved",
                     observation_count=len(observations))
            except Exception as error:
                failure = failure or error
                status = "failed"
                emit("storage_failed", "Artifact publication failed", level="ERROR", storage_status="failed")
            if identity_registered:
                try:
                    self.store.finish_identification(analysis_id, assignment=assignment,
                        details={**assignment.metadata, **(collection_context or {})}, status=status,
                        capture_status=capture_status, completed_at=utc_timestamp())
                except Exception as error:
                    failure = failure or error
                    status = "failed"
                    emit("registry_failed", "Unable to save model registry outcome", level="ERROR", storage_status="failed")
            emit("finalized", f"Analysis finalized: {status}", status=status, capture_status=capture_status,
                 level="INFO" if status == "succeeded" else "WARNING")
        if failure:
            raise failure
        return replace(result, capture_status=capture_status) if result is not None else None

    def health(self) -> dict[str, int | str]:
        """Return a non-sensitive service status for local orchestration checks."""
        return {
            "service": "modelcage",
            "status": "ok",
            "active_analyses": self.events.active_count(),
        }

    def get_trace(self, execution_id: str):
        return self.store.load(execution_id)

    def export_csv(self, execution_id: str) -> str:
        return self.store.export_csv(execution_id)

    def export_xlsx(self, execution_id: str) -> bytes:
        return self.store.export_xlsx(execution_id)


_default_modelcage: ModelCage | None = None


def _default() -> ModelCage:
    global _default_modelcage
    if _default_modelcage is None:
        _default_modelcage = ModelCage()
    return _default_modelcage


def execute_model(model_path: str | Path, category: str | ModelCategory | None = None):
    """Execute one approved pickle through the process-wide default facade."""
    return _default().execute_model(model_path, category)


def get_trace(execution_id: str):
    return _default().get_trace(execution_id)


def export_csv(execution_id: str) -> str:
    return _default().export_csv(execution_id)


def export_xlsx(execution_id: str) -> bytes:
    return _default().export_xlsx(execution_id)
