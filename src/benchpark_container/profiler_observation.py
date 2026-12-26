# SPDX-License-Identifier: Apache-2.0
"""Cross-check the worker's summary against owner and retained invocation records.

Only the wire contract is available in the node archive. Provider-specific
inspection belongs to the Profiler. A valid diagnostic is not a benchmark FoM.
"""
from pathlib import PurePosixPath

from .util import ValidationError, identity


# Profiler execution._run_capture permits workload-only success for these
# report failures, subject to explicit opt-out of required validation.
_OPTIONAL_REPORT_FAILURES = {
    "MISSING_REPORT", "EMPTY_REPORT", "CORRUPT_REPORT", "UNVERIFIED_REPORT", "NO_MATCH",
    "INSUFFICIENT_RECORDS", "COVERAGE_MISMATCH", "INCOMPLETE_TRACE", "INCOMPLETE_METRICS",
}


def _invocations(workload, names, read, argv):
    """Reconcile a claim of completion or benchmark failure with the worker shim."""
    count = workload.get("invocations")
    finished = workload.get("finished_invocations")
    codes = workload.get("exit_codes")
    if (type(count) is not int or count <= 0 or type(finished) is not int or count != finished
            or not isinstance(codes, list) or len(codes) != count
            or any(type(c) is not int for c in codes)):
        raise ValidationError("Invalid Profiler workload counts or codes")
    starts = sorted(name for name in names if name.startswith("workload/") and name.endswith(".started.json"))
    ends = {name for name in names if name.startswith("workload/") and name.endswith(".finished.json")}
    if len(starts) != count or len(ends) != count or not isinstance(argv, list) or not argv:
        raise ValidationError("Profiler workload differs from invocation records")
    for name, code in zip(starts, codes):
        token = name[len("workload/"):-len(".started.json")]
        end = f"workload/{token}.finished.json"
        if not token or "/" in token or end not in ends:
            raise ValidationError("Missing paired workload invocation")
        first, last = read(name), read(end)
        if (first.get("invocation_id") != token or last.get("invocation_id") != token
                or first.get("state") != "STARTED"
                or last.get("state") != ("COMPLETED" if code == 0 else "FAILED")
                or type(last.get("returncode")) is not int or last["returncode"] != code
                or first.get("argv") != argv or last.get("argv") != argv):
            raise ValidationError("Inconsistent workload invocation")
    return codes


def _passive(obs, names):
    workload = obs.get("workload")
    if (not isinstance(workload, dict) or workload.get("status") != "COMPLETED"
            or type(workload.get("invocations")) is not int or workload["invocations"] != 0
            or type(workload.get("finished_invocations")) is not int or workload["finished_invocations"] != 0
            or workload.get("exit_codes") != [] or obs.get("workload_effect") != "none"
            or not isinstance(obs.get("shared_workload"), dict) or "claim.json" in names
            or any(name.startswith("workload/") for name in names)):
        raise ValidationError("Invalid passive capture workload")


def _acceptance(obs, profile):
    checks = profile.get("validation")
    if not isinstance(checks, dict) or "finalization_error" in obs:
        raise ValidationError("Invalid Profiler acceptance policy")
    status, result = obs.get("status"), obs.get("profiling_status")
    if ((status == "COMPLETED" and result == "COLLECTED" and obs.get("artifact_status") == "READABLE")
            or (status == "UNVERIFIED" and result == "UNVERIFIED" and checks.get("allow_unverified") is True)
            or (status == "WORKLOAD_ONLY" and result in _OPTIONAL_REPORT_FAILURES
                and checks.get("required") is False)):
        return checks
    raise ValidationError("Inconsistent Profiler acceptance")


def verify_observation(obs, job, names, read):
    """Check a hash-verified observation; retain evidence of pre-launch failures."""
    if obs.get("measurement_kind") != "diagnostic" or obs.get("baseline_comparable") is not False:
        raise ValidationError("Profiler observations are diagnostic only")
    request = obs.get("requested")
    if obs["accepted"] or "request_sha256" in obs or "requested" in obs:
        if (not isinstance(request, dict) or not isinstance(request.get("profile"), dict)
                or identity(request) != obs.get("request_sha256")):
            raise ValidationError("Profiler request identity mismatch")
    if obs.get("capture_role") == "passive-telemetry":
        _passive(obs, names)
        if not obs["accepted"] or (obs.get("status"), obs.get("profiling_status")) != ("COMPLETED", "COLLECTED"):
            raise ValidationError("Invalid passive capture acceptance")
        return

    if "claim.json" not in names:
        raise ValidationError("Missing Profiler claim")
    claim = read("claim.json")
    if (identity(claim.get("context")) != identity(job["context"])
            or claim.get("started_at") != obs.get("started_at")):
        raise ValidationError("Foreign Profiler claim")
    failed = obs.get("profiling_status") == "WORKLOAD_FAILED"
    if not obs["accepted"] and not failed:
        return
    workload = obs.get("workload")
    if not isinstance(workload, dict):
        raise ValidationError("Missing Profiler workload")
    if obs["accepted"]:
        checks = _acceptance(obs, request["profile"])
        process = obs.get("profiler_process")
        if (not isinstance(process, dict) or process.get("termination") != "EXITED"
                or type(process.get("returncode")) is not int or process["returncode"] != 0):
            raise ValidationError("Profiler process did not exit successfully")
        if workload.get("status") != "COMPLETED":
            raise ValidationError("Profiler accepted an incomplete workload")
        if (workload.get("invocations") != 1 and
                (request.get("schema_version") == 3 or checks.get("allow_application_replay") is not True)):
            raise ValidationError("Profiler workload replay not authorized")
        if request.get("schema_version") == 3 and any(n.endswith(".rejected.json") for n in names if n.startswith("workload/")):
            raise ValidationError("Profiler workload invocation limit exceeded")

    argv = obs.get("workload_argv")
    if job.get("api_version") == 2:
        command = job["command"]
        if obs.get("owner_command_sha256") != identity(command):
            raise ValidationError("Profiler workload command identity mismatch")
        if command["kind"] == "script":
            path = str(PurePosixPath(job["owner_resource_root"]) / command["path"])
            if (obs.get("owner_script_sha256") != command["sha256"]
                    or argv != [*command["interpreter"], path, *command.get("args", [])]):
                raise ValidationError("Profiler workload script mismatch")
    codes = _invocations(workload, names, read, argv)
    if (failed and workload.get("status") != "FAILED") or any(c != 0 for c in codes) != failed:
        raise ValidationError("Profiler workload status contradicts exit codes")
