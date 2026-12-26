# SPDX-License-Identifier: Apache-2.0
"""Owner-side group capture verification, without provider dependencies."""
from pathlib import Path, PurePosixPath
import re
from .util import ValidationError, identity
from .profiler_interop import (
    Decoration, _file, _load, _inspect_capture, _capture_reference,
    _validate_link_membership, _link_record, _gpu_capture_context,
    parallel_gpu_context,
)


def verify_group_capture(attempt, child, spec, shared_environment):
    """Called after the coordinator has verified all Child CER files."""
    attempt = Path(attempt).resolve()
    expected = spec["profiler"]
    mapping = child["observed"]["execution_mapping"]
    from .profiler_interop import capture_selection_record

    decision = capture_selection_record(spec, mapping["task_rank"])
    if decision is not None:
        observed = child["observed"]
        if identity(observed.get("profiler_rank_selection")) != identity(decision):
            raise ValidationError("Group capture rank decision mismatch")

        if not decision["selected"]:
            if "profiler" in observed or "profiler_launch" in observed:
                raise ValidationError("Unexpected nonselected rank capture")
            if any(r.get("owner") == "profiler"
                   for r in child.get("evidence_references", [])):
                raise ValidationError("Unexpected nonselected rank evidence")
            if any(k.startswith(("profiler/", "profiler-prepared/"))
                   for k in child.get("files", {})):
                raise ValidationError("Unexpected nonselected rank files")
            for path in (attempt/"profiler", attempt/"profiler-prepared",
                         attempt.parent/"profiler-links"/attempt.name):
                if path.exists() or path.is_symlink():
                    raise ValidationError("Unexpected nonselected rank artifacts")
            return {
                "capture_status": "NOT_SELECTED",
                "accepted": None,
                "link_status": "NOT_APPLICABLE",
                "selection": decision,
            }, None

    capture = expected["capture_id"]
    j = _file(attempt, f"profiler-prepared/{capture}/job.json")
    job = _load(j)
    ctx = job["context"]

    from .profiler_interop import _workload_context

    fields = {
        "rank_id": str(mapping["task_rank"]),
        "node_id": mapping["node_id"],
        "attempt_id": child["attempt_id"],
        "capture_id": capture,
        "executable_id": expected["executable_id"],
        "image_identity": child["observed"]["image"]["identity"],
        **_workload_context(spec),
        "benchmark_parameters": spec.get("parameters", {}),
        "execution_plane": "container-inner",
    }

    if any(identity(ctx.get(k)) != identity(v) for k, v in fields.items()):
        raise ValidationError("Group capture execution context mismatch")

    backend = spec["runtime"].get("gpu", "none")
    allocation = parallel_gpu_context(
        spec, shared_environment, mapping["task_rank"])
    if allocation is None:
        allocation = _gpu_capture_context(backend, None)

    if any(identity(ctx.get(k)) != identity(v) for k, v in allocation.items()):
        raise ValidationError("Group capture allocation mismatch")

    output = attempt / "profiler" / capture
    decoration = Decoration([], job, str(j), str(output), identity(job))
    obs = _inspect_capture(decoration, verified_files=child["files"])
    ref = _capture_reference(decoration, obs)

    cfg = ref["configuration"]
    if (cfg["bundle_manifest_sha256"] != expected["manifest_sha256"]
            or cfg["request_sha256"] != expected["request_sha256"]
            or identity(obs.get("requested", {})) != expected["request_sha256"]):
        raise ValidationError("Group capture configuration mismatch")

    registered = _validate_link_membership(child, ref, capture)
    paths = {j.relative_to(attempt).as_posix()}
    paths.update(p.relative_to(attempt).as_posix()
                 for p in output.rglob("*") if p.is_file())
    if paths != set(registered):
        raise ValidationError("Group capture evidence membership mismatch")

    workload = obs["workload"]
    accepted = (
        ref["accepted"] is True
        and ref["profiling_status"] == "COLLECTED"
        and workload["status"] == "COMPLETED"
        and workload["invocations"] == 1
        and workload["exit_codes"] == [0]
    )
    result = {
        "capture_status": "VERIFIED",
        "capture": ref,
        "accepted": accepted,
        "workload_status": workload["status"],
        "profiling_status": ref["profiling_status"],
        "link_status": "PENDING",
    }

    relative = f"profiler-links/{attempt.name}/{capture}.json"
    receipt = attempt.parent / relative
    if not receipt.exists() and not receipt.is_symlink():
        return result, None

    try:
        receipt = _file(attempt.parent, relative)
        payload = _link_record(attempt, attempt/"cer.json", decoration, ref)
        if identity(_load(receipt)) != identity(payload):
            raise ValidationError("Group Profiler link payload mismatch")
    except (ValidationError, OSError, ValueError) as exc:
        result.update(link_status="INVALID", link_error=str(exc))
        return result, None

    result["link_status"] = "VERIFIED"
    return result, receipt


def _receipt_path(detail):
    """Check the reference made by the coordinator after file verification."""
    ref = detail.get("receipt")
    if (not isinstance(ref, dict) or set(ref) != {"path", "sha256", "bytes"}
            or not isinstance(ref["path"], str) or not ref["path"] or "\x00" in ref["path"]
            or type(ref["bytes"]) is not int or ref["bytes"] <= 0
            or not isinstance(ref["sha256"], str) or not re.fullmatch("[0-9a-f]{64}", ref["sha256"])):
        return None
    path = PurePosixPath(ref["path"])
    if not path.parts or path.is_absolute() or ".." in path.parts or str(path) != ref["path"]:
        return None
    return ref["path"]


def summarize_rank_captures(spec, members):
    """Aggregate exact selected capture coverage, not all task captures."""
    from .profiler_interop import capture_rank_selected, capture_selection_record

    tasks = range(spec["parallel"]["tasks"])
    seen = set()
    selected = []
    coverage = True
    for member in members:
        rank = member.get("task_rank")
        if type(rank) is not int or rank not in tasks or rank in seen:
            coverage = False
            continue
        seen.add(rank)
        detail = member.get("profiler_evidence")
        if not isinstance(detail, dict):
            coverage = False
            continue
        if capture_rank_selected(spec, rank):
            selected.append(detail)
            if detail.get("capture_status") != "VERIFIED":
                coverage = False
        elif (detail.get("capture_status") != "NOT_SELECTED"
              or "accepted" not in detail
              or detail["accepted"] is not None
              or detail.get("link_status") != "NOT_APPLICABLE"
              or identity(detail.get("selection")) != identity(capture_selection_record(spec, rank))
              or "receipt" in detail or "capture" in detail):
            coverage = False

    coverage = coverage and len(seen) == len(tasks) and bool(selected)
    links = [d.get("link_status") for d in selected]
    states = [d.get("workload_status") for d in selected]

    receipts = [_receipt_path(d) for d in selected if d.get("link_status") == "VERIFIED"]
    valid_receipts = None not in receipts and len(set(receipts)) == len(receipts)
    provenance = "INCOMPLETE"
    if "INVALID" in links:
        provenance = "INVALID"
    elif coverage and valid_receipts and len(receipts) == len(selected):
        provenance = "VERIFIED"
    elif coverage and valid_receipts and "PENDING" in links and all(
            state in ("VERIFIED", "PENDING") for state in links):
        provenance = "PENDING"

    return {
        "profiler_validation": "verified" if coverage and all(
            d.get("accepted") is True
            and d.get("workload_status") == "COMPLETED"
            and d.get("profiling_status") == "COLLECTED" for d in selected) else "failed",
        "profiler_provenance": provenance,
        "profiler_workload_status": (
            "FAILED" if "FAILED" in states
            else "COMPLETED" if coverage and all(
                state == "COMPLETED" for state in states)
            else "UNKNOWN"),
    }
