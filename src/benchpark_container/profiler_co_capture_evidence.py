# SPDX-License-Identifier: Apache-2.0
"""Owner verification of all members of a composed capture."""
import json
import subprocess
import sys
from pathlib import Path

from .util import ValidationError, execution_environment, identity
from .profiler_interop import inspect_capture, _file, _load
from .profiler_co_capture import verify_composed_binding
from .profiler_co_capture_approval import (
    _read_request, _read, _validate_local_plan, _validate_workload, _resolve_approval)


def verify_co_capture_evidence(spec, resources, attempt, prepared):
    """Read-only verification before registering any capture reference."""
    attempt = Path(attempt).resolve()
    selection,layout = verify_composed_binding(spec,resources)
    launch = prepared["launch"]
    primary = launch["primary_capture_id"]
    policy = spec["profiler"]["co_capture"]["policy"]

    if Path(prepared["host_launch"]) != (
            attempt/"profiler-prepared/.co-capture/launch.json"):
        raise ValidationError("Foreign composed attempt")

    pending = _read_request(
        prepared,spec,allow_existing_response=True)
    if pending is None:
        raise ValidationError("Missing Owner approval request")
    request,plan,path = pending
    _validate_local_plan(plan,launch,layout,spec)
    _validate_workload(plan,launch)

    approval = {"schema_version":1,
        "kind":"benchpark-profiler-co-capture-approval",
        "decision":"APPROVED","plan_sha256":identity(plan),
        "jobs_sha256":launch["jobs_sha256"],
        "max_local_workload_invocations":1,
        "allow_overlapping_system":policy["allow_overlapping_system"]}
    expected = {"schema_version":1,
        "kind":"benchpark-profiler-owner-approval-response",
        "request_sha256":identity(request),"decision":"APPROVED",
        "approval":approval,"approval_sha256":identity(approval)}
    decision=_resolve_approval(selection,launch,plan,policy)
    if identity(decision) != identity({"decision":"APPROVED","approval":approval}):
        raise ValidationError("Owner approval readback differs")
    response = _read(attempt,path.relative_to(attempt).as_posix())
    if identity(response) != identity(expected):
        raise ValidationError("Owner approval evidence differs")

    entries = {e["capture_id"]:e for e in layout["captures"]}
    jobs = launch["jobs"]
    decorations = prepared["decorations"]
    if set(entries)!=set(jobs) or set(jobs)!=set(decorations):
        raise ValidationError("Composed capture membership differs")

    records = {}
    for cid,entry in entries.items():
        d = decorations[cid]
        job = jobs[cid]
        if (identity(d.job) != identity(job) or d.job_sha256 != identity(job)
                or Path(d.host_job)!=attempt/"profiler-prepared"/cid/"job.json"
                or Path(d.host_output)!=attempt/"profiler"/cid
                or job["context"]["attempt_id"]!=attempt.name):
            raise ValidationError("Foreign capture decoration")

        obs = inspect_capture(d)
        if (obs["accepted"] is not True
                or obs["profiling_status"]!="COLLECTED"
                or obs["request_sha256"]!=entry["request_sha256"]
                or identity(obs["requested"])!=entry["request_sha256"]
                or obs["owner_command_sha256"]!=job["command_sha256"]
                or obs["owner_script_sha256"]!=job["command"]["sha256"]):
            raise ValidationError("Incomplete or foreign capture evidence")
        records[cid] = obs

    a = records[primary]
    if (a.get("co_capture_status")!="COMPLETED"
            or a["co_capture"]["plan_sha256"]!=identity(plan)
            or a["co_capture"]["approval_sha256"]!=identity(approval)):
        raise ValidationError("Primary group differs from Owner approval")

    verify_group_relationships(
        selection,layout,attempt,primary,records)

    return {"status":"VERIFIED",
        "observations":records,
        "primary_capture_id":primary,
        "jobs_sha256":launch["jobs_sha256"],
        "request_sha256":identity(request),
        "response_sha256":identity(response)}


_GROUP_VERIFY = """
import sys,json
from pathlib import Path
sys.path.insert(0,sys.argv[1])
from benchpark_profiler.co_capture_evidence import verify_co_capture_group
from benchpark_profiler.common import fail

root=Path(sys.argv[2])
primary=sys.argv[3]
records=json.load(sys.stdin)

def read_verified(path):
    path=Path(path)
    if path.parent!=root or path.name not in records:
        fail("FOREIGN_CAPTURE","Unexpected group observation")
    return records[path.name]

result=verify_co_capture_group(
    root/primary,records[primary],read_verified)
if set(result)!=set(records)-{primary}:
    fail("CAPTURE_INCOMPLETE","Group membership differs")
print("VERIFIED")
"""


def verify_group_relationships(selection,layout,attempt,primary,records):
    worker=_file(selection,
        f'cases/{layout["case_id"]}/{primary}/runtime/worker.pyz')
    result=subprocess.run(
        [sys.executable,"-I","-S","-B","-c",_GROUP_VERIFY,
         str(worker),str(Path(attempt)/"profiler"),primary],
        input=json.dumps(records),
        env=execution_environment(), capture_output=True,text=True,timeout=60)
    if result.returncode or result.stdout.strip()!="VERIFIED":
        raise ValidationError("Composed evidence verification failed: "+
                              result.stderr[-2000:])


def collect_co_capture(spec, resources, attempt, record, prepared, *,
                       expected_approval=None):
    """Register a verified composed group without partial CER mutation."""
    from copy import deepcopy
    from .profiler_interop import _collect_capture
    from .cer.evidence import validate_files

    attempt = Path(attempt).resolve()
    if record["attempt_id"] != attempt.name:
        raise ValidationError("Foreign Owner attempt")
    if (attempt/"cer.json").exists():
        raise ValidationError("Cannot modify sealed CER")

    verified = verify_co_capture_evidence(
        spec,resources,attempt,prepared)
    if expected_approval is not None:
        if (expected_approval.get("decision") != "APPROVED"
                or expected_approval.get("request_sha256") != verified["request_sha256"]
                or expected_approval.get("response_sha256") != verified["response_sha256"]):
            raise ValidationError("Final evidence differs from Owner response")
    primary = verified["primary_capture_id"]
    observations = verified["observations"]

    candidate = deepcopy(record)
    if candidate["observed"].get("profiler",{}).get("captures"):
        raise ValidationError("Profiler evidence already registered")

    references = {}
    channel = (
        "profiler-prepared/.co-capture/launch.json",
        "profiler-prepared/.co-capture/response.json",
    )

    for cid,obs in observations.items():
        d = prepared["decorations"][cid]
        references[cid] = _collect_capture(
            attempt,candidate,d,expected_observation=obs,
            owner_paths=channel if cid==primary else ())

    registered = candidate["observed"]["profiler"]["captures"]
    if identity(registered) != identity(references):
        raise ValidationError("CER capture membership differs")

    group = {
        "schema_version":1,
        "status":"VERIFIED",
        "primary_capture_id":primary,
        "capture_ids":sorted(references),
        "logical_workload_invocations":1,
        "jobs_sha256":verified["jobs_sha256"],
        "request_sha256":verified["request_sha256"],
        "response_sha256":verified["response_sha256"],
        "launch_sha256":prepared["launch_sha256"],
        "plan_sha256":observations[primary]["co_capture"]["plan_sha256"],
    }

    # Keep the pending Owner reference independent of the mutable CER.
    candidate["observed"]["profiler"]["co_capture"] = deepcopy(group)

    paths = set(channel)
    for item in candidate["evidence_references"]:
        scope = item.get("scope",{})
        if (item.get("owner")=="profiler"
                and scope.get("capture_id") in references):
            paths.update(item["files"])

    validate_files(attempt,{p:candidate["files"][p] for p in paths})

    record.clear()
    record.update(candidate)

    return {"group":group,"references":references,
            "workload":observations[primary]["workload"]}


def link_co_capture(attempt, prepared, registration, *, receipt_directory):
    """Finalize independent receipts against one sealed Owner CER."""
    from .profiler_interop import (
        _validate_link_ownership, _validate_link_membership, link_capture)
    from .cer.evidence import validate_files
    from .util import sha256

    root = Path(attempt).resolve()
    cer = _file(root,"cer.json")
    checksum = sha256(cer)
    sealed = _load(cer)
    unsigned = dict(sealed)
    if unsigned.pop("record_sha256",None)!=identity(unsigned):
        raise ValidationError("Invalid sealed CER identity")

    profiler = sealed["observed"]["profiler"]
    references = registration["references"]
    group = registration["group"]

    if (identity(profiler["captures"]) != identity(references)
            or identity(profiler["co_capture"]) != identity(group)
            or set(references)!=set(prepared["decorations"])
            or sorted(references)!=group["capture_ids"]):
        raise ValidationError("Sealed composed membership differs")

    files = set()
    for cid,reference in references.items():
        d = prepared["decorations"][cid]
        _validate_link_ownership(root,d,reference)
        files.update(_validate_link_membership(sealed,reference,cid))

    required = {
        "profiler-prepared/.co-capture/launch.json",
        "profiler-prepared/.co-capture/response.json",
    }
    if not required<=files:
        raise ValidationError("Owner approval evidence not registered")

    validate_files(root,{p:sealed["files"][p] for p in files})

    pending = _read_request(prepared, sealed["resolved"], allow_existing_response=True)
    if pending is None:
        raise ValidationError("Missing Owner approval request")
    request, plan, path = pending
    response = _read(root, path.relative_to(root).as_posix())
    launch = prepared["launch"]
    expected = {
        "schema_version": 1, "status": "VERIFIED", "capture_ids": sorted(launch["jobs"]),
        "logical_workload_invocations": 1, "primary_capture_id": launch["primary_capture_id"],
        "jobs_sha256": launch["jobs_sha256"], "launch_sha256": prepared["launch_sha256"],
        "plan_sha256": identity(plan), "request_sha256": identity(request),
        "response_sha256": identity(response),
    }
    if (identity(group) != identity(expected) or response.get("decision") != "APPROVED"
            or response.get("request_sha256") != expected["request_sha256"]):
        raise ValidationError("Sealed composed membership differs from approval")

    if sha256(cer)!=checksum:
        raise ValidationError("CER changed before link publication")

    links = {}
    for cid,reference in references.items():
        links[cid] = link_capture(
            root,prepared["decorations"][cid],reference,
            receipt_directory=receipt_directory)

    if sha256(cer)!=checksum:
        raise ValidationError("CER changed during link publication")

    return {"status":"LINKED","cer_sha256":checksum,"links":links}


def retain_failed_co_capture(attempt, record, prepared):
    """Retain failed group evidence without claiming capture membership."""
    from datetime import datetime, timezone
    from .util import sha256
    from .cer.evidence import EvidenceContribution, register_evidence

    root = Path(attempt).resolve()
    if record["attempt_id"] != root.name:
        raise ValidationError("Foreign failed composed attempt")
    if record.get("observed",{}).get("profiler",{}).get("captures"):
        raise ValidationError("Cannot register failure over verified captures")

    launch = prepared["launch"]
    primary = launch["primary_capture_id"]
    diagnostic = {
        "status":"UNVERIFIED_GROUP",
        "primary_capture_id":primary,
        "expected_capture_ids":sorted(launch["jobs"]),
        "launch_sha256":prepared["launch_sha256"],
        "primary_observation":"UNAVAILABLE_OR_INVALID",
    }

    try:
        obs = inspect_capture(prepared["decorations"][primary])
        diagnostic["primary_observation"] = "VERIFIED_LOCAL"
        diagnostic["primary_profiling_status"] = obs["profiling_status"]
        diagnostic["workload"] = obs.get("workload",{})
    except Exception as exc:
        diagnostic["primary_observation_error"] = type(exc).__name__

    files = {}
    for name in ("profiler-prepared","profiler"):
        directory = root/name
        if directory.is_symlink():
            raise ValidationError("Unsafe failed evidence root")
        for path in sorted(directory.rglob("*")):
            if path.is_symlink() or not path.resolve().is_relative_to(root):
                raise ValidationError("Unsafe failed capture evidence")
            if path.is_dir():
                continue
            if not path.is_file():
                raise ValidationError("Nonregular failed evidence")
            rel = path.relative_to(root).as_posix()
            files[rel] = {"sha256":sha256(path),"bytes":path.stat().st_size}
            if len(files)>10000:
                raise ValidationError("Failed evidence file limit exceeded")

    contribution = EvidenceContribution(
        owner="profiler",
        observed={"profiler":{"co_capture_failure":diagnostic}},
        files=files,
        scope={"attempt_id":root.name,"execution_plane":"container-inner",
               "capture_group":"failed"},
        captured_at=datetime.now(timezone.utc).isoformat())
    register_evidence(root,record,contribution)
    return diagnostic
