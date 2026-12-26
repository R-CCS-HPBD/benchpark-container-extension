# SPDX-License-Identifier: Apache-2.0
"""Owner-side validation of composed capture approval requests."""
import json
import subprocess
import sys
import time
from pathlib import Path, PurePosixPath

from .util import ValidationError, atomic_json, execution_environment, identity, strict_json
from .profiler_interop import _file, _load
from .profiler_co_capture import verify_composed_binding


def _read(root, relative):
    try:
        return _load(_file(root, relative))
    except (OSError, ValueError) as exc:
        raise ValidationError("Invalid approval record: "+relative) from exc


def _read_request(prepared, spec, *, allow_existing_response=False):
    launch = prepared["launch"]
    path = Path(prepared["host_launch"])
    attempt = path.parent.parent.parent
    channel = "profiler-prepared/.co-capture/"
    if path != attempt/channel/"launch.json" or path.resolve()!=path:
        raise ValidationError("Invalid Owner launch location")
    if (identity(launch)!=prepared["launch_sha256"]
            or identity(_read(attempt,channel+"launch.json")) != prepared["launch_sha256"]
            or identity(launch["jobs"])!=launch["jobs_sha256"]):
        raise ValidationError("Owner launch binding changed")

    response = attempt/channel/"response.json"
    if response.is_symlink() or (
            response.exists() and not allow_existing_response):
        raise ValidationError("Approval response already exists")

    g = spec["profiler"]["co_capture"]
    policy = g["policy"]
    if (launch["primary_capture_id"]!=policy["primary_capture_id"]
            or launch["approval_timeout_seconds"]!=policy["approval_timeout_seconds"]
            or launch["case_id"]!=g["case_id"]
            or launch["workload_identity"]!=g["workload_identity"]
            or launch["selection_index_sha256"]!=g["index_sha256"]):
        raise ValidationError("Launch differs from frozen Owner policy")

    primary = policy["primary_capture_id"]
    prefix = "profiler/"+primary+"/"
    request_path = attempt/prefix/"owner_approval_request.json"
    if not request_path.exists() and not request_path.is_symlink():
        return None

    for cid,job in launch["jobs"].items():
        if identity(_read(attempt,f"profiler-prepared/{cid}/job.json")) != identity(job):
            raise ValidationError("Prepared capture job changed")

    request = _read(attempt,prefix+"owner_approval_request.json")
    plan = _read(attempt,prefix+"co_capture_plan.json")
    expected = {
        "schema_version":1,
        "kind":"benchpark-profiler-owner-approval-request",
        "launch_sha256":prepared["launch_sha256"],
        "jobs_sha256":launch["jobs_sha256"],
        "plan_sha256":identity(plan)}
    if identity(request) != identity(expected):
        raise ValidationError("Approval request binding mismatch")

    return request,plan,response


def _validate_local_plan(plan, launch, layout, spec):
    fields = {"schema_version","kind","state","jobs_sha256",
              "layout","resources","capabilities","native_plan",
              "max_local_workload_invocations","lifecycle"}
    if (set(plan)!=fields or type(plan["schema_version"]) is not int or plan["schema_version"]!=1
            or plan["kind"]!="benchpark-profiler-local-co-capture-plan"
            or plan["state"]!="LOCAL_CANDIDATE"
            or plan["jobs_sha256"]!=launch["jobs_sha256"]
            or identity(plan["layout"]) != identity(layout)
            or type(plan["max_local_workload_invocations"]) is not int
            or plan["max_local_workload_invocations"]!=1
            or plan["lifecycle"]!=["probe","lock","approve","passive-start",
                                  "primary-capture","passive-stop","readback"]):
        raise ValidationError("Composed plan differs from Owner contract")

    from .profiler_interop import _gpu_capture_context
    if spec.get("parallel") is not None:
        raise ValidationError("Parallel composition pending")
    vendor=spec["runtime"]["gpu"]
    fields=("allocated_hip_uuids","allocated_cuda_uuids",
            "gpu_exclusive","node_exclusive")
    ctx=launch["jobs"][launch["primary_capture_id"]]["context"]
    allocation={k:ctx[k] for k in fields}
    expected=_gpu_capture_context(
        vendor,None if vendor=="none" else allocation)
    if identity(allocation) != identity(expected):
        raise ValidationError("Owner allocation differs")
    for job in launch["jobs"].values():
        if identity({k:job["context"][k] for k in fields}) != identity(expected):
            raise ValidationError("Composed allocation differs between captures")

    if not isinstance(plan["capabilities"], dict) or set(plan["capabilities"])!=set(launch["jobs"]):
        raise ValidationError("Unexpected capability scope")
    for cap in plan["capabilities"].values():
        if not isinstance(cap, dict) or not isinstance(cap.get("hardware"), dict):
            raise ValidationError("Invalid hardware capability scope")
        hw = cap["hardware"]
        if hw.get("vendor")=="none":
            if hw.get("gpu_devices")!=[]:
                raise ValidationError("Unexpected CPU probe devices")
        elif (vendor=="none" or hw.get("vendor")!=vendor
                or hw.get("gpu_status")!="AVAILABLE"
                or not isinstance(hw.get("gpu_devices"), list) or len(hw["gpu_devices"])!=1):
            raise ValidationError("GPU probe outside Owner admission")


def _validate_workload(plan, launch):
    """Initial CPU passthrough admission; not a native flag parser."""
    job = launch["jobs"][launch["primary_capture_id"]]
    ctx = job["context"]
    command = job["command"]
    if type(job["api_version"]) is not int or job["api_version"]!=2 or command["kind"]!="script":
        raise ValidationError("Owner script binding required")

    script = str(PurePosixPath(job["owner_resource_root"])/command["path"])
    expected = [
        ctx["python"],job["bundle_dir"]+"/runtime/workload.py",
        "--records",ctx["output_dir"]+"/workload",
        "--single-invocation","--",
        *command["interpreter"],script,*command["args"]]

    native = plan["native_plan"]
    gpu=bool(ctx.get("allocated_hip_uuids") or ctx.get("allocated_cuda_uuids"))
    if not isinstance(native, dict):
        raise ValidationError("Native launch environment differs")
    argv=native.get("argv")
    if not isinstance(argv,list) or native.get("env")!={}:
        raise ValidationError("Native launch environment differs")
    if gpu:
        if argv[-len(expected):]!=expected:
            raise ValidationError("Native launch differs from Owner workload")
    elif argv!=expected:
        raise ValidationError("CPU launch differs from approved Owner command")


_CHECK_RESOURCES = """
import json,sys
sys.path.insert(0,sys.argv[1])
from benchpark_profiler.co_capture_resources import resolve_co_capture_resources
from benchpark_profiler.co_capture_runtime import (
    approve_co_capture_plan,validate_local_gpu_launch)
from benchpark_profiler.common import digest, fail
x=json.load(sys.stdin)
launch,plan,policy=x["launch"],x["plan"],x["policy"]
resources=resolve_co_capture_resources(
    sys.argv[2],launch["selection_index_sha256"],
    case_id=launch["case_id"],
    workload_identity=launch["workload_identity"],
    primary_capture_id=launch["primary_capture_id"],
    capabilities=plan["capabilities"],
    context=launch["jobs"][launch["primary_capture_id"]]["context"])
if digest(resources) != digest(plan["resources"]):
    fail("PLAN_MISMATCH","Resource candidate differs")
validate_local_gpu_launch(
    sys.argv[2],plan["layout"],launch["jobs"],
    launch["primary_capture_id"],plan["capabilities"],plan["native_plan"])
overlap=resources["overlapping_collectors"]
if set(overlap)-{"system"}:
    fail("MEASUREMENT_PLAN_REQUIRED","Collector scope unresolved")
if overlap and not policy["allow_overlapping_system"]:
    print(json.dumps({"decision":"DENIED"}))
else:
    approval=approve_co_capture_plan(plan,
        expected_jobs_sha256=launch["jobs_sha256"],
        allow_overlapping_system=policy["allow_overlapping_system"])
    print(json.dumps({"decision":"APPROVED","approval":approval}))
"""


def _resolve_approval(selection, launch, plan, policy, *, timeout=60):
    primary=launch["primary_capture_id"]
    worker=_file(selection,
        f'cases/{launch["case_id"]}/{primary}/runtime/worker.pyz')
    result=subprocess.run(
        [sys.executable,"-I","-S","-B","-c",_CHECK_RESOURCES,
         str(worker),str(selection)],
        input=json.dumps({"launch":launch,"plan":plan,"policy":policy}),
        env=execution_environment(), capture_output=True,text=True,timeout=timeout)
    if result.returncode:
        raise ValidationError("Composed resource verification failed: "+
                              result.stderr[-2000:])
    try:
        response = strict_json(result.stdout)
    except (ValueError, RecursionError) as exc:
        raise ValidationError("Invalid approval decision") from exc
    if response=={"decision":"DENIED"}:
        return response

    expected={"schema_version":1,
        "kind":"benchpark-profiler-co-capture-approval",
        "decision":"APPROVED","plan_sha256":identity(plan),
        "jobs_sha256":launch["jobs_sha256"],
        "max_local_workload_invocations":1,
        "allow_overlapping_system":policy["allow_overlapping_system"]}
    if identity(response) != identity({"decision":"APPROVED","approval":expected}):
        raise ValidationError("Approval contract differs")
    return response


def _remaining(deadline, cancelled):
    if cancelled is not None and cancelled():
        raise ValidationError("Owner approval cancelled")
    if deadline is None:
        return 60
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise ValidationError("Owner approval deadline exceeded")
    return min(60, remaining)


def poll_co_capture_approval(prepared, spec, resources, *,
                            deadline=None, cancelled=None):
    """Nonwaiting Owner poll. Return None until a request is published."""
    _remaining(deadline,cancelled)
    pending=_read_request(prepared,spec)
    if pending is None:
        return None

    request,plan,path=pending
    launch=prepared["launch"]
    policy=spec["profiler"]["co_capture"]["policy"]
    if policy["approval_timeout_seconds"]>float(spec["timeout_seconds"]):
        raise ValidationError("Approval timeout exceeds Owner execution budget")

    approval_deadline=time.monotonic()+policy["approval_timeout_seconds"]
    deadline=min(deadline,approval_deadline) if deadline is not None else approval_deadline
    selection,layout=verify_composed_binding(spec,resources,
        verification_timeout=_remaining(deadline,cancelled))
    _validate_local_plan(plan,launch,layout,spec)
    _validate_workload(plan,launch)
    decision=_resolve_approval(selection,launch,plan,policy,
        timeout=_remaining(deadline,cancelled))

    response={"schema_version":1,
        "kind":"benchpark-profiler-owner-approval-response",
        "request_sha256":identity(request),
        "decision":decision["decision"]}
    if decision["decision"]=="APPROVED":
        response["approval"]=decision["approval"]
        response["approval_sha256"]=identity(decision["approval"])

    # Resource verification can run for seconds. Never acknowledge a
    # different request, plan or prepared job that arrived during that time.
    current = _read_request(prepared, spec)
    if (current is None or current[2] != path or identity(current[0]) != identity(request)
            or identity(current[1]) != identity(plan)):
        raise ValidationError("Approval request changed during verification")
    _remaining(deadline,cancelled)
    try:
        atomic_json(path, response)
    except FileExistsError as exc:
        raise ValidationError("Approval response already exists") from exc
    return {"decision":response["decision"],
            "request_sha256":identity(request),
            "response_sha256":identity(response)}
