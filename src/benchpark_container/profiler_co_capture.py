# SPDX-License-Identifier: Apache-2.0
"""Owner-side composed capture binding, independent of native tools."""
import re
import subprocess
import sys
from pathlib import Path
from .util import ValidationError, execution_environment, identity, sha256, strict_json
from .planning import workload_identity
from .profiler_interop import _file


_VERIFY_LAYOUT = """
import sys,json
sys.path.insert(0,sys.argv[1])
from benchpark_profiler.measurement_plan import build_co_capture_layout
root,index,case,wid,primary=sys.argv[2:]
print(json.dumps(build_co_capture_layout(root,index,case_id=case,
    workload_identity=wid,primary_capture_id=primary)))
"""


def _identifier(value):
    if not isinstance(value,str) or not re.fullmatch(
            r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}",value):
        raise ValidationError("Invalid composed capture identifier")
    return value


def verify_composed_binding(spec, resources, *, verification_timeout=60):
    """Verify frozen bytes and rederive layout using the frozen implementation."""

    p = spec["profiler"]
    if (not isinstance(p, dict) or set(p)!={"enabled","job_api_version","python",
                "executable_id","co_capture"}
            or p["enabled"] is not True or type(p["job_api_version"]) is not int
            or p["job_api_version"]!=2):
        raise ValidationError("Invalid composed profiler contract")
    from .contracts import executable_value
    executable_value(p["python"], "Profiler image Python")
    if spec.get("executables") != [p["executable_id"]]:
        raise ValidationError("Selection target differs from owner executable")
    g = p["co_capture"]
    fields = {"schema_version","selection_resource","case_id",
              "workload_identity","template_index_sha256","index_sha256",
              "layout","layout_sha256","policy"}
    if not isinstance(g, dict) or set(g)!=fields or type(g["schema_version"]) is not int or g["schema_version"]!=1:
        raise ValidationError("Invalid composed binding")

    wid = workload_identity(spec)
    if g["workload_identity"]!=wid:
        raise ValidationError("Composed workload identity changed")
    for k in ("template_index_sha256","index_sha256","layout_sha256"):
        if not isinstance(g[k],str) or not re.fullmatch(r"[0-9a-f]{64}",g[k]):
            raise ValidationError("Invalid composed identity")
    case = _identifier(g["case_id"])
    if not isinstance(g["policy"], dict) or "primary_capture_id" not in g["policy"]:
        raise ValidationError("Invalid co-capture Owner policy")
    primary = _identifier(g["policy"]["primary_capture_id"])
    prefix = f'profiler/selection/bound/{g["template_index_sha256"]}/{wid}'
    if g["selection_resource"]!=prefix:
        raise ValidationError("Invalid bound selection path")

    resources = Path(resources).resolve()
    index = _file(resources,prefix+"/selection.json")
    if sha256(index)!=g["index_sha256"]:
        raise ValidationError("Bound selection index changed")

    expected = {k:v for k,v in spec["resources"].items()
                if k.startswith(prefix+"/")}
    actual = {}
    for path in sorted(index.parent.rglob("*")):
        if path.is_symlink() or not (path.is_file() or path.is_dir()):
            raise ValidationError("Invalid bound selection member")
        if path.is_file():
            actual[path.relative_to(resources).as_posix()] = sha256(path)
    if actual!=expected:
        raise ValidationError("Bound selection resources changed")

    worker = _file(resources,
        f"{prefix}/cases/{case}/{primary}/runtime/worker.pyz")
    result = subprocess.run(
        [sys.executable,"-I","-S","-B","-c",_VERIFY_LAYOUT,
         str(worker),str(index.parent),g["index_sha256"],case,wid,primary],
        env=execution_environment(), capture_output=True,text=True,timeout=verification_timeout)
    if result.returncode:
        raise ValidationError("Frozen composed layout rejected: "+result.stderr[-2000:])
    try:
        layout = strict_json(result.stdout)
    except (ValueError, RecursionError) as exc:
        raise ValidationError("Invalid composed layout response") from exc
    if (not isinstance(layout, dict) or identity(g["layout"]) != g["layout_sha256"]
            or identity(layout) != g["layout_sha256"]):
        raise ValidationError("Frozen composed layout changed")

    validate_co_capture_policy(g["policy"],
        [e["capture_id"] for e in layout["captures"]])
    if any(e["pending"]!=["CO_CAPTURE_PLAN_REQUIRED"]
           for e in layout["captures"]):
        raise ValidationError("MEASUREMENT_PLAN_REQUIRED")
    return index.parent,layout


def prepare_co_capture(spec, resources, attempt, image, benchmark_argv,
                       runtime_mounts, *, owner_binding, gpu_context=None):
    """Prepare one composed launch; the Runtime remains the execution owner."""
    from .profiler_interop import (
        INNER_BUNDLE, INNER_ATTEMPT, Decoration,
        _owner_bound_job, _gpu_capture_context, _validate_capture_launch, atomic_json)

    # Initial runtime admission boundary, not a Profile schema restriction.
    vendor = spec["runtime"]["gpu"]
    if spec.get("parallel") is not None:
        raise ValidationError("MEASUREMENT_PLAN_REQUIRED: parallel composition pending")
    if vendor!="none" and gpu_context is None:
        raise ValidationError("Explicit Owner GPU allocation required")
    if owner_binding is None:
        raise ValidationError("Composed execution requires Owner binding")

    _validate_capture_launch(image, benchmark_argv)
    selection,layout = verify_composed_binding(spec,resources)
    p = spec["profiler"]
    g = p["co_capture"]
    primary = g["policy"]["primary_capture_id"]

    for item in runtime_mounts:
        target = item["target"]
        if any(target==r or target.startswith(r+"/") or r.startswith(target+"/")
               for r in (INNER_BUNDLE,INNER_ATTEMPT)):
            raise ValidationError("Profiler mount collision")

    attempt = Path(attempt).resolve()
    allocation = _gpu_capture_context(vendor,gpu_context)
    jobs = {}
    for entry in layout["captures"]:
        cid = _identifier(entry["capture_id"])
        ctx = {
            "attempt_id":attempt.name,"capture_id":cid,
            "executable_id":p["executable_id"],"rank_id":"0",
            "process_role":"benchmark","image_identity":image.identity,
            "working_dir":"/bpce/work","python":p["python"],**allocation,
            "coordination_dir":INNER_ATTEMPT+"/coordination",
            "workload_identity":g["workload_identity"],
            "selection_binding_sha256":entry["binding_sha256"],
            "benchmark_parameters":spec.get("parameters",{}),
            "output_dir":INNER_ATTEMPT+"/profiler/"+cid,
            "execution_plane":"container-inner"}
        job = {"api_version":1,
            "kind":"benchpark-container-profiler-capture",
            "bundle_dir":INNER_BUNDLE+"/"+entry["bundle"],
            "bundle_manifest_sha256":entry["manifest_sha256"],
            "context":ctx,
            "command":{"kind":"argv","argv":list(benchmark_argv)}}
        jobs[cid] = _owner_bound_job(job,attempt,owner_binding)

    mounts = [{"resolved_source":str(selection),
               "target":INNER_BUNDLE,"readonly":True}]
    for name,readonly in (("profiler-prepared",True),
                          ("profiler",False),("coordination",False)):
        path = attempt/name
        if path.is_symlink() or (path.exists() and any(path.iterdir())):
            raise ValidationError("Nonempty or unsafe composed attempt directory")
        path.mkdir(exist_ok=True)
        mounts.append({"resolved_source":str(path),
                       "target":INNER_ATTEMPT+"/"+name,"readonly":readonly})

    decorations = {}
    for cid,job in jobs.items():
        path = attempt/"profiler-prepared"/cid
        path.mkdir(exist_ok=False)
        atomic_json(path/"job.json",job)
        decorations[cid] = Decoration([],job,str(path/"job.json"),
            str(attempt/"profiler"/cid),identity(job))

    channel = attempt/"profiler-prepared/.co-capture"
    channel.mkdir(exist_ok=False)
    launch = {"schema_version":1,
        "kind":"benchpark-profiler-co-capture-launch",
        "selection_root":INNER_BUNDLE,"selection_index_sha256":g["index_sha256"],
        "case_id":g["case_id"],"workload_identity":g["workload_identity"],
        "primary_capture_id":primary,"jobs":jobs,"jobs_sha256":identity(jobs),
        "approval_timeout_seconds":g["policy"]["approval_timeout_seconds"]}
    atomic_json(channel/"launch.json",launch)
    checksum = identity(launch)
    argv = [p["python"],jobs[primary]["bundle_dir"]+"/runtime/worker.pyz",
            "--co-capture-job",INNER_ATTEMPT+"/profiler-prepared/.co-capture/launch.json",
            "--job-sha256",checksum]
    return {"inner_argv":argv,"decorations":decorations,
            "host_launch":str(channel/"launch.json"),
            "launch":launch,"launch_sha256":checksum},mounts


def validate_co_capture_policy(policy, capture_ids):
    from .util import ValidationError
    fields = {"primary_capture_id", "allow_overlapping_system",
              "approval_timeout_seconds"}
    if not isinstance(policy, dict) or set(policy) != fields:
        raise ValidationError("Invalid co-capture Owner policy")
    if policy["primary_capture_id"] not in capture_ids:
        raise ValidationError("Explicit valid primary capture required")
    if type(policy["allow_overlapping_system"]) is not bool:
        raise ValidationError("Invalid overlapping telemetry policy")
    timeout = policy["approval_timeout_seconds"]
    if type(timeout) is not int or timeout <= 0:
        raise ValidationError("Invalid Owner approval timeout")
