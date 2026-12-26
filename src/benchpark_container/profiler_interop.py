# SPDX-License-Identifier: Apache-2.0
"""Stdlib-only execution-node adapter for the immutable Profiler v2 file contract.

No Profiler package is imported on the compute node. The Profiler-produced
worker.pyz remains inside the benchmark container. Only the fixed job envelope,
artifact references and CER owner linkage are materialized here. Compatibility
is checked against the Profiler's public API in separate tests.
"""
from __future__ import annotations
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
import re

from .util import ValidationError, sha256, identity, atomic_json, atomic_json_verified, strict_json

BUNDLE_RESOURCE = "profiler/bundle"
INNER_BUNDLE = "/bpce-profiler-bundle"
INNER_ATTEMPT = "/bpce-profiler-attempt"
REFERENCE_KEYS = {"schema_version", "kind", "attempt_id", "capture_id", "provider", "profile",
                  "configuration", "status", "profiling_status", "accepted", "measurement_kind",
                  "observation", "artifact_manifest", "cer_writer"}


@dataclass(frozen=True)
class Decoration:
    inner_argv: list[str]
    job: dict
    host_job: str
    host_output: str
    job_sha256: str


def _file(root, relative):
    """No symlink along any path, no escapes, no nonregular evidence."""
    if (not isinstance(relative, str) or not relative or "\\" in relative or "\x00" in relative
            or PurePosixPath(relative).is_absolute()
            or any(p in ("", ".", "..") for p in relative.split("/"))):
        raise ValidationError("Unsafe profiler evidence path: " + str(relative))
    root = Path(root).resolve()
    path = root
    for part in relative.split("/"):
        path = path / part
        if path.is_symlink():
            raise ValidationError("Profiler evidence symlink: " + relative)
    if not path.is_file() or not path.resolve().is_relative_to(root):
        raise ValidationError("Missing profiler evidence: " + relative)
    return path


def validate_capture_id(value):
    # Match the Worker identifier before using it as a directory component.
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}", value):
        raise ValidationError("Invalid Profiler capture_id")


def _load(path):
    path = Path(path)
    if path.is_symlink() or not path.is_file():
        raise ValidationError("Invalid Profiler metadata file")
    with path.open("rb") as stream:
        raw = stream.read(32 * 1024 * 1024 + 1)
    if len(raw) > 32 * 1024 * 1024:
        raise ValidationError("Profiler JSON exceeds metadata limit")
    try:
        value = strict_json(raw.decode("utf-8"))
    except (ValueError, RecursionError) as exc:
        raise ValidationError("Invalid Profiler JSON") from exc
    if not isinstance(value, dict):
        raise ValidationError("Expected a Profiler JSON object")
    return value


def _requested_capture_ranks(request):
    ranks = request["profile"]["target"].get("rank_ids")
    contract = request.get("selection_binding", {}).get("execution_contract")
    if ranks is None:
        if contract == "OWNER_RANK_CAPTURE_V3":
            raise ValidationError("Missing requested capture ranks")
        return "all"
    if contract != "OWNER_RANK_CAPTURE_V3":
        raise ValidationError("MEASUREMENT_PLAN_REQUIRED")
    if (not isinstance(ranks, list) or not ranks
            or any(type(r) is not int or r < 0 for r in ranks)
            or len(set(ranks)) != len(ranks)):
        raise ValidationError("Invalid requested capture ranks")
    return sorted(ranks)


def _selected_ranks(binding, tasks):
    selected = binding["selection"]
    if type(tasks) is not int or tasks < 1:
        raise ValidationError("Invalid task count for capture selection")
    if selected == "all":
        return range(tasks)
    if (not isinstance(selected, list) or not selected
            or any(type(r) is not int or not 0 <= r < tasks for r in selected)
            or any(a >= b for a, b in zip(selected, selected[1:]))):
        raise ValidationError("Invalid frozen capture selection")
    return selected


def capture_rank_selected(spec, rank):
    p = spec.get("profiler", {})
    if not p.get("enabled"):
        return False
    parallel = spec.get("parallel")
    if parallel is None:
        if type(rank) is not int or rank != 0:
            raise ValidationError("Invalid serial capture rank")
        return True
    selected = _selected_ranks(p["parallel_capture"], parallel["tasks"])
    if type(rank) is not int or not 0 <= rank < parallel["tasks"]:
        raise ValidationError("Invalid outer task rank")
    return rank in selected


def capture_selection_record(spec, rank):
    """Record the concrete capture decision without altering the workload."""
    binding = spec.get("profiler", {}).get("parallel_capture", {})
    if binding.get("schema_version") != 2:
        return None
    return {
        "schema_version": 1,
        "scope": "outer-task",
        "rank_id": rank,
        "selected": capture_rank_selected(spec, rank),
    }


def parallel_capture_scope(parallel):
    owner = parallel["spawn_owner"]
    if owner == "launcher" and str(parallel["workers_per_task"]) == "1":
        return "outer-task"
    if owner == "application":
        return "application-parent"
    raise ValidationError("Parallel capture topology is not qualified")


def _capture_device_limit(constraints):
    scope = constraints.get("device_scope")
    backend = constraints.get("gpu_backend")
    keys = {"device_scope", "gpu_backend"}
    if scope == "none" and backend == "none" and set(constraints) == keys:
        return 0
    if backend not in ("amd", "nvidia"):
        raise ValidationError("Invalid capture device scope")
    if scope == "single" and set(constraints) == keys:
        return 1
    if scope == "allocated" and set(constraints) == keys | {"max_visible_devices"}:
        limit = constraints["max_visible_devices"]
        if limit is None or (type(limit) is int and limit > 0):
            return limit
    raise ValidationError("Invalid capture device scope")


def validate_parallel_capture(spec, request, *, concrete=False):
    """Validate the frozen capability, not provider-specific implementation."""
    p = spec["profiler"]
    parallel = spec.get("parallel")
    ranks = _requested_capture_ranks(request)
    if parallel is None:
        if ranks not in ("all", [0]):
            raise ValidationError("Capture rank outside serial workload")
        if "parallel_capture" in p:
            raise ValidationError("Unexpected parallel capture in serial plan")
        return

    scope = parallel_capture_scope(parallel)
    if scope == "application-parent" and ranks != "all":
        raise ValidationError("Application worker target binding required")
    binding = p.get("parallel_capture")
    if not isinstance(binding, dict) or set(binding) != {
            "schema_version", "scope", "selection", "capability"}:
        raise ValidationError("Missing or invalid parallel capture binding")
    if (type(binding["schema_version"]) is not int
            or binding["schema_version"] != (1 if ranks == "all" else 2)
            or binding["scope"] != scope
            or binding["selection"] != ranks
            or (ranks != "all" and any(type(r) is not int for r in binding["selection"]))):
        raise ValidationError("Unsupported parallel capture binding")

    if ranks != "all":
        tasks = parallel.get("tasks")
        if type(tasks) is int:
            if any(rank >= tasks for rank in ranks):
                raise ValidationError("Capture rank outside workload")
        elif concrete:
            raise ValidationError("Capture ranks require concrete task count")

    cap = binding["capability"]
    if not isinstance(cap, dict) or set(cap) != {
            "schema_version", "kind", "status", "scope", "constraints",
            "request_sha256", "bundle_manifest_sha256", "implementation",
            "runtime_availability", "qualification"}:
        raise ValidationError("Invalid parallel capability contract")

    if (type(cap["schema_version"]) is not int or cap["schema_version"] not in (1, 2)
            or cap["kind"] != "benchpark-profiler-parallel-capability"
            or cap["status"] != "CANDIDATE"
            or cap["scope"] != binding["scope"]
            or cap["runtime_availability"] != "NOT_PROBED"
            or cap["qualification"] != "E2E_REQUIRED"):
        raise ValidationError("Unsupported parallel capability declaration")

    if (cap["request_sha256"] != p["request_sha256"]
            or cap["bundle_manifest_sha256"] != p["manifest_sha256"]
            or cap["request_sha256"] != identity(request)
            or identity(cap["implementation"]) != identity(request["implementation"])):
        raise ValidationError("Parallel capability identity mismatch")

    constraints = cap["constraints"]
    if not isinstance(constraints, dict):
        raise ValidationError("Invalid parallel capability constraints")
    _capture_device_limit(constraints)
    if cap["schema_version"] != (2 if constraints["device_scope"] == "allocated" else 1):
        raise ValidationError("Capability schema/device scope mismatch")
    if (constraints["device_scope"] != "none"
            and constraints["gpu_backend"] != spec["runtime"].get("gpu", "none")):
        raise ValidationError("Parallel capability/backend mismatch")


def _selection_resource(selection):
    required = {"index_sha256", "case_id", "binding_sha256", "workload_identity"}
    if not isinstance(selection, dict) or set(selection) not in (
            required, required | {"template_index_sha256"}):
        raise ValidationError("Invalid selection binding")
    for key in ("index_sha256", "binding_sha256", "workload_identity",
                "template_index_sha256"):
        if key == "template_index_sha256" and key not in selection:
            continue
        value = selection[key]
        if not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{64}", value):
            raise ValidationError("Invalid selection digest: " + key)
    prefix = "profiler/selection"
    if "template_index_sha256" in selection:
        prefix += "/bound/" + selection["template_index_sha256"]
        prefix += "/" + selection["workload_identity"]
    return prefix


def _workload_context(spec):
    selection = spec["profiler"].get("selection")
    if selection is None:
        return {"workload_identity": spec["condition_id"]}
    from .planning import workload_identity
    wid = workload_identity(spec)
    if wid != selection["workload_identity"]:
        raise ValidationError("Selection workload identity mismatch")
    return {"workload_identity": wid,
            "selection_binding_sha256": selection["binding_sha256"]}


def _verify_selection_binding(spec, root, request):
    p = spec["profiler"]
    selection = p.get("selection")
    if selection is None:
        if request["schema_version"] != 2:
            raise ValidationError("Composed request requires selection binding")
        return
    context = _workload_context(spec)
    prefix = _selection_resource(selection)
    if "template_index_sha256" in selection:
        template = _file(root, "profiler/selection/template/selection.json")
        if sha256(template) != selection["template_index_sha256"]:
            raise ValidationError("Selection template index changed")
    path = _file(root, prefix + "/selection.json")
    if sha256(path) != selection["index_sha256"]:
        raise ValidationError("Selection index changed")
    index = _load(path)
    entries = [e for e in index["captures"] if e["case_id"] == selection["case_id"]]
    if len(entries) != 1 or entries[0]["pending"]:
        raise ValidationError("MEASUREMENT_PLAN_REQUIRED")
    entry = entries[0]
    binding = request.get("selection_binding", {})
    if (request["schema_version"] != 3
            or index["workload_identity"] != context["workload_identity"]
            or entry["capture_id"] != p["capture_id"]
            or prefix + "/" + entry["bundle"] != p["bundle_resource"]
            or entry["manifest_sha256"] != p["manifest_sha256"]
            or entry["request_sha256"] != p["request_sha256"]
            or entry["binding_sha256"] != selection["binding_sha256"]
            or identity(binding) != selection["binding_sha256"]
            or binding.get("workload_identity") != context["workload_identity"]
            or binding.get("case_id") != selection["case_id"]
            or binding.get("capture_id") != p["capture_id"]
            or binding.get("selection_sha256") != index["selection_sha256"]
            or binding.get("pending") != []
            or entry["execution_contract"] not in ("OWNER_LOCAL_CAPTURE_V3", "OWNER_RANK_CAPTURE_V3")
            or binding.get("execution_contract") != entry["execution_contract"]):
        raise ValidationError("Selection capture binding mismatch")


def _verify_frozen_bundle(spec, resources):
    p = spec["profiler"]
    required = {"enabled", "bundle_resource", "manifest_sha256",
                "request_sha256", "capture_id", "python", "executable_id"}
    version = p.get("job_api_version", 1)
    if type(version) is not int or version not in (1, 2):
        raise ValidationError("Unsupported Profiler job version")
    if (not required <= set(p) <= required | {"parallel_capture", "job_api_version", "selection"}
            or p["enabled"] is not True):
        raise ValidationError("Invalid frozen Profiler plan contract")
    from .contracts import executable_value
    executable_value(p["python"], "Profiler image Python")
    validate_capture_id(p["capture_id"])
    if "executables" in spec and spec["executables"] != [p["executable_id"]]:
        raise ValidationError("Frozen Profiler target differs from owner")
    root = Path(resources).resolve()
    selection = p.get("selection")
    if selection is None:
        if p["bundle_resource"] != BUNDLE_RESOURCE:
            raise ValidationError("Invalid legacy bundle location")
    else:
        selection_prefix = _selection_resource(selection)
        for value in (selection["case_id"], p["capture_id"]):
            if not isinstance(value, str) or not re.fullmatch(
                    r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}", value):
                raise ValidationError("Invalid selection identifier")
        expected = f'{selection_prefix}/cases/{selection["case_id"]}/{p["capture_id"]}'
        if version != 2 or p["bundle_resource"] != expected:
            raise ValidationError("Invalid selection bundle location or job version")
    bundle = root / p["bundle_resource"]
    _file(root, p["bundle_resource"] + "/manifest.json")
    if bundle.is_symlink() or not bundle.is_dir() or not bundle.resolve().is_relative_to(root):
        raise ValidationError("Frozen Profiler bundle missing or symlinked")
    manifest_path = _file(bundle, "manifest.json")
    if sha256(manifest_path) != p["manifest_sha256"]:
        raise ValidationError("Frozen Profiler manifest hash mismatch")
    manifest = _load(manifest_path)
    if (set(manifest) != {"schema_version", "kind", "request_sha256", "files"}
            or type(manifest["schema_version"]) is not int or manifest["schema_version"] != 1
            or manifest["kind"] != "benchpark-profiler-bundle"
            or not isinstance(manifest["files"], dict)):
        raise ValidationError("Invalid frozen Profiler manifest")
    for rel, expected in manifest["files"].items():
        path = _file(bundle, rel)
        if (not isinstance(expected, dict) or set(expected) != {"sha256", "bytes"}
                or type(expected["bytes"]) is not int or expected["bytes"] != path.stat().st_size
                or expected["sha256"] != sha256(path)):
            raise ValidationError("Frozen Profiler file changed: " + rel)
    actual = set()
    for path in bundle.rglob("*"):
        if path.is_symlink():
            raise ValidationError("Frozen Profiler bundle symlink")
        if path.is_file():
            actual.add(path.relative_to(bundle).as_posix())
    if actual != set(manifest["files"]) | {"manifest.json"}:
        raise ValidationError("Frozen Profiler bundle membership changed")
    request = _load(_file(bundle, "request.json"))
    if identity(request) != manifest["request_sha256"] or identity(request) != p["request_sha256"]:
        raise ValidationError("Frozen Profiler request digest mismatch")
    if type(request.get("schema_version")) is not int or request["schema_version"] not in (2, 3):
        raise ValidationError("Invalid Profiler request schema")
    target = request["profile"]["target"]
    if target["executable"] != p["executable_id"] or target.get("process_role") != "benchmark":
        raise ValidationError("Frozen Profiler target mismatch")
    _verify_selection_binding(spec, root, request)
    validate_parallel_capture(spec, request, concrete=True)
    return bundle


def _frozen_bundle(spec, resources):
    if spec.get("profiler", {}).get("enabled") is not True:
        return None
    return _verify_frozen_bundle(spec, resources)


def _gpu_capture_context(vendor, supplied, *, max_devices=1):
    """Validate owner-supplied GPU allocation metadata."""
    defaults = {"allocated_cuda_uuids": [], "allocated_hip_uuids": [],
                "node_exclusive": False, "gpu_exclusive": False}
    if vendor == "none":
        if supplied is not None:
            raise ValidationError("Unexpected GPU context for CPU capture")
        return defaults
    if vendor not in ("amd", "nvidia"):
        raise ValidationError("Unsupported Profiler GPU backend")
    if supplied is None:
        # No allocation authority was supplied. The existing Worker
        # observes runtime-visible devices; never fabricate UUIDs
        # or exclusivity claims.
        return {"allocated_cuda_uuids": [], "allocated_hip_uuids": []}
    if not isinstance(supplied, dict) or set(supplied) != set(defaults):
        raise ValidationError("Invalid Profiler GPU allocation context")
    for key in ("node_exclusive", "gpu_exclusive"):
        if type(supplied[key]) is not bool:
            raise ValidationError("Profiler GPU exclusivity must be boolean")
    active = "allocated_hip_uuids" if vendor == "amd" else "allocated_cuda_uuids"
    inactive = "allocated_cuda_uuids" if vendor == "amd" else "allocated_hip_uuids"
    values = supplied[active]
    if type(values) is not list or not values or supplied[inactive] != []:
        raise ValidationError("Profiler requires GPU UUIDs only for the selected backend")
    if max_devices is not None and len(values) > max_devices:
        raise ValidationError(f"Profiler GPU count {len(values)} exceeds provider limit {max_devices}")
    pattern = r"[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}"
    if vendor == "nvidia":
        pattern = r"(?:GPU-)?" + pattern
    if any(not isinstance(v, str) or not re.fullmatch(pattern, v) for v in values):
        raise ValidationError("Invalid Profiler allocation UUID")
    canonical = {v.lower().removeprefix("gpu-") for v in values}
    if len(canonical) != len(values):
        raise ValidationError("Duplicate Profiler allocation UUID")
    return {active: list(values), inactive: [],
            "node_exclusive": supplied["node_exclusive"],
            "gpu_exclusive": supplied["gpu_exclusive"]}


def _parallel_devices(spec):
    constraints = spec["profiler"]["parallel_capture"]["capability"]["constraints"]
    limit = _capture_device_limit(constraints)
    backend = constraints["gpu_backend"]
    if backend != "none" and backend != spec["runtime"].get("gpu", "none"):
        raise ValidationError("Parallel capability/backend mismatch")
    return backend, limit


def validate_gpu_capture_admission(spec, shared_environment):
    """Check all task identities, applying provider limits only to selected ranks."""
    backend, limit = _parallel_devices(spec)
    if backend == "none":
        return
    plan = spec["parallel"]
    if plan["schema_version"] != 2:
        raise ValidationError("GPU capture requires frozen coordinator allocation")

    from .parallel.allocation import validated_task_allocations
    tasks = validated_task_allocations(plan, shared_environment, backend)
    for rank in _selected_ranks(spec["profiler"]["parallel_capture"], plan["tasks"]):
        _allocation_context(backend, tasks[str(rank)], limit)


def parallel_gpu_context(spec, shared_environment, rank):
    """Adapt generic owner allocation to the existing capture envelope."""
    backend, limit = _parallel_devices(spec)
    if backend == "none":
        return None
    from .parallel.allocation import task_gpu_uuids
    uuids = task_gpu_uuids(spec["parallel"], shared_environment, rank, backend)
    return _allocation_context(backend, uuids, limit)


def _allocation_context(backend, uuids, limit):
    fields = {"amd": "allocated_hip_uuids", "nvidia": "allocated_cuda_uuids"}
    if backend not in fields:
        raise ValidationError("Unsupported GPU context backend")
    result = {"allocated_cuda_uuids": [], "allocated_hip_uuids": [],
              "gpu_exclusive": False, "node_exclusive": False}
    result[fields[backend]] = uuids
    return _gpu_capture_context(backend, result, max_devices=limit)


def _owner_probe_bundle(spec, resources):
    """Select the verified bundle for Owner environment observation."""
    if "co_capture" not in spec["profiler"]:
        return _verify_frozen_bundle(spec, resources)

    from .profiler_co_capture import verify_composed_binding
    selection, layout = verify_composed_binding(spec, resources)
    primary = layout["primary_capture_id"]
    entry, = [e for e in layout["captures"]
              if e["capture_id"] == primary]
    return _file(selection, entry["bundle"] + "/manifest.json").parent


def probe_owner_binding(rt, spec, resources, attempt, image,
                        scratch, inputs, mounts, environment, timeout):
    """Observe hashes in the actual execution plane; no host PATH inference."""
    _owner_probe_bundle(spec, resources)
    script_hash = sha256(Path(scratch) / "benchmark.sh")
    disposable = "rootfs" in spec.get("runtime", {}).get("backend_options", {})
    if disposable:
        from .disposable import owner_probe_mounts
        with owner_probe_mounts(rt, scratch, mounts) as (probe_scratch, probe_mounts):
            return _probe_environment(rt, spec, image, probe_scratch, inputs, probe_mounts,
                                      environment, timeout, script_hash, disposable=True)
    return _probe_environment(rt, spec, image, scratch, inputs, mounts,
                              environment, timeout, script_hash, disposable=False)


# The Profiler v2 Owner contract protects executable and interpreter lookup.
_LOOKUP_ENVIRONMENT = frozenset(
    "PATH LD_LIBRARY_PATH LD_PRELOAD LD_AUDIT PYTHONPATH PYTHONHOME BASH_ENV ENV".split())


def _valid_environment_hashes(hashes):
    return all(isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value)
               for value in hashes.values())


def _probe_environment(rt, spec, image, scratch, inputs, mounts, environment,
                       timeout, script_hash, *, disposable):
    import subprocess
    from .backends.base import prepared_command
    keys = set(environment) | _LOOKUP_ENVIRONMENT | set(
        "PYTHONDONTWRITEBYTECODE CUDA_VISIBLE_DEVICES "
        "HIP_VISIBLE_DEVICES ROCR_VISIBLE_DEVICES GPU_DEVICE_ORDINAL".split())
    probe = (
        "import os,json,hashlib,sys;"
        "print(json.dumps({k:hashlib.sha256(json.dumps(os.environ.get(k),"
        "ensure_ascii=False,sort_keys=True,separators=(',',':')).encode())"
        ".hexdigest() for k in sys.argv[1:]}))")
    command = rt.argv(image, scratch, inputs, mounts,
        [spec["profiler"]["python"], "-B", "-c", probe, *sorted(keys)],
        environment, owner_script_sha256=script_hash)
    with prepared_command(rt, command) as prepared:
        cwd = {"cwd": prepared.host_cwd} if disposable and prepared.host_cwd else {}
        try:
            result = subprocess.run(prepared.argv, env=prepared.host_environment,
                capture_output=True, text=True, timeout=min(timeout, 120), **cwd)
        except subprocess.TimeoutExpired:
            prepared.report_outcome(124, "TIMEOUT")
            raise
        prepared.report_outcome(result.returncode, "COMPLETED" if result.returncode == 0 else "FAILED")
    if result.returncode:
        raise ValidationError("Owner environment probe failed")
    try:
        hashes = strict_json(result.stdout)
    except (ValueError, RecursionError) as exc:
        raise ValidationError("Invalid owner environment probe") from exc
    if not isinstance(hashes, dict) or set(hashes) != keys or not _valid_environment_hashes(hashes):
        raise ValidationError("Invalid owner environment probe")
    return {"script_sha256": script_hash, "environment_sha256": hashes,
            "allowed_profile_environment": []}


def _validate_capture_launch(image, argv):
    if not isinstance(image.identity, str) or not re.fullmatch(r"sha256:[0-9a-f]{64}", image.identity):
        raise ValidationError("Profiler requires immutable image identity")
    if (not isinstance(argv, list) or not argv or not argv[0]
            or any(not isinstance(arg, str) or any(ord(c) < 32 for c in arg) for arg in argv)):
        raise ValidationError("Profiler benchmark command must be structured argv")


def _owner_bound_job(job, attempt, binding):
    """Bind the owner's existing generated script, never Profile inputs."""
    from .contracts import BENCHMARK_SCRIPT
    if not isinstance(binding, dict) or set(binding) != {
            "script_sha256", "environment_sha256", "allowed_profile_environment"}:
        raise ValidationError("Invalid owner workload binding")
    argv = job["command"]["argv"]
    if len(argv) != 2 or argv[1] != BENCHMARK_SCRIPT:
        raise ValidationError("Owner command differs from generated benchmark script")
    hashes = binding["environment_sha256"]
    overrides = binding["allowed_profile_environment"]
    if not isinstance(hashes, dict) or not isinstance(overrides, list):
        raise ValidationError("Invalid owner environment bindings")
    if any(not isinstance(name, str) or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name)
           for name in [*hashes, *overrides]):
        raise ValidationError("Invalid owner environment name")
    if not _valid_environment_hashes(hashes):
        raise ValidationError("Invalid owner environment digest")
    if (_LOOKUP_ENVIRONMENT | hashes.keys()).intersection(overrides):
        raise ValidationError("Profile overrides protected environment")
    if "PATH" not in hashes and any("/" not in exe for exe in (argv[0], job["context"]["python"])):
        raise ValidationError("Owner PATH digest required for executable lookup")
    scratch = Path(attempt) / "scratch"
    script = scratch / "benchmark.sh"
    if scratch.is_symlink() or script.is_symlink() or not script.is_file():
        raise ValidationError("Owner benchmark script missing or symlinked")
    if sha256(script) != binding["script_sha256"]:
        raise ValidationError("Owner benchmark script changed")
    target = PurePosixPath(BENCHMARK_SCRIPT)
    if not target.is_absolute() or target.name != script.name:
        raise ValidationError("Invalid owner script mount contract")
    command = {"kind": "script", "path": target.name,
               "sha256": binding["script_sha256"],
               "interpreter": [argv[0]], "args": []}
    return {**job, "api_version": 2, "command": command,
            "command_sha256": identity(command),
            "owner_resource_root": str(target.parent),
            "environment_sha256": dict(binding["environment_sha256"]),
            "allowed_profile_environment": list(binding["allowed_profile_environment"])}


def prepare_capture(spec, resources, attempt, image, benchmark_argv, runtime_mounts, *, gpu_context=None, rank_context=None, owner_binding=None):
    if not spec.get("profiler", {}).get("enabled"):
        return None, []
    parallel = spec.get("parallel")
    rank_fields = {"rank_id": "0"}
    if parallel is not None:
        from .parallel.contract import validate_resolved
        validate_resolved(parallel)
        if (not isinstance(rank_context, dict)
                or set(rank_context) != {"rank_id", "node_id"}
                or type(rank_context["rank_id"]) is not int
                or not 0 <= rank_context["rank_id"] < parallel["tasks"]
                or not isinstance(rank_context["node_id"], str)
                or not re.fullmatch(r"[0-9a-f]{64}", rank_context["node_id"])):
            raise ValidationError("Invalid parallel capture rank context")
        rank_fields = {"rank_id": str(rank_context["rank_id"]),
                       "node_id": rank_context["node_id"]}
    elif rank_context is not None:
        raise ValidationError("Unexpected rank context for serial capture")

    bundle = _verify_frozen_bundle(spec, resources)
    p = spec["profiler"]
    if parallel is not None:
        if not capture_rank_selected(spec, rank_context["rank_id"]):
            raise ValidationError("Capture requested for nonselected rank")
        scope = p["parallel_capture"]["capability"]["constraints"]["device_scope"]
        if scope != "none" and (gpu_context is None
                                  or parallel["schema_version"] != 2):
            raise ValidationError("Parallel GPU capture requires owner allocation")
    limit = 1 if parallel is None else _capture_device_limit(
        p["parallel_capture"]["capability"]["constraints"])
    allocation = _gpu_capture_context(
        spec["runtime"].get("gpu", "none"), gpu_context, max_devices=limit)
    _validate_capture_launch(image, benchmark_argv)
    for item in runtime_mounts:
        target = item["target"]
        if any(target == reserved or target.startswith(reserved + "/") or reserved.startswith(target + "/")
               for reserved in (INNER_BUNDLE, INNER_ATTEMPT)):
            raise ValidationError("Profiler mount collides with a declared artifact")
    context = {"attempt_id": attempt.name, "capture_id": p["capture_id"],
               "executable_id": p["executable_id"], **rank_fields, "process_role": "benchmark",
               "image_identity": image.identity, "working_dir": "/bpce/work", "python": p["python"],
               **allocation,
               "coordination_dir": INNER_ATTEMPT + "/coordination",
               **_workload_context(spec),
               "benchmark_parameters": spec.get("parameters", {}),
               "output_dir": INNER_ATTEMPT + "/profiler/" + p["capture_id"],
               "execution_plane": "container-inner"}
    job = {"api_version": 1, "kind": "benchpark-container-profiler-capture",
           "bundle_dir": INNER_BUNDLE, "bundle_manifest_sha256": sha256(bundle / "manifest.json"),
           "context": context, "command": {"kind": "argv", "argv": list(benchmark_argv)}}
    if p.get("job_api_version", 1) == 2 and owner_binding is None:
        raise ValidationError("Owner-bound job requires explicit binding")
    if owner_binding is not None:
        job = _owner_bound_job(job, attempt, owner_binding)
    capture = p["capture_id"]
    prepared = Path(attempt) / "profiler-prepared" / capture
    prepared.mkdir(parents=True, exist_ok=False)
    job_path = prepared / "job.json"
    atomic_json(job_path, job)
    output = Path(attempt) / "profiler" / capture
    inner_worker = INNER_BUNDLE + "/runtime/worker.pyz"
    inner_job = INNER_ATTEMPT + "/profiler-prepared/" + capture + "/job.json"
    cmd = [p["python"], inner_worker, "--job", inner_job, "--job-sha256", identity(job)]
    decoration = Decoration(cmd, job, str(job_path), str(output), identity(job))
    mounts = [dict(resolved_source=str(bundle), target=INNER_BUNDLE, readonly=True),
              dict(resolved_source=str(Path(attempt).resolve()), target=INNER_ATTEMPT, readonly=False)]
    if owner_binding is not None or "rootfs" in spec.get("runtime", {}).get("backend_options", {}):
        root = Path(attempt).resolve()
        mounts = mounts[:1]
        for name, readonly in (("profiler-prepared", True),
                               ("profiler", False), ("coordination", False)):
            path = root / name
            if path.is_symlink():
                raise ValidationError("Profiler owner mount is symlinked")
            path.mkdir(exist_ok=True)
            mounts.append(dict(resolved_source=str(path),
                               target=INNER_ATTEMPT + "/" + name,
                               readonly=readonly))
    return decoration, mounts


def _read_observation(obs_path):
    obs = _load(obs_path)
    unsigned = dict(obs)
    if (type(obs.get("schema_version")) is not int or obs["schema_version"] != 1
            or obs.get("kind") != "benchpark-profiler-observation" or obs.get("phase") != "finalized"
            or unsigned.pop("record_sha256", None) != identity(unsigned)
            or type(obs.get("accepted")) is not bool):
        raise ValidationError("Profiler observation identity/status mismatch")
    return obs


def inspect_capture(decoration):
    """Verify finalized observation, job origin and ALL artifact bytes."""
    return _inspect_capture(decoration)


def _inspect_capture(decoration, *, verified_files=None):
    """Internal reuse of evidence verified in the current owner operation."""
    if identity(decoration.job) != decoration.job_sha256:
        raise ValidationError("Profiler job hash changed")
    root = Path(decoration.host_output)
    if root.is_symlink() or root.parent.is_symlink():
        raise ValidationError("Profiler capture root is a symlink")
    root = root.resolve()
    attempt = root.parent.parent
    context = decoration.job["context"]
    capture = context["capture_id"]
    validate_capture_id(capture)
    if root != attempt / "profiler" / capture or attempt.name != context["attempt_id"]:
        raise ValidationError("Profiler capture output in wrong attempt location")
    job_path = _file(attempt, f"profiler-prepared/{capture}/job.json")
    if (Path(decoration.host_job).absolute() != job_path
            or identity(_load(job_path)) != decoration.job_sha256):
        raise ValidationError("Profiler prepared job changed")
    obs = _read_observation(_file(root, "observation.json"))
    if obs.get("job_sha256") != decoration.job_sha256 or identity(obs.get("context")) != identity(context):
        raise ValidationError("Profiler observation foreign capture/job")
    manifest = _file(root, "artifact_manifest.json")
    if sha256(manifest) != obs.get("artifact_manifest_sha256"):
        raise ValidationError("Profiler capture manifest changed")
    data = _load(manifest)
    if (set(data) != {"schema_version", "artifacts"}
            or type(data["schema_version"]) is not int or data["schema_version"] != 1):
        raise ValidationError("Profiler artifact manifest schema mismatch")
    artifacts = data["artifacts"]
    if not isinstance(artifacts, list) or identity(artifacts) != identity(obs.get("artifacts")):
        raise ValidationError("Profiler observation and artifact manifest disagree")
    seen = set()
    for item in artifacts:
        if not isinstance(item, dict) or set(item) != {"path", "sha256", "bytes", "role"}:
            raise ValidationError("Invalid profiler artifact manifest item")
        if not isinstance(item["path"], str) or not isinstance(item["role"], str):
            raise ValidationError("Invalid profiler artifact path or role")
        if item["path"] in seen:
            raise ValidationError("Duplicate profiler artifact")
        seen.add(item["path"])
        file = _file(root, item["path"])
        if verified_files is None:
            actual_sha = sha256(file)
        else:
            rel = file.relative_to(root.parent.parent).as_posix()
            entry = verified_files.get(rel)
            if (not isinstance(entry, dict)
                    or type(entry.get("bytes")) is not int
                    or entry["bytes"] != item["bytes"]
                    or entry.get("sha256") != item["sha256"]):
                raise ValidationError("Profiler artifact differs from verified CER evidence")
            actual_sha = entry["sha256"]
        if (type(item["bytes"]) is not int or item["bytes"] != file.stat().st_size
                or item["sha256"] != actual_sha):
            raise ValidationError("Profiler artifact hash/size mismatch")
    actual = set()
    for path in root.rglob("*"):
        if path.is_symlink():
            raise ValidationError("Profiler capture symlink")
        if path.is_file():
            actual.add(path.relative_to(root).as_posix())
    if actual - {"observation.json", "artifact_manifest.json", "progress.json"} != seen:
        raise ValidationError("Profiler output contains unregistered/unexpected files")
    if "origin.json" not in seen:
        raise ValidationError("Missing Profiler origin")
    origin = _load(_file(root, "origin.json"))
    expected = {"schema_version": 1, "attempt_id": context["attempt_id"],
                "capture_id": capture, "job_sha256": decoration.job_sha256}
    if identity(origin) != identity(expected):
        raise ValidationError("Profiler origin mismatches capture")
    from .profiler_observation import verify_observation
    verify_observation(obs, decoration.job, seen, lambda name: _load(_file(root, name)))
    return obs


def _ref_file(attempt, path):
    path = Path(path)
    relative = path.relative_to(attempt).as_posix()
    verified = _file(attempt, relative)
    return {"path": relative, "sha256": sha256(verified), "bytes": verified.stat().st_size}


def capture_reference(decoration):
    return _capture_reference(decoration, inspect_capture(decoration))


def _capture_reference(decoration, obs):
    root = Path(decoration.host_output).resolve()
    attempt = root.parent.parent
    ctx = obs["context"]
    if root != attempt / "profiler" / ctx["capture_id"]:
        raise ValidationError("Profiler capture output in wrong attempt location")
    request = obs.get("requested", {})
    return {"schema_version": 2, "kind": "benchpark-profiler-capture-reference",
            "attempt_id": ctx["attempt_id"], "capture_id": ctx["capture_id"],
            "provider": request.get("profile", {}).get("provider"),
            "profile": request.get("selected"),
            "configuration": {"bundle_manifest_sha256": decoration.job["bundle_manifest_sha256"],
                              "request_sha256": obs.get("request_sha256"),
                              "job_sha256": obs["job_sha256"]},
            "status": obs["status"], "profiling_status": obs["profiling_status"],
            "accepted": obs["accepted"], "measurement_kind": obs["measurement_kind"],
            "observation": _ref_file(attempt, root / "observation.json"),
            "artifact_manifest": _ref_file(attempt, root / "artifact_manifest.json"),
            "cer_writer": "CONTAINER_OWNER_ONLY"}


def collect_capture(attempt, record, decoration):
    return _collect_capture(attempt, record, decoration)


def _collect_capture(attempt, record, decoration, *,
                     expected_observation=None, owner_paths=()):
    from .cer.evidence import EvidenceContribution, register_evidence
    observation = inspect_capture(decoration)
    if (expected_observation is not None
            and identity(observation) != identity(expected_observation)):
        raise ValidationError("Capture changed after group verification")
    reference = _capture_reference(decoration, observation)
    _check_frozen_reference(record, reference)
    if observation.get("capture_role") == "passive-telemetry" and expected_observation is None:
        raise ValidationError("Unbound passive capture")
    if reference["attempt_id"] != record["attempt_id"]:
        raise ValidationError("Profiler capture belongs to a different CER attempt")
    capture = reference["capture_id"]
    if capture != decoration.job["context"]["capture_id"]:
        raise ValidationError("Profiler capture_id mismatch")
    job = Path(decoration.host_job)
    output = Path(decoration.host_output)
    root = Path(attempt).resolve()
    if not job.is_file() or not output.is_dir():
        raise ValidationError("Profiler prepared job or capture is missing")
    files = {}
    paths = [job] + sorted(output.rglob("*"))
    for rel in owner_paths:
        paths.append(_file(root, rel))
    if len(paths) > 10000:
        raise ValidationError("Profiler evidence file-count limit exceeded")
    for path in paths:
        if path.is_symlink():
            raise ValidationError("Profiler evidence contains a symlink")
        if not path.is_file():
            continue
        if not path.resolve().is_relative_to(root):
            raise ValidationError("Profiler evidence escapes its attempt")
        rel = path.relative_to(root).as_posix()
        files[rel] = {"sha256": sha256(path), "bytes": path.stat().st_size}
    ref_paths = (reference["observation"]["path"], reference["artifact_manifest"]["path"])
    if not all(key in files for key in ref_paths):
        raise ValidationError("Profiler capture reference is not registered as evidence")
    contribution = EvidenceContribution(
        owner="profiler", observed={"profiler": {"captures": {capture: reference}}},
        files=files, scope={"attempt_id": record["attempt_id"], "capture_id": capture,
                            "execution_plane": "container-inner"},
        captured_at=datetime.now(timezone.utc).isoformat())
    register_evidence(attempt, record, contribution)
    return reference


def verified_benchmark_nonzero(reference, observation):
    """Classify a confirmed benchmark failure, never a Worker exit by itself.

    `inspect_capture` must have verified the signed observation and artifacts
    before this predicate is used by the execution owner.
    """
    workload = observation.get("workload")
    if (not isinstance(reference, dict) or reference.get("profiling_status") != "WORKLOAD_FAILED"
            or not isinstance(workload, dict) or workload.get("status") != "FAILED"):
        return False
    codes = workload.get("exit_codes")
    return (type(codes) is list and bool(codes)
            and all(type(v) is int for v in codes)
            and any(v != 0 for v in codes))


def _check_frozen_reference(record, reference):
    """Check intent both before registration and against the sealed owner record."""
    binding = record.get("resolved", {}).get("profiler", {})
    capture = reference["capture_id"]
    if "co_capture" in binding:
        entries = binding["co_capture"]["layout"]["captures"]
        matches = [entry for entry in entries if entry["capture_id"] == capture]
        if len(matches) != 1:
            raise ValidationError("Profiler capture absent from frozen request")
        expected, = matches
    else:
        expected = binding
    cfg = reference["configuration"]
    # A preflight failure may not yet have read the request.
    if (binding.get("enabled") is not True or expected.get("capture_id") != capture
            or cfg["bundle_manifest_sha256"] != expected.get("manifest_sha256")
            or ((reference["accepted"] or cfg["request_sha256"] is not None)
                and cfg["request_sha256"] != expected.get("request_sha256"))):
        raise ValidationError("Capture differs from frozen request")


def _validate_link_membership(sealed, reference, capture):
    if (sealed.get("attempt_id") != reference.get("attempt_id")
            or sealed.get("run_id") != reference.get("attempt_id")):
        raise ValidationError("Sealed CER identity differs from Profiler capture")
    try:
        actual = sealed["observed"]["profiler"]["captures"][capture]
    except (KeyError, TypeError) as exc:
        raise ValidationError("Sealed CER has no matching Profiler capture reference") from exc
    if identity(actual) != identity(reference):
        raise ValidationError("Sealed CER Profiler capture reference mismatch")
    _check_frozen_reference(sealed, reference)
    owner_refs = [r for r in sealed.get("evidence_references", []) if isinstance(r, dict)
                  and r.get("owner") == "profiler" and isinstance(r.get("scope"), dict)
                  and r["scope"].get("capture_id") == capture]
    scope = {"capture_id": capture, "attempt_id": sealed["attempt_id"],
             "execution_plane": "container-inner"}
    if len(owner_refs) != 1 or owner_refs[0]["scope"] != scope:
        raise ValidationError("Sealed CER does not uniquely register Profiler ownership")
    registered = owner_refs[0].get("files")
    if (not isinstance(registered, list) or not all(isinstance(r, str) for r in registered)
            or len(registered) != len(set(registered))):
        raise ValidationError("Invalid sealed Profiler file membership")
    required = {reference["observation"]["path"], reference["artifact_manifest"]["path"],
                f"profiler-prepared/{capture}/job.json"}
    sealed_files = sealed.get("files", {})
    required.update(key for key in sealed_files if key.startswith(f"profiler/{capture}/"))
    group = sealed["observed"]["profiler"].get("co_capture", {})
    if group.get("primary_capture_id") == capture:
        required.update({"profiler-prepared/.co-capture/launch.json",
                         "profiler-prepared/.co-capture/response.json"})
    if set(registered) != required or not required <= sealed_files.keys():
        raise ValidationError("Sealed CER Profiler evidence membership is incomplete")
    return registered


def verify_report_permission(attempt, record):
    """Reconcile registered reports with the request retained at execution.

    Call after the CER inventory is verified. The live Profiler, original job
    paths and a directory named after the attempt are not needed for readback.
    """
    if record.get("status") != "COMPLETED":
        return None
    claim = record["result"].get("profiler_status")
    section = record["observed"].get("profiler", {})
    if not isinstance(section, dict) or not isinstance(section.get("captures", {}), dict):
        raise ValidationError("Invalid CER Profiler captures")
    captures = section.get("captures", {})
    if not captures:
        if claim in (None, "COLLECTED"):
            return None
        if (section or record.get("resolved", {}).get("profiler")
                or any(isinstance(r, dict) and r.get("owner") == "profiler"
                       for r in record.get("evidence_references", []))):
            raise ValidationError("Missing CER Profiler capture")
        return "not-recorded"

    permission = None
    for capture, ref in captures.items():
        validate_capture_id(capture)
        if (not isinstance(ref, dict) or ref.get("capture_id") != capture
                or ref.get("accepted") is not True or not isinstance(ref.get("profiling_status"), str)
                or (claim is not None and ref["profiling_status"] != claim)):
            raise ValidationError("Invalid CER profiler_status for COMPLETED")
        try:
            _validate_link_membership(record, ref, capture)
        except (KeyError, TypeError, AttributeError) as exc:
            raise ValidationError("Invalid CER Profiler reference") from exc
        path = _file(attempt, f"profiler/{capture}/observation.json")
        if identity(_ref_file(attempt, path)) != identity(ref["observation"]):
            raise ValidationError("Invalid CER Profiler observation reference")
        obs = _read_observation(path)
        request = obs.get("requested")
        context = obs.get("context")
        if (not isinstance(context, dict) or context.get("capture_id") != capture
                or context.get("attempt_id") != record["attempt_id"]
                or obs.get("job_sha256") != ref["configuration"]["job_sha256"]
                or obs["accepted"] is not True or obs.get("status") != ref["status"]
                or obs.get("profiling_status") != ref["profiling_status"]):
            raise ValidationError("Invalid CER profiler_status for COMPLETED")
        if (not isinstance(request, dict) or not isinstance(request.get("profile"), dict)
                or identity(request) != obs.get("request_sha256")
                or obs["request_sha256"] != ref["configuration"]["request_sha256"]):
            raise ValidationError("Profiler request identity mismatch")
        from .profiler_observation import _acceptance
        _acceptance(obs, request["profile"])
        if obs["profiling_status"] != "COLLECTED":
            permission = "verified"
    return permission


def _validate_link_ownership(attempt, decoration, reference):
    from .cer.evidence import validate_files
    cer = Path(attempt) / "cer.json"
    if not cer.is_file() or cer.is_symlink():
        raise ValidationError("A sealed regular CER is required for Profiler linkage")
    sealed = _load(cer)
    unsigned = dict(sealed)
    if unsigned.pop("record_sha256", None) != identity(unsigned):
        raise ValidationError("Sealed CER record identity is invalid")
    registered = _validate_link_membership(
        sealed, reference, decoration.job["context"]["capture_id"])
    validate_files(attempt, {key: sealed["files"][key] for key in registered})
    if identity(capture_reference(decoration)) != identity(reference):
        raise ValidationError("Profiler compact reference differs from current capture")
    root = Path(attempt).resolve()
    output = Path(decoration.host_output).resolve()
    capture = decoration.job["context"]["capture_id"]
    if output != root / "profiler" / capture:
        raise ValidationError("Profiler capture belongs to a different attempt")
    disk = {p.relative_to(root).as_posix() for p in output.rglob("*") if p.is_file()}
    if disk != {p for p in registered if p.startswith(f"profiler/{capture}/")}:
        raise ValidationError("Profiler capture membership differs from sealed files")
    return cer


def _link_record(root, cer, decoration, expected_reference):
    capture = decoration.job["context"]["capture_id"]
    ref = {"schema_version": 1, "kind": "benchpark-profiler-cer-link",
           "cer_identity_pointer": "/run_id", "cer": _ref_file(root, cer),
           "capture": expected_reference, "prepared_job": _ref_file(root, decoration.host_job),
           "finalization": "OWNER_SUPPLIED_FINAL_CER_CHECKSUM",
           "trust_boundary": "TRUSTED_OWNER_NOT_CRYPTOGRAPHIC_ATTESTATION"}
    if decoration.job.get("api_version") == 2:
        ref.update(schema_version=2,
                   cer_capture_pointer="/observed/profiler/captures/" + capture)
    ref["receipt_sha256"] = identity(ref)
    return ref


def link_capture(attempt, decoration, expected_reference, *, receipt_directory):
    root = Path(attempt).resolve()
    cer = _validate_link_ownership(root, decoration, expected_reference)
    ref = _link_record(root, cer, decoration, expected_reference)
    capture = decoration.job["context"]["capture_id"]
    receipt_directory = Path(receipt_directory)
    if not receipt_directory.is_absolute():
        raise ValidationError("Profiler receipt path must be absolute")
    if ".." in receipt_directory.parts or receipt_directory.resolve().is_relative_to(root):
        raise ValidationError("Profiler receipt must stay outside the sealed attempt")
    current = Path(receipt_directory.anchor)
    for part in receipt_directory.parts[1:]:
        current = current / part
        if current.is_symlink():
            raise ValidationError("Profiler receipt path uses symlink")
    receipt = receipt_directory / (capture + ".json")
    atomic_json_verified(receipt, ref)
    return {"status": "LINKED", "receipt": str(receipt),
            "attempt_id": expected_reference["attempt_id"], "capture_id": capture,
            "profiling_status": expected_reference["profiling_status"],
            "accepted": expected_reference["accepted"]}
