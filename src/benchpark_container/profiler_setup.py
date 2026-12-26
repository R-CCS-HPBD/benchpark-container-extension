# SPDX-License-Identifier: Apache-2.0
"""Setup-only binding using the exact Init-frozen Profiler implementation."""

_BIND_CODE = r"""
import json, sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])

from benchpark_profiler.selection import bind_selection, verify_selection
from benchpark_profiler.selection_schema import UNBOUND_WORKLOAD
from benchpark_profiler.bundle import verify_bundle
from benchpark_profiler.common import digest, load_json, sha256

template, dest = map(Path, sys.argv[2:4])
checksum, wid, case, executable, parallel = sys.argv[4:9]
policy = json.loads(sys.argv[9])

initial = verify_selection(template, checksum)
if initial["workload_identity"] != UNBOUND_WORKLOAD:
    raise ValueError("Expected an unbound selection template")

if not dest.exists():
    bind_selection(template, checksum, destination=dest, workload_identity=wid)

final = verify_selection(dest)
if (final["workload_identity"] != wid
        or digest(final["selection"]) != digest(initial["selection"])):
    raise ValueError("Bound selection differs from template")

# Verify cache reuse against the original frozen template.
# Only the workload binding and resulting metadata hashes may change.
for a, b in zip(initial["captures"], final["captures"], strict=True):
    left = verify_bundle(template / a["bundle"], a["manifest_sha256"])
    right = verify_bundle(dest / b["bundle"], b["manifest_sha256"])
    left["selection_binding"]["workload_identity"] = wid
    if digest(left) != digest(right):
        raise ValueError("Bound request differs from frozen template")
    old = load_json(template / a["bundle"] / "manifest.json")
    new = load_json(dest / b["bundle"] / "manifest.json")
    for kind, manifest in (("frozen", old), ("bound", new)):
        # Both copies must be well-formed before normalizing the one request
        # whose contents and size legitimately change during binding.
        if (type(manifest["schema_version"]) is not int
                or any(set(item) != {"sha256", "bytes"} or type(item["bytes"]) is not int
                       for item in manifest["files"].values())):
            raise ValueError(f"Invalid {kind} bundle metadata")
        manifest.pop("request_sha256")
        manifest["files"].pop("request.json")
    if digest(old) != digest(new):
        raise ValueError("Bound resources differ from frozen template")

if policy is not None:
    from benchpark_profiler.measurement_plan import build_co_capture_layout
    index_hash = sha256(dest/"selection.json")
    layout = build_co_capture_layout(dest,index_hash,case_id=case,
        workload_identity=wid,primary_capture_id=policy["primary_capture_id"])
    for e in layout["captures"]:
        request = verify_bundle(dest/e["bundle"],e["manifest_sha256"],runtime=True)
        target = request["profile"]["target"]
        if target["executable"] != executable or target["process_role"] != "benchmark":
            raise ValueError("Selection target differs from owner executable")
        if e["pending"] != ["CO_CAPTURE_PLAN_REQUIRED"]:
            raise ValueError("MEASUREMENT_PLAN_REQUIRED: unresolved capture")
    print(json.dumps({"index_sha256":index_hash,"layout":layout,
                      "layout_sha256":digest(layout)}))
    raise SystemExit(0)

entries = [e for e in final["captures"] if e["case_id"] == case]
if len(entries) != 1 or entries[0]["pending"]:
    raise ValueError("MEASUREMENT_PLAN_REQUIRED")

entry = entries[0]
bundle = dest / entry["bundle"]
request = verify_bundle(bundle, entry["manifest_sha256"], runtime=True)
target = request["profile"]["target"]
if target["executable"] != executable or target["process_role"] != "benchmark":
    raise ValueError("Selection target differs from owner executable")

result = {"entry": entry, "index_sha256": sha256(dest/"selection.json")}

if parallel != "no":
    from benchpark_profiler import parallel_capture as capture_api
    describe_parallel_capture = getattr(
        capture_api, "describe_parallel_capture_v2",
        capture_api.describe_parallel_capture)
    ranks = request["profile"]["target"].get("rank_ids")
    selected = "all" if ranks is None else sorted(ranks)
    result["parallel_capture"] = {
        "schema_version": 1 if selected == "all" else 2,
        "scope": parallel, "selection": selected,
        "capability": describe_parallel_capture(bundle, scope=parallel)}

print(json.dumps(result))
"""


def _template(spec, resources):
    """Compare all template resources with Init before writing or invoking the worker."""
    from .contracts import executable_value
    from .profiler_interop import _file, _load
    from .util import ValidationError, sha256

    p = spec["profiler"]
    if p.get("enabled") is not True:
        raise ValidationError("Selection requires enabled Profiler")
    if set(p) != {"enabled", "python", "executable_id", "selection_template"}:
        raise ValidationError("Unexpected Profiler template fields or job version")
    if spec.get("executables") != [p["executable_id"]]:
        raise ValidationError("Selection target differs from owner executable")
    executable_value(p["python"], "Profiler image Python")
    template = p["selection_template"]
    prefix = "profiler/selection/template"
    if not isinstance(template, dict) or template.get("resource") != prefix:
        raise ValidationError("Invalid template resource location")
    rel = prefix + "/selection.json"
    index_path = _file(resources, rel)
    checksum = sha256(index_path)
    if checksum != template.get("index_sha256") or checksum != spec["resources"].get(rel):
        raise ValidationError("Selection template index changed")
    registered = {key for key in spec["resources"] if key.startswith(prefix+"/")}
    for item in (resources / prefix).rglob("*"):
        if item.is_symlink():
            raise ValidationError("Selection template resource symlink")
        if item.is_dir():
            continue
        key = item.relative_to(resources).as_posix()
        if not item.is_file() or key not in registered or sha256(item) != spec["resources"][key]:
            if key.endswith("/runtime/worker.pyz"):
                raise ValidationError("Frozen binding implementation changed")
            raise ValidationError("Selection template resource changed")
        registered.remove(key)
    if registered:
        raise ValidationError("Missing selection template resource")
    return template, prefix, checksum, _load(index_path)


def bind_concrete_selection(spec, resources):
    """Bind only after Ramble has expanded the owner workload."""
    from .profiler_interop import parallel_capture_scope
    import fcntl
    import json
    import os
    import subprocess
    import sys
    from copy import deepcopy
    from pathlib import Path
    from .planning import workload_identity, _condition_payload
    from .profiler_interop import _file, _verify_frozen_bundle
    from .util import ValidationError, execution_environment, identity, sha256, strict_json

    p = spec.get("profiler", {})
    if "selection_template" not in p:
        return spec
    spec = deepcopy(spec)
    resources = Path(resources).resolve()
    t, prefix, checksum, index = _template(spec, resources)
    entries = [e for e in index["captures"] if e["case_id"] == t["case_id"]]
    policy = t.get("co_capture_policy")
    if "co_capture_policy" in t:
        validate_co_capture_policy(policy,[e["capture_id"] for e in entries])
        if len(entries) < 2 or any(
                e["pending"] != ["CO_CAPTURE_PLAN_REQUIRED"] for e in entries):
            raise ValidationError("MEASUREMENT_PLAN_REQUIRED")
    elif len(entries) != 1 or entries[0]["pending"]:
        raise ValidationError("MEASUREMENT_PLAN_REQUIRED")
    rel = prefix + "/" + entries[0]["bundle"] + "/runtime/worker.pyz"
    worker = _file(resources, rel)
    if sha256(worker) != spec["resources"].get(rel):
        raise ValidationError("Frozen binding implementation changed")

    wid = workload_identity(spec)
    bound = f"profiler/selection/bound/{checksum}/{wid}"
    dest = resources / bound
    if dest.resolve() != dest:
        raise ValidationError("Unsafe bound selection path")
    dest.parent.mkdir(parents=True, exist_ok=True)
    lock = dest.with_name(dest.name + ".setup-lock")
    fd = os.open(lock, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "r+") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        result = subprocess.run(
            [sys.executable, "-I", "-S", "-B", "-c", _BIND_CODE,
             str(worker), str(resources/prefix), str(dest), checksum, wid,
             t["case_id"], p["executable_id"],
             parallel_capture_scope(spec["parallel"]) if spec.get("parallel") else "no",
             json.dumps(policy)],
            env=execution_environment(), capture_output=True, text=True)
    if result.returncode:
        raise ValidationError("Selection binding failed: " + result.stderr[-2000:])
    data = strict_json(result.stdout)
    if policy is not None:
        if identity(data["layout"]) != data["layout_sha256"]:
            raise ValidationError("Composed layout identity mismatch")
        binding = {"enabled":True,"job_api_version":2,
            "python":p["python"],"executable_id":p["executable_id"],
            "co_capture":{"schema_version":1,"selection_resource":bound,
                "case_id":t["case_id"],"workload_identity":wid,
                "template_index_sha256":checksum,
                "index_sha256":data["index_sha256"],
                "layout":data["layout"],"layout_sha256":data["layout_sha256"],
                "policy":deepcopy(policy)}}
    else:
        e = data["entry"]
        binding = {"enabled": True, "job_api_version": 2,
            "bundle_resource": bound + "/" + e["bundle"],
            "manifest_sha256": e["manifest_sha256"],
            "request_sha256": e["request_sha256"],
            "capture_id": e["capture_id"], "python": p["python"],
            "executable_id": p["executable_id"],
            "selection": {"case_id": t["case_id"], "workload_identity": wid,
                "index_sha256": data["index_sha256"],
                "binding_sha256": e["binding_sha256"],
                "template_index_sha256": checksum}}
        if "parallel_capture" in data:
            binding["parallel_capture"] = data["parallel_capture"]
    spec["profiler"] = binding
    for path in sorted(dest.rglob("*")):
        if path.is_symlink():
            raise ValidationError("Bound resource symlink")
        if path.is_file():
            spec["resources"][path.relative_to(resources).as_posix()] = sha256(path)
    if workload_identity(spec) != wid:
        raise ValidationError("Workload changed during selection binding")
    spec["condition_id"] = identity(_condition_payload(spec))
    if policy is None:
        _verify_frozen_bundle(spec, resources)
    return spec

def bind_independent_cases(spec, resources, *, case_ids, max_workload_groups):
    """Prepare explicit independent cases; never launch or approve execution."""
    from copy import deepcopy
    from pathlib import Path
    from .planning import workload_identity
    from .util import ValidationError

    if (not isinstance(case_ids, list) or not case_ids
            or any(not isinstance(c, str) or not c for c in case_ids)
            or len(set(case_ids)) != len(case_ids)):
        raise ValidationError("Explicit unique selection cases required")

    if (type(max_workload_groups) is not int
            or max_workload_groups < len(case_ids)):
        raise ValidationError("Independent case budget exceeded")

    p = spec.get("profiler", {})
    if not p.get("enabled") or "selection_template" not in p:
        raise ValidationError("Frozen selection template required")

    resources = Path(resources).resolve()
    _, _, _, index = _template(spec, resources)
    cases = {c["case_id"]: c for c in index["selection"]["cases"]}

    for case in case_ids:
        if case not in cases:
            raise ValidationError("Unknown selection case: " + case)
        entries = [e for e in index["captures"] if e["case_id"] == case]
        if (cases[case]["composition"] != "single"
                or len(entries) != 1 or entries[0]["pending"]):
            raise ValidationError("MEASUREMENT_PLAN_REQUIRED: " + case)

    wid = workload_identity(spec)
    result = []
    for case in case_ids:
        concrete = deepcopy(spec)
        concrete["profiler"]["selection_template"]["case_id"] = case
        bound = bind_concrete_selection(concrete, resources)
        if (workload_identity(bound) != wid
                or bound["profiler"]["selection"]["case_id"] != case):
            raise ValidationError("Independent case binding mismatch")
        result.append(bound)

    if len({p["condition_id"] for p in result}) != len(result):
        raise ValidationError("Duplicate case condition identity")
    return result


def validate_co_capture_policy(policy, capture_ids):
    from .profiler_co_capture import validate_co_capture_policy as validate
    return validate(policy, capture_ids)
