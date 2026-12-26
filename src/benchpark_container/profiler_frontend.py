# SPDX-License-Identifier: Apache-2.0
"""Profiler declaration/frozen-resource adapter. Runs only at experiment initialization.

This file is intentionally NOT included in the stdlib-only execution-node zipapp.
"""
from __future__ import annotations
from importlib import metadata
from pathlib import Path, PurePosixPath
import re
from .util import ValidationError, sha256
from .profiler_interop import (
    BUNDLE_RESOURCE, validate_parallel_capture, validate_capture_id,
    _requested_capture_ranks, parallel_capture_scope,
)

CO_CAPTURE_OPTIONS = ("BPCE_PROFILER_PRIMARY_CAPTURE",
                      "BPCE_PROFILER_ALLOW_OVERLAPPING_SYSTEM",
                      "BPCE_PROFILER_APPROVAL_TIMEOUT")
OPERATOR_OPTIONS = ("BPCE_PROFILER_SELECTION", "BPCE_PROFILER_CASE",
                    "BPCE_PROFILER_STAGE_ROOT", "BPCE_PROFILER_PYTHON", *CO_CAPTURE_OPTIONS)

CAPABILITIES = ("profiler-init", "profiler-inner-worker", "attempt-evidence-before-seal",
                "profiler-link-after-seal")


def interop_descriptor():
    return {"api_version": 2, "capabilities": list(CAPABILITIES),
            "scope": "opt-in single attempt; CPU; AMD MI300A timeline E2E; other GPU configurations/parallel pending E2E"}


def _api(version=2):
    eps = list(metadata.entry_points().select(group=f"benchpark.container.decorators.v{version}", name="profiler"))
    if len(eps) != 1:
        raise ValidationError(f"Profiler v{version} requires exactly one installed decorator entry point")
    descriptor = eps[0].load()()
    if (not isinstance(descriptor, dict) or type(descriptor.get("api_version")) is not int
            or descriptor["api_version"] != version or descriptor.get("name") != "profiler"
            or descriptor.get("requires_execution_owner") != "container"
            or any(not callable(descriptor.get(k)) for k in
                   ("freeze_request", "decorate", "collect", "finalize_link"))):
        raise ValidationError(f"Profiler decorator does not satisfy API v{version}")
    return descriptor


def stage_frozen_bundle(source_root, declaration, executable, image_tools, runtime, *, parallel=None):
    """Stage an already frozen, verified Profiler bundle into immutable resources."""
    from benchpark_integration.api import ResourceSpec
    from .contracts import executable_value
    if not isinstance(declaration, dict) or not set(declaration) <= {
            "enabled", "bundle", "python", "capture_id"}:
        raise ValidationError("Profiler declaration must contain only enabled/bundle/python/capture_id")
    if type(declaration.get("enabled")) is not bool:
        raise ValidationError("Profiler enabled must be a boolean")
    if not declaration["enabled"]:
        if len(declaration) != 1:
            raise ValidationError("Disabled profiler declaration cannot carry other fields")
        return None, []
    if runtime.get("gpu", "none") not in ("none", "nvidia", "amd"):
        raise ValidationError("Unsupported Profiler GPU backend")
    bundle_rel = declaration.get("bundle")
    if (not isinstance(bundle_rel, str) or not bundle_rel or PurePosixPath(bundle_rel).is_absolute()
            or any(part in ("", "..", ".") for part in bundle_rel.split("/"))
            or "\\" in bundle_rel or "\x00" in bundle_rel):
        raise ValidationError("Profiler bundle must be a normalized source-relative directory")
    root = Path(source_root).resolve()
    bundle = root / bundle_rel
    if not bundle.is_dir() or bundle.resolve() != bundle:
        raise ValidationError("Profiler frozen bundle is absent/outside experiment source")
    try:
        from benchpark_profiler.bundle import verify_bundle
        request = verify_bundle(bundle)
    except ImportError as exc:
        raise ValidationError("Install benchpark-profiler-extension to initialize profiling") from exc
    target = request["profile"]["target"]
    if target["executable"] != executable or target["process_role"] != "benchmark":
        raise ValidationError("Profiler target must match the single Benchpark executable/benchmark role")
    python = declaration.get("python", image_tools.get("python"))
    if python is None:
        raise ValidationError("Profiler requires a declared Python executable inside the selected image")
    executable_value(python, "Profiler image Python")
    capture = declaration.get("capture_id", "capture-1")
    validate_capture_id(capture)
    files = []
    for path in sorted(bundle.rglob("*")):
        if path.is_symlink():
            raise ValidationError("Profiler bundle contains a symlink")
        if path.is_file():
            relative = path.relative_to(bundle).as_posix()
            files.append(ResourceSpec(target=f"{BUNDLE_RESOURCE}/{relative}",
                                      source=str(path), sha256=sha256(path)))
    from benchpark_profiler.common import digest
    binding = {"enabled": True, "bundle_resource": BUNDLE_RESOURCE,
               "manifest_sha256": sha256(bundle / "manifest.json"),
               "request_sha256": digest(request), "capture_id": capture,
               "python": python, "executable_id": executable}

    if parallel is not None:
        from benchpark_profiler.common import ProfilerError
        api = _api(3 if request["schema_version"] == 3 else 2)
        # Negotiate capability schema without weakening provider rejection.
        describe = api.get("describe_parallel_capture_v2",
                           api.get("describe_parallel_capture"))
        if not callable(describe):
            raise ValidationError("Profiler does not expose parallel capability API")
        try:
            capability = describe(bundle, scope=parallel_capture_scope(parallel))
        except ProfilerError as exc:
            raise ValidationError("Parallel capture unsupported: " + str(exc)) from exc

        binding["parallel_capture"] = {
            "schema_version": 1 if _requested_capture_ranks(request) == "all" else 2,
            "scope": capability["scope"],
            "selection": _requested_capture_ranks(request),
            "capability": capability,
        }

        validate_parallel_capture({
            "parallel": parallel,
            "runtime": runtime,
            "profiler": binding,
        }, request)

    return binding, files


SELECTION_RESOURCE = "profiler/selection"


def stage_selection_case(selection_root, index_sha256, workload_id,
                         case_id, executable, image_tools, runtime, *,
                         parallel=None):
    """Register a frozen selection and explicitly admit one local case."""
    from benchpark_integration.api import ResourceSpec
    from benchpark_profiler.selection import verify_selection
    from benchpark_profiler.common import ProfilerError
    _api(3)
    if not re.fullmatch(r"[0-9a-f]{64}", index_sha256):
        raise ValidationError("Invalid selection index digest")
    try:
        index = verify_selection(selection_root, index_sha256)
    except ProfilerError as exc:
        raise ValidationError(f"{exc.code}: {exc}") from exc
    if index["workload_identity"] != workload_id:
        raise ValidationError("Selection workload identity mismatch")
    entries = [e for e in index["captures"] if e["case_id"] == case_id]
    if not entries:
        raise ValidationError("Unknown selection case")
    if len(entries) != 1 or entries[0]["execution_contract"] not in ("OWNER_LOCAL_CAPTURE_V3", "OWNER_RANK_CAPTURE_V3"):
        raise ValidationError("MEASUREMENT_PLAN_REQUIRED")
    entry = entries[0]
    root = Path(selection_root).resolve()
    binding, _ = stage_frozen_bundle(root,
        {"enabled": True, "bundle": entry["bundle"],
         "capture_id": entry["capture_id"]},
        executable, image_tools, runtime, parallel=parallel)
    binding.update(job_api_version=2,
        bundle_resource=SELECTION_RESOURCE + "/" + entry["bundle"],
        selection={"index_sha256": index_sha256, "case_id": case_id,
                   "binding_sha256": entry["binding_sha256"],
                   "workload_identity": workload_id})
    resources = []
    for path in sorted(root.rglob("*")):
        if path.is_symlink():
            raise ValidationError("Selection resource symlink")
        if path.is_file():
            resources.append(ResourceSpec(
                target=SELECTION_RESOURCE + "/" + path.relative_to(root).as_posix(),
                source=str(path), sha256=sha256(path)))
    return binding, resources


def stage_operator_selection(source_root, executable, image_tools, runtime):
    """Init-only operator selection; never modify application source."""
    import os
    import tempfile
    import shutil
    from benchpark_integration.api import ResourceSpec
    from .contracts import executable_value

    config = Path(os.environ.get("BPCE_PROFILER_SELECTION", ""))
    if not config.is_absolute() or config.resolve() != config or not config.is_file():
        raise ValidationError("Explicit Selection YAML is required")
    try:
        from benchpark_profiler.config import load_yaml
        from benchpark_profiler.selection_schema import validate_selection
        from benchpark_profiler.selection import verify_selection
        from benchpark_profiler.common import ProfilerError
    except ImportError as exc:
        raise ValidationError("Install benchpark-profiler-extension to initialize profiling") from exc
    try:
        selection = validate_selection(load_yaml(config.read_bytes(), str(config)))
    except ProfilerError as exc:
        raise ValidationError(f"{exc.code}: {exc}") from exc
    case = os.environ.get("BPCE_PROFILER_CASE")
    group_keys = CO_CAPTURE_OPTIONS
    group_configured = any(k in os.environ for k in group_keys)
    policy = None
    if not selection["enabled"]:
        if case is not None or group_configured:
            raise ValidationError("Disabled selection cannot specify a case")
        return None, []
    if case not in {c["case_id"] for c in selection["cases"]}:
        raise ValidationError("Explicit valid selection case is required")
    selected_case = next(c for c in selection["cases"] if c["case_id"] == case)
    if selected_case["composition"] == "co-capture":
        from .profiler_setup import validate_co_capture_policy
        overlap = os.environ.get(group_keys[1], "0")
        if overlap not in ("0", "1"):
            raise ValidationError("Invalid overlapping telemetry policy")
        try:
            timeout = int(os.environ.get(group_keys[2], "30"))
        except ValueError as exc:
            raise ValidationError("Invalid Owner approval timeout") from exc
        policy = {"primary_capture_id": os.environ.get(group_keys[0]),
                  "allow_overlapping_system": overlap == "1",
                  "approval_timeout_seconds": timeout}
        validate_co_capture_policy(
            policy, [c["capture_id"] for c in selected_case["captures"]])
    elif group_configured:
        raise ValidationError("Co-capture policy requires co-capture case")

    stage = Path(os.environ.get("BPCE_PROFILER_STAGE_ROOT", ""))
    if not stage.is_absolute() or stage.resolve() != stage or not stage.is_dir():
        raise ValidationError("Explicit existing selection staging root required")
    python = os.environ.get("BPCE_PROFILER_PYTHON", image_tools.get("python"))
    executable_value(python, "Profiler image Python")
    api = _api(3)
    if not callable(api.get("freeze_selection_template")):
        raise ValidationError("Profiler decorator lacks selection template support")
    staging = Path(tempfile.mkdtemp(prefix="selection-", dir=stage))
    try:
        root = staging / "template"
        result = api["freeze_selection_template"](selection,
            resource_root=source_root, selection_root=config.parent, destination=root)
        checksum = result["index_sha256"]
        verify_selection(root, checksum)
        prefix = SELECTION_RESOURCE + "/template"
        resources = [ResourceSpec(target=prefix + "/" + f.relative_to(root).as_posix(),
                     source=str(f), sha256=sha256(f))
                     for f in sorted(root.rglob("*")) if f.is_file()]
        return {"enabled": True, "python": python, "executable_id": executable,
                "selection_template": {"resource": prefix,
                    "index_sha256": checksum, "case_id": case,
                    **({"co_capture_policy": policy} if policy is not None else {})
                }}, resources
    except BaseException as exc:
        shutil.rmtree(staging)
        if isinstance(exc, ProfilerError):
            raise ValidationError(f"{exc.code}: {exc}") from exc
        raise


def interop_descriptor_v3():
    """Owner-bound capture and immutable ProfileSelection contract."""
    return {
        "api_version": 3,
        "capabilities": [
            "profiler-init",
            "profiler-inner-worker",
            "attempt-evidence-before-seal",
            "profiler-link-after-seal",
            "owner-workload-binding",
            "sealed-capture-membership",
            "profile-selection-v1",
            "selection-template-binding",
        ],
        "scope": "Explicit local capture case; hardware and parallel qualification separate",
    }
