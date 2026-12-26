# SPDX-License-Identifier: Apache-2.0
"""Ramble setup -> immutable prepared environment -> runtime handoff.

This is an orchestrator of existing backend/preparation contracts, not a new
package manager. All software construction still uses tools INSIDE the Base.
Prepared prefixes are ordinary immutable artifacts mounted read-only; they are
not filesystem overlays, and do not change the Catalog SquashFS contract.
"""
import contextlib
import hashlib
import copy
import os
from pathlib import Path
import platform
import re
import shutil
import signal
import threading
import tempfile
import time
import uuid

from .artifacts import materialize, tree_identity
from .artifacts import tree_identity_with_inventory, _tree_identity_from_rows, _tree_paths, owned_tree_paths
from .backends import create_backend
from .backends.base import Mount
from .backends.session import completed_session
from .contracts import validate_preparation, validate_accelerator_contract, validate_environment
from .disposable_inputs import effective_digest, fixed_mounts, input_tree, is_disposable
from .preparation import prepare_environment
from .resource_acquisition import prepare_artifacts, resource_lock, validate_prepared_artifacts
from .util import (ValidationError, native_image_platform, atomic_json, check_no_secrets, identity,
                   inside, json_bytes, sha256, strict, strict_json)

from .contracts import SETUP_LIFECYCLE as LIFECYCLE, STACK_VALIDATION_A, uses_stack_validation, validate_setup_contract


def uses_setup(spec):
    return spec.get("schema_version") == 3



def environment_root(spec, resources):
    from .generation import Ownership, managed
    if managed(spec):
        return Ownership(spec, resources).ready()
    return Path(resources).resolve().parent / "prepared" / identity(spec)


def _verify_resources(spec, resources):
    for relative, expected in spec["resources"].items():
        path = inside(resources, relative, must_exist=True)
        if path.resolve() != path or not path.is_file() or sha256(path) != expected:
            raise ValidationError("Fixed resource has changed: " + relative)


def _verify_platform(spec):
    native = native_image_platform(platform.machine())
    if native != spec["base"]["platform"]:
        raise ValidationError("Run setup on a target-architecture build node; implicit cross-build is unsupported")


def _seal_tree(root):
    # chmod is accidental-write protection, not an authentication boundary.
    # Container-side read-only binds provide the execution write boundary.
    root = Path(root)
    for p in owned_tree_paths(root):
        if not p.is_symlink():
            p.chmod(p.stat().st_mode & ~0o222)
    root.chmod(root.stat().st_mode & ~0o222)


def _files(root, excluded=()):
    result = {}
    for p in sorted(_tree_paths(root, skip=excluded)):
        rel = p.relative_to(root).as_posix()
        if any(rel == x or rel.startswith(x + "/") for x in excluded):
            continue
        if p.is_symlink():
            raise ValidationError("Symlink in setup evidence: " + rel)
        if p.is_file():
            result[rel] = {"sha256": sha256(p), "bytes": p.stat().st_size}
        elif not p.is_dir():
            raise ValidationError("Special file in setup evidence: " + rel)
    return result


def _image_data(image):
    return {"kind": image.kind, "reference": image.reference,
            "identity": image.identity, "details": dict(image.details)}


def _recipe_paths(spec):
    names = set(spec.get("setup_scripts", []))
    # Includes constraints and nested requirement files captured by the resolver.
    if spec.get("requirements"):
        names.update(spec["requirements"])
        names.update("inputs/" + name for name in
                     spec.get("validation", {}).get("requirements", {}).get("files", {}))
    return sorted(names)


def _recipe(spec, resources):
    entries = []
    for name in _recipe_paths(spec):
        path = inside(resources, name, must_exist=True)
        raw = path.read_bytes()
        text = raw.decode("utf-8")
        check_no_secrets(text)
        entries.append({"path": name, "sha256": hashlib.sha256(raw).hexdigest(), "text": text,
                        "executable": bool(path.stat().st_mode & 0o111)})
    return entries


def execution_base(spec, record):
    """Validate setup's image handoff; never acquire/rebuild at execution."""
    changed = "image_build" in spec or "image_publish" in spec
    base = record["lock"].get("execution_base")
    if not changed:
        if base is not None:
            raise ValidationError("Unexpected replacement execution image")
        return spec["base"]
    if not isinstance(base, dict):
        raise ValidationError("Prepared image handoff is missing")
    from .contracts import execution_tools
    if (base.get("kind") != "sif" or base.get("platform") != spec["base"]["platform"]
            or base.get("accelerator") != spec["runtime"]["gpu"]
            or base.get("tools") != execution_tools(spec)
            or base.get("source") != record["image"]["reference"]
            or base.get("sif_sha256") != record["image"]["details"].get("sif_sha256")
            or record["image"]["identity"] != "sha256:" + base["sif_sha256"]):
        raise ValidationError("Prepared image handoff does not match the execution contract")
    if "image_build" in spec:
        intermediate = record["lock"].get("software_stack_base", base)
        if "benchmark_image_build" in spec:
            if not isinstance(intermediate, dict) or intermediate.get("kind") != "sif" or (
                    intermediate.get("platform") != spec["base"]["platform"] or
                    intermediate.get("accelerator") != spec["runtime"]["gpu"] or
                    intermediate.get("tools") != spec["image_build"]["tools"]):
                raise ValidationError("Prepared Software Stack handoff mismatch")
        elif intermediate != base or "software_stack_base" in record["lock"]:
            raise ValidationError("Unexpected intermediate Software Stack handoff")
        pairs = [("image_build", spec["base"], intermediate)]
        if "benchmark_image_build" in spec:
            pairs.append(("benchmark_image_build", intermediate, base))
        from .image_build import build_base_request
        for name, input_base, output_base in pairs:
            build = record["builder"].get(name)
            if (not isinstance(build, dict) or not isinstance(build.get("request"), dict)
                    or identity(build["request"].get("build")) != identity(spec[name])
                    or identity(build["request"].get("base_request")) != identity(build_base_request(input_base, spec[name]))
                    or build.get("output_sha256") != output_base.get("sif_sha256")):
                raise ValidationError("Prepared image is not bound to its fixed recipe: " + name)
            if name == "benchmark_image_build" and build["request"].get("base_image_identity") != (
                    "sha256:" + intermediate["sif_sha256"]):
                raise ValidationError("Benchmark image input does not match Software Stack output")
            from .backends.sif_policy import authorize_build
            request = build["request"]
            _check_build_evidence(record, name, build, input_base, spec)
            inputs = spec[name].get("inputs", {})
            if "resolve_script" in spec[name]:
                from .image_build import _resolved_inputs
                inputs, _ = _resolved_inputs(request.get("resolved_distributions"), spec[name]["inputs"], allow_empty=True)
                parent = build.get("base_image_identity", request.get("base_image_identity"))
                if request.get("resolver_image_identity") != parent or build.get("key") != identity(request):
                    raise ValidationError("Package resolution differs from the prepared build")
            authorize_build(spec, name, spec[name], inputs=inputs)
            mount_policy = spec["runtime"].get("backend_options", {}).get("singularity_mount_policy")
            if (request.get("validation_mount_policy") != mount_policy or
                    (mount_policy and request.get("validation_runtime_sha256") != spec["resources"]["runtime.pyz"])):
                raise ValidationError("Image and System mount policies differ")
            if uses_stack_validation(spec) and (
                    request.get("validation_contract") != STACK_VALIDATION_A
                    or build.get("validation") != STACK_VALIDATION_A):
                raise ValidationError("Build record lacks the required isolated validation")
            if "base_oci_identity" in request:
                from .resource_acquisition import valid_hash
                if (name != "image_build" or "software_stack" not in spec
                        or request["base_oci_identity"] != input_base.get("digest")
                        or build.get("key") != identity(request)):
                    raise ValidationError("Prepared Stack cache request mismatch")
                observed = build.get("base_image_identity", "")
                if not isinstance(observed, str) or not observed.startswith("sha256:"):
                    raise ValidationError("Prepared Stack lacks actual input SIF identity")
                valid_hash(observed.removeprefix("sha256:"))
            body = dict(build); expected = body.pop("record_sha256", None)
            if expected != identity(body):
                raise ValidationError("Prepared image build record mismatch")
    return base


def _lock_fields(spec, artifacts, image, environment):
    return {"schema_version": 1, "platform": spec["base"]["platform"],
            "base_request": spec["base"], "image": image,
            "requirement_pins": spec.get("requirement_pins", {}),
            "resource_hashes": spec["resources"], "artifacts": artifacts,
            "software_inventory": environment.get("constructed", {}).get("packages", {}),
            "scope": "observed-environment; dependency-distribution hashes must be in Apps requirement/recipe inputs"}


def _input_store(spec):
    return Path(spec["runtime"]["image_cache"]) / "bpce-inputs-v1"


def _check_build_evidence(record, name, build, input_base, spec):
    request = build["request"]
    observed = record["builder"].get("runtime")
    if (not isinstance(observed, dict)
            or type(request.get("schema_version")) is not int or request["schema_version"] != 1
            or type(build.get("schema_version")) is not int or build["schema_version"] != 1
            or build.get("state") != "BUILT" or build.get("key") != identity(request)
            or request.get("platform") != spec["base"]["platform"]
            or request.get("accelerator") != spec["runtime"]["gpu"]
            or request.get("runtime") != {k: observed.get(k) for k in ("name", "version")}
            or not isinstance(build.get("files"), dict)
            or build["files"].get("image.sif") != build["output_sha256"]):
        raise ValidationError("Build record differs from the preparation request")
    if input_base.get("kind") == "sif" and request.get("base_image_identity") != "sha256:" + input_base["sif_sha256"]:
        raise ValidationError("Prepared image source differs from the fixed SIF")
    root = name.replace("_", "-") + "/"
    files = record["files"]
    if identity(files.get(root + "record.json")) != identity(_json_metadata(build)):
        raise ValidationError("Prepared image build evidence differs from the recorded request")
    for rel, digest in build["files"].items():
        if rel != "image.sif" and files.get(root + rel, {}).get("sha256") != digest:
            raise ValidationError("Incomplete prepared build evidence: " + rel)


def _json_metadata(value):
    raw = json_bytes(value) + b"\n"
    return {"bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}


def _validate_prepared_claims(record, spec):
    files = record["files"]
    for name, meta in files.items():
        p = Path(name)
        if (not name or name == "." or "\0" in name or p.as_posix() != name or p.is_absolute()
                or ".." in p.parts or p.parts[0] in ("layers", "scratch", "ready.json", "record.json")
                or not isinstance(meta, dict) or set(meta) != {"sha256", "bytes"}
                or type(meta["bytes"]) is not int or meta["bytes"] < 0
                or not isinstance(meta["sha256"], str) or not re.fullmatch("[0-9a-f]{64}", meta["sha256"])):
            raise ValidationError("Invalid prepared evidence name or metadata")
    builder = record["builder"]
    if (not isinstance(builder, dict) or builder.get("gpu_runtime_validation") != "not-performed"
            or builder.get("format") != "readonly-prefixes-v1"
            or identity(builder.get("runtime_settings")) != identity(_build_runtime_settings(spec))):
        raise ValidationError("Prepared builder facts disagree with setup")
    recipe = record["recipe"]
    names = _recipe_paths(spec)
    if not isinstance(recipe, list) or len(recipe) != len(names):
        raise ValidationError("Incomplete prepared recipe")
    for name, part in zip(names, recipe):
        if (not isinstance(part, dict) or set(part) != {"path", "sha256", "text", "executable"}
                or part["path"] != name or type(part["executable"]) is not bool
                or not isinstance(part["text"], str) or part["sha256"] != spec["resources"].get(name)
                or hashlib.sha256(part["text"].encode("utf-8")).hexdigest() != part["sha256"]):
            raise ValidationError("Prepared recipe differs from frozen inputs")
    # The environment file is written by preparation. The inventory is added
    # at publication, after moving the prepared tools into their final layer.
    env = dict(record["software_environment"])
    inventory = env.pop("prepared_tools_inventory", None)
    if identity(files.get("environment.json")) != identity(_json_metadata(env)):
        raise ValidationError("Prepared environment differs from original build evidence")
    layers = {item["name"]: item["identity"] for item in record["layers"]}
    if ("python" in layers) != validate_preparation(spec)["pip"]:
        raise ValidationError("Prepared layers differ from declared dependency preparation")
    for tag in layers.values():
        if (not isinstance(tag, dict) or set(tag) != {"entries", "files", "sha256"}
                or type(tag["files"]) is not int or type(tag["entries"]) is not int
                or not 0 <= tag["files"] <= tag["entries"]
                or not isinstance(tag["sha256"], str) or not re.fullmatch("[0-9a-f]{64}", tag["sha256"])):
            raise ValidationError("Invalid prepared layer identity")
    if inventory is not None:
        if (not isinstance(inventory, dict) or inventory.get("scope") != "prepared-tools-tree"
                or identity(inventory.get("identity")) != identity(layers["tools"])
                or not isinstance(inventory.get("entries"), dict)):
            raise ValidationError("Invalid prepared tools inventory")
        entries = inventory["entries"]
        if any(not isinstance(entry, dict) or "path" in entry for entry in entries.values()):
            raise ValidationError("Invalid prepared tools inventory entry")
        rows = [dict(entries[path], path=path) for path in sorted(entries, key=Path)]
        if identity(_tree_identity_from_rows(rows)) != identity(layers["tools"]):
            raise ValidationError("Prepared tools inventory differs from layer identity")


def _validate_record(record, spec):
    strict(record, ("schema_version", "kind", "state", "plan_sha256", "plan", "image",
        "artifacts", "software_environment", "layers", "lock", "lock_sha256", "recipe",
        "files", "builder", "record_sha256"), "prepared record",
        ("schema_version", "kind", "state", "plan_sha256", "plan", "image", "artifacts",
         "software_environment", "layers", "lock", "lock_sha256", "recipe", "files", "builder", "record_sha256"))
    data = dict(record); digest = data.pop("record_sha256")
    if (type(record["schema_version"]) is not int or record["schema_version"] != 1
            or record["kind"] != "benchpark-prepared-environment"
            or record["state"] != "READY" or digest != identity(data)):
        raise ValidationError("Invalid/non-READY prepared environment record")
    if record["plan_sha256"] != identity(spec) or identity(record["plan"]) != record["plan_sha256"]:
        raise ValidationError("Prepared environment belongs to a different concrete plan")
    if (not isinstance(record["lock"], dict) or not isinstance(record["software_environment"], dict)
            or not isinstance(record["files"], dict) or not isinstance(record["image"], dict)
            or not isinstance(record["software_environment"].get("constructed", {}), dict)):
        raise ValidationError("Invalid prepared lock or activation")
    if uses_stack_validation(spec) and (
            record["lock"].get("final_validation") != STACK_VALIDATION_A
            or "final-validation.json" not in record["files"]
            or any(stage + "-admission/" + name not in record["files"]
                   for stage in ("preparation", "final")
                   for name in ("control/expected.tsv", "observed/accepted", "observed/mountinfo",
                                "observed/environment.tsv", "observed/namespaces.tsv", "release.json"))):
        raise ValidationError("Missing final validation record")
    if uses_stack_validation(spec):
        receipt = {"contract": STACK_VALIDATION_A, "layers": record["layers"], "cleanup": "removed"}
        if identity(record["files"]["final-validation.json"]) != identity(_json_metadata(receipt)):
            raise ValidationError("Prepared final validation receipt disagrees with the published layers")
    if record["lock_sha256"] != identity(record["lock"]):
        raise ValidationError("Prepared lock identity changed")
    if record["software_environment"].get("state") != "ready":
        raise ValidationError("Prepared activation is not ready")
    if record["software_environment"].get("construction") != spec["dependency_policy"]:
        raise ValidationError("Prepared construction policy mismatch")
    if "software_stack" in spec:
        expected = ({"status": "passed", "checks": len(spec["image_build"]["checks"])}
                    if "image_build" in spec else None)
        if identity(record["software_environment"].get("software_stack_validation")) != identity(expected):
            raise ValidationError("Prepared Software Stack validation missing or unexpected")
    if (uses_stack_validation(spec) and "benchmark_image_build" in spec
            and identity(record["software_environment"].get("benchmark_image_validation")) != identity({
                "status": "passed", "checks": len(spec["benchmark_image_build"]["checks"])})):
        raise ValidationError("Prepared Benchmark Image final validation missing")
    if not isinstance(record["layers"], list):
        raise ValidationError("Prepared layers must be a list")
    names = set()
    for layer in record["layers"]:
        strict(layer, ("name", "path", "target", "identity"), "prepared layer",
               ("name", "path", "target", "identity"))
        name = layer["name"]
        if (name not in ("python", "tools") or name in names
                or layer["path"] != "layers/" + name or layer["target"] != "/bpce/" + name):
            raise ValidationError("Invalid/duplicate prepared prefix")
        names.add(name)
    if "tools" not in names:
        raise ValidationError("Prepared tools prefix is missing")
    validate_prepared_artifacts(spec["artifacts"], record["artifacts"], _input_store(spec))
    expected = _lock_fields(spec, record["artifacts"], record["image"], record["software_environment"])
    keys = set(expected)
    if uses_stack_validation(spec):
        keys.add("final_validation")
    if is_disposable(spec):
        keys.add("disposable_inputs")
    if "image_build" in spec or "image_publish" in spec:
        keys.add("execution_base")
    if "benchmark_image_build" in spec:
        keys.add("software_stack_base")
    if set(record["lock"]) != keys or identity({k: record["lock"][k] for k in expected}) != identity(expected):
        raise ValidationError("Prepared lock differs from the concrete plan or result")
    if identity(record["files"].get("lock.json")) != identity(_json_metadata(record["lock"])):
        raise ValidationError("Prepared lock evidence does not identify the recorded lock")
    if is_disposable(spec):
        fixed = record["lock"].get("disposable_inputs")
        if not isinstance(fixed, dict) or set(fixed) != {"inputs_tree", "mounts"}:
            raise ValidationError("Missing fixed disposable input evidence in prepared lock")
    _validate_prepared_claims(record, spec)
    execution_base(spec, record)
    check_no_secrets(record)
    return record


def load_prepared(spec, resources, *, verify_files=True):
    """No runtime initialization, download, package installation or repair."""
    validate_setup_contract(spec)
    root = environment_root(spec, resources)
    return _read_prepared(spec, resources, root, verify_files)


def _validate_ready(ready, record, raw, spec):
    if not isinstance(record, dict):
        raise ValidationError("Invalid prepared record")
    strict(ready, ("schema_version", "plan_sha256", "record_sha256", "record_file_sha256"),
           "ready reference", ("schema_version", "plan_sha256", "record_sha256", "record_file_sha256"))
    if (type(ready["schema_version"]) is not int or ready["schema_version"] != 1
            or ready["plan_sha256"] != identity(spec)
            or ready["record_file_sha256"] != hashlib.sha256(raw).hexdigest()
            or ready["record_sha256"] != record.get("record_sha256")):
        raise ValidationError("Prepared environment reference/checksum mismatch")
    _validate_record(record, spec)


def _read_prepared(spec, resources, root, verify_files):
    if root.resolve() != root:
        raise ValidationError("Linked prepared environment directory")
    if not root.is_dir():
        raise ValidationError("ENVIRONMENT_NOT_PREPARED: run ramble workspace setup")
    ready_path, record_path = root / "ready.json", root / "record.json"
    if ready_path.is_symlink() or record_path.is_symlink():
        raise ValidationError("Symlink in prepared environment references")
    try:
        if not ready_path.is_file() or not record_path.is_file():
            raise ValidationError("Missing prepared control file")
        ready = strict_json(ready_path.read_bytes())
        raw = record_path.read_bytes()
        record = strict_json(raw)
        if not isinstance(record, dict):
            raise ValidationError("Missing prepared object")
    except (OSError, ValueError) as exc:
        raise ValidationError("ENVIRONMENT_NOT_PREPARED: missing/invalid sealed record") from exc
    _validate_ready(ready, record, raw, spec)
    if verify_files:
        _verify_resources(spec, resources)
        if is_disposable(spec) and input_tree(spec, resources) != record["lock"]["disposable_inputs"]["inputs_tree"]:
            raise ValidationError("Disposable input tree changed since Setup")
        if _recipe(spec, resources) != record["recipe"]:
            raise ValidationError("Prepared recipe does not match the staged files")
        layers = root / "layers"
        if (layers.is_symlink() or not layers.is_dir()
                or {p.name for p in layers.iterdir()} != {layer["name"] for layer in record["layers"]}):
            raise ValidationError("Unexpected prepared layers")
        for layer in record["layers"]:
            p = layers / layer["name"]
            if p.is_symlink() or not p.is_dir() or identity(tree_identity(p)) != identity(layer["identity"]):
                raise ValidationError("Prepared software prefix changed: " + layer["name"])
        files = _files(root, ("layers", "scratch", "record.json", "ready.json"))
        if identity(files) != identity(record["files"]):
            changed = next(k for k in sorted(files.keys() | record["files"].keys())
                           if identity(files.get(k)) != identity(record["files"].get(k)))
            raise ValidationError("Prepared build evidence changed: " + changed)
    return root, record


class SetupInterrupted(KeyboardInterrupt):
    """Raise into the current acquisition/preparation scope for child cleanup."""
    def __init__(self, signum):
        self.signum = signum
        super().__init__("Setup interrupted by signal " + str(signum))


@contextlib.contextmanager
def _setup_signals():
    old = {}
    if threading.current_thread() is threading.main_thread():
        def stop(signum, frame):
            raise SetupInterrupted(signum)
        for sig in (signal.SIGTERM, signal.SIGINT):
            old[sig] = signal.signal(sig, stop)
    try:
        yield
    finally:
        for sig, handler in old.items():
            signal.signal(sig, handler)


def prepare(spec, resources):
    with _setup_signals():
        return _prepare(spec, resources)


def _build_runtime_settings(spec):
    settings = copy.deepcopy(spec["runtime"])
    settings["gpu"] = "none"
    options = settings.setdefault("backend_options", {})
    options.pop("gpu_devices", None)
    options.pop("rootfs", None)
    return settings


def _validation_sessions(rt, image, work, scratch, inputs, mounts, timeout):
    from .backends.session import open_session
    from .disposable import _host_mounts
    from .preparation import _SessionPreparationPort
    if any(not entry["readonly"] for entry in mounts) or any(
            not entry["readonly"] for entry in rt.settings["backend_options"].get("site_mounts", [])):
        raise ValidationError("Validation cannot use external writable mounts")

    @contextlib.contextmanager
    def preparation_session(*args):
        with rt.setup_session_scope(work, "preparation-host"):
            with open_session(*args) as session:
                yield session

    @contextlib.contextmanager
    def final_session(shell):
        if not completed_session(work / "preparation-session/shutdown.json"):
            raise ValidationError("Preparation session did not shut down cleanly")
        if any(path.is_relative_to(scratch) for path in _host_mounts()):
            raise ValidationError("Preparation scratch is still mounted")
        layers = []
        (work / "layers").mkdir()
        for name in ("tools", "python"):
            path = scratch / name
            if path.is_symlink():
                raise ValidationError("Symlink in prepared prefix root")
            if path.is_dir():
                destination = work / "layers" / name
                path.rename(destination)
                path = destination
                _seal_tree(path)
                layers.append({"name": name, "path": "layers/" + name, "target": "/bpce/" + name,
                               "identity": tree_identity(path)})
        with rt.setup_session_scope(work, "final-validation", writable_root=True) as private:
            bind_prepared(rt, private, work, {"layers": layers})
            try:
                with open_session(rt, image, private, inputs, mounts, shell, timeout,
                                  work / "validation-session") as session:
                    yield _SessionPreparationPort(session, "validation-session"), private
            finally:
                rt.prepared_prefixes = ()
        if not completed_session(work / "validation-session/shutdown.json",
                                 observation_timeout=session.terminal_observation_timeout is True):
            raise ValidationError("Final validation session did not shut down cleanly")
        if any(tree_identity(work / layer["path"]) != layer["identity"] for layer in layers):
            raise ValidationError("Fixed prefix changed during final validation")
        atomic_json(work / "final-validation.json",
                    {"contract": STACK_VALIDATION_A, "layers": layers, "cleanup": "removed"})

    return {"session_factory": preparation_session, "final_session": final_session}


def _prepare(spec, resources):
    """Setup entrypoint: idempotent create-or-verify; never overwrite READY."""
    from .planning import validate_plan_version
    validate_plan_version(spec); validate_setup_contract(spec)
    validate_preparation(spec); validate_accelerator_contract(spec)
    resources = Path(resources).resolve()
    _verify_resources(spec, resources); _verify_platform(spec)
    from .generation import Ownership, managed
    timeout = spec["setup"]["timeout_seconds"]
    if managed(spec):
        scope = Ownership(spec, resources).setup()
    else:
        root = environment_root(spec, resources)
        if root.parent.resolve() != root.parent or (root.parent / ".locks").is_symlink():
            raise ValidationError("Linked prepared environment or lock directory")
        root.parent.mkdir(parents=True, exist_ok=True)
        @contextlib.contextmanager
        def legacy_setup():
            with resource_lock(root.parent / ".locks" / (root.name + ".lock"), timeout):
                yield root
        scope = legacy_setup()
    with scope as root:
        if root.exists() or root.is_symlink():
            _, record = load_prepared(spec, resources)
            # READY bytes alone are insufficient: a shared Base/input may have
            # disappeared since the previous setup. Verify without reacquisition.
            verifier = create_backend(_build_runtime_settings(spec))
            try:
                verifier.load_prepared_image(execution_base(spec, record), record["image"], timeout)
                inputs = materialize([a for a in record["artifacts"] if a["location"] != "attempt"],
                                     resources, root)
                if is_disposable(spec) and fixed_mounts(inputs) != record["lock"]["disposable_inputs"]["mounts"]:
                    raise ValidationError("Disposable inputs changed after Setup")
            finally:
                verifier.close()
            return record
        work = Path(tempfile.mkdtemp(prefix=".building-", dir=root.parent))
        scratch = work / "scratch"; scratch.mkdir(); (scratch / "work").mkdir()
        rt = None
        closed = False
        started = time.monotonic()
        try:
            # The build node must match CPU/OS; GPU use is validated at On, not
            # falsely certified by an import on a GPU-less setup node.
            settings = _build_runtime_settings(spec)
            rt = create_backend(settings); rt.attach_attempt(work)
            if uses_stack_validation(spec):
                from .disposable_inputs import frozen_apptainer_config
                rt.validation_config = frozen_apptainer_config(spec, resources)
            runtime_observed = rt.observe_runtime()
            stack_selected = "software_stack" in spec and "image_build" in spec
            if stack_selected:
                image = None  # Stack lookup is independent of raw OS cache.
            elif spec["setup"]["offline"]:
                image = rt.resolve_local_image(spec["base"], timeout)
            else:
                image = rt.resolve_image(spec["base"], timeout)
            image_base = spec["base"]
            image_build_record = None
            benchmark_build_record = None
            software_stack_base = None
            if "image_build" in spec:
                from .image_build import ensure_image
                image_base, image, image_build_record = ensure_image(
                    spec, resources, rt, image, work / "image-build", timeout,
                    software_stack=stack_selected)
            if "benchmark_image_build" in spec:
                # Reuse the same builder/lock/validation with a workspace-owned
                # store. This immutable READY input is not the mutable attempt.
                software_stack_base = image_base
                stage2 = dict(spec, base=image_base, image_build=spec["benchmark_image_build"])
                image_base, image, benchmark_build_record = ensure_image(
                    stage2, resources, rt, image, work / "benchmark-image-build", timeout,
                    store_root=root.parent / "benchmark-images" if managed(spec) else resources.parent / "benchmark-image-builds")
            # Publication occurs only after build validation. Later preparation
            # failures do not turn an independently valid image into a READY run.
            if "image_publish" in spec:
                from .catalog_publication import publish
                image_base, publication = publish(spec, resources, image, work, timeout)
                image = rt.resolve_local_image(image_base, timeout)
            artifacts = prepare_artifacts(spec["artifacts"], _input_store(spec),
                offline=spec["setup"]["offline"], timeout=timeout)
            inputs = resources / "inputs"
            verified_inputs = {}
            mounts = materialize([a for a in artifacts if a["location"] != "attempt"],
                                 resources, work, verified_inputs=verified_inputs)
            if is_disposable(spec):
                fixed = {"inputs_tree": input_tree(spec, resources), "mounts": fixed_mounts(mounts)}
            publish_verified_inputs(rt, scratch, work, verified_inputs)
            # No writable measurement outputs exist during software construction.
            build_spec = dict(spec, artifacts=artifacts)
            # Offline controls managed resource acquisition, not whether
            # a declared local construction recipe may execute.
            # Arbitrary recipe networking is not isolated by this policy.
            preparation_options = {}
            if getattr(getattr(rt, "capabilities", None),
                       "preparation_session", False):
                from .backends.session import open_session
                preparation_options["session_factory"] = open_session
            isolated = uses_stack_validation(spec)
            if isolated:
                preparation_options = _validation_sessions(rt, image, work, scratch, inputs, mounts, timeout)
            environment = prepare_environment(
                rt, image, scratch, inputs, mounts, build_spec, work, timeout,
                **preparation_options)
            # Re-verify inputs and image after arbitrary declared recipes. The
            # backend binds these read-only; this also detects external changes.
            _verify_resources(spec, resources)
            after_mounts = materialize([a for a in artifacts if a["location"] != "attempt"], resources, work)
            if is_disposable(spec) and (input_tree(spec, resources) != fixed["inputs_tree"]
                    or fixed_mounts(after_mounts) != fixed["mounts"]):
                raise ValidationError("Disposable inputs changed during Setup")
            rt.load_prepared_image(image_base, _image_data(image), timeout)
            # Close transport resources before publishing success.
            rt.close(); closed = True
            if any(e.get("cleanup") == "failed" for e in rt.events):
                raise ValidationError("Setup runtime cleanup failed")
            layers = []
            if not isolated:
                (work / "layers").mkdir()
            for name in ("tools", "python"):
                src = (work / "layers" if isolated else scratch) / name
                if src.is_symlink():
                    raise ValidationError("Prepared prefix root cannot be a symlink")
                if src.is_dir():
                    dest = work / "layers" / name
                    if not isolated:
                        os.rename(src, dest)
                    if name == "tools":
                        layer_identity, entries = tree_identity_with_inventory(dest)
                        environment["prepared_tools_inventory"] = {
                            "scope": "prepared-tools-tree",
                            "identity": layer_identity,
                            "entries": entries,
                        }
                    else:
                        layer_identity = tree_identity(dest)
                    layers.append({"name": name, "path": "layers/" + name,
                                   "target": "/bpce/" + name, "identity": layer_identity})
                    _seal_tree(dest)
            lock = _lock_fields(spec, artifacts, _image_data(image), environment)
            if isolated:
                final_check = strict_json((work / "final-validation.json").read_bytes())
                if ({v["name"]: v["identity"] for v in final_check["layers"]} !=
                        {v["name"]: v["identity"] for v in layers}):
                    raise ValidationError("Final validation prefix identity mismatch")
                lock["final_validation"] = STACK_VALIDATION_A
                shutil.rmtree(scratch)
            if is_disposable(spec):
                lock["disposable_inputs"] = fixed
            if "image_build" in spec or "image_publish" in spec:
                lock["execution_base"] = image_base
            if software_stack_base is not None:
                lock["software_stack_base"] = software_stack_base
            atomic_json(work / "lock.json", lock)
            record = {"schema_version": 1, "kind": "benchpark-prepared-environment", "state": "READY",
                      "plan_sha256": identity(spec), "plan": spec, "image": _image_data(image),
                      "artifacts": artifacts, "software_environment": environment, "layers": layers,
                      "lock": lock, "lock_sha256": identity(lock), "recipe": _recipe(spec, resources),
                      "files": _files(work, ("layers", "scratch")),
                      "builder": {"runtime": runtime_observed, "runtime_settings": settings,
                                  "runtime_invocations": rt.events,
                                  "duration_seconds": time.monotonic() - started,
                                  "gpu_runtime_validation": "not-performed",
                                  "format": "readonly-prefixes-v1"}}
            if image_build_record is not None:
                record["builder"]["image_build"] = image_build_record
            if benchmark_build_record is not None:
                record["builder"]["benchmark_image_build"] = benchmark_build_record
            record["record_sha256"] = identity(record)
            _validate_record(record, spec)
            atomic_json(work / "record.json", record)
            atomic_json(work / "ready.json", {"schema_version": 1, "plan_sha256": identity(spec),
                        "record_sha256": record["record_sha256"], "record_file_sha256": sha256(work / "record.json")})
            # Preserve scratch construction evidence, but it is never mounted at
            # execution. Only declared prefix artifacts are published for use.
            _seal_tree(work)
            _read_prepared(spec, resources, work, True)
            from .util import publish_validated_directory
            publish_validated_directory(work, root, root.parent, "ready.json")
            return record
        except BaseException as exc:
            if work.exists():
                # Leave incomplete attempts out of the ready namespace.
                work.chmod(0o700)
                failure = {"schema_version": 1, "state": "FAILED", "plan_sha256": identity(spec),
                           "error_type": type(exc).__name__, "error": str(exc)}
                try:
                    atomic_json(work / "failure.json", failure)
                except FileExistsError:
                    pass
                os.rename(work, root.parent / ("failed-" + root.name[:12] + "-" + uuid.uuid4().hex))
            raise
        finally:
            if rt is not None and not closed:
                rt.close()


def publish_verified_inputs(rt, scratch, attempt, observations):
    """Publish fresh host verification evidence as an internal read-only bind."""
    if not observations:
        return {}
    target = "/bpce/verified-inputs.json"
    receipt = Path(attempt) / "verified-inputs.json"
    if receipt.exists() or receipt.is_symlink():
        raise ValidationError("Verified input evidence already exists")
    with (Path(scratch) / receipt.name).open("xb"):
        pass
    atomic_json(receipt, {"schema_version": 1, "artifacts": observations})
    receipt.chmod(0o444)
    env = {"BPCE_VERIFIED_INPUTS": target,
           "BPCE_VERIFIED_INPUTS_SHA256": sha256(receipt)}
    rt.verified_input_handoff = (Mount(str(receipt.resolve()), target, True), env)
    return env


def bind_prepared(rt, scratch, root, record):
    """Only internal, verified prefixes can occupy the reserved /bpce paths."""
    mounts = []
    for layer in record["layers"]:
        source = inside(root, layer["path"], must_exist=True)
        (Path(scratch) / layer["name"]).mkdir(exist_ok=True)
        mounts.append(Mount(str(source), layer["target"], True))
    rt.prepared_prefixes = tuple(mounts)


def retain_prepared(attempt, root, record):
    """Self-contained CER evidence; later readers need no Catalog/ready store."""
    for name in ("record.json", "ready.json", "lock.json"):
        target = Path(attempt) / ("prepared-" + name)
        if target.exists() or target.is_symlink():
            raise ValidationError("Prepared evidence filename collision")
        with target.open("xb") as out:
            out.write((Path(root) / name).read_bytes())
    # Retain raw build logs/inventories as existing CER source-evidence files.
    evidence_root = Path(attempt) / "source-evidence" / "prepared-environment"
    for rel in record["files"]:
        source = inside(root, rel, must_exist=True)
        dest = inside(evidence_root, rel)
        dest.parent.mkdir(parents=True, exist_ok=True)
        with dest.open("xb") as output:
            output.write(source.read_bytes())
    return _prepared_reference(record, sha256(Path(attempt) / "prepared-record.json"))


def _prepared_reference(record, file_sha256):
    return {"schema_version": 1, "state": "READY", "plan_sha256": record["plan_sha256"],
            "evidence_root": "source-evidence/prepared-environment",
            "record": "prepared-record.json", "record_file_sha256": file_sha256,
            "record_sha256": record["record_sha256"], "lock_sha256": record["lock_sha256"],
            "verification_scope": "hash consistency; not signature/authenticity"}


def verify_cer_prepared(record):
    """Semantic binding in addition to CER files[] byte verification."""
    spec = record.get("resolved", {})
    ref = record.get("observed", {}).get("prepared_environment")
    if not uses_setup(spec):
        if is_disposable(spec) and record.get("status") == "COMPLETED":
            raise ValidationError("Completed disposable CER requires a schema 3 prepared execution")
        if ref is not None:
            raise ValidationError("Legacy CER cannot claim a setup environment")
        return
    if record.get("status") == "COMPLETED" and not ref:
        raise ValidationError("Completed schema-3 run has no prepared environment evidence")
    if record.get("status") == "COMPLETED":
        if record["observed"].get("prepared_environment_integrity_after") != "verified":
            raise ValidationError("Completed CER lacks successful prepared environment integrity check")
        if is_disposable(spec):
            effective_digest(record)
    if ref is None:
        return
    fields = ("schema_version", "state", "plan_sha256", "evidence_root", "record",
              "record_file_sha256", "record_sha256", "lock_sha256", "verification_scope")
    strict(ref, fields, "prepared reference", fields)
    if ref["plan_sha256"] != identity(spec):
        raise ValidationError("CER prepared environment plan mismatch")
    if identity(ref) != identity(_prepared_reference(ref, ref["record_file_sha256"])):
        raise ValidationError("Invalid CER prepared environment reference")
    files = record.get("files", {})
    for name in ("prepared-record.json", "prepared-ready.json", "prepared-lock.json"):
        meta = files.get(name)
        if not isinstance(meta, dict) or "kind" in meta:
            raise ValidationError("Missing or linked prepared control file: " + name)
    if files["prepared-record.json"].get("sha256") != ref["record_file_sha256"]:
        raise ValidationError("CER build record is not bound to retained evidence")


def verify_retained_prepared(root, record):
    """Reconcile archived controls and observations after files[] validation.

    Use only the copies inside the attempt, even after generation release.
    """
    verify_cer_prepared(record)
    observed = record["observed"]
    ref = observed["prepared_environment"]
    raw = (root / "prepared-record.json").read_bytes()
    prepared = strict_json(raw)
    ready = strict_json((root / "prepared-ready.json").read_bytes())
    spec = record["resolved"]
    _validate_ready(ready, prepared, raw, spec)
    if identity(ref) != identity(_prepared_reference(prepared, hashlib.sha256(raw).hexdigest())):
        raise ValidationError("CER prepared environment reference mismatch")
    files = record["files"]
    if files["prepared-lock.json"]["sha256"] != prepared["files"]["lock.json"]["sha256"]:
        raise ValidationError("CER prepared lock differs from the retained Setup lock")
    for rel, expected in prepared["files"].items():
        kept = files.get(ref["evidence_root"] + "/" + rel)
        if not kept or "kind" in kept or any(kept.get(k) != v for k, v in expected.items()):
            raise ValidationError("CER lacks original preparation evidence: " + rel)
    if record.get("status") == "COMPLETED":
        if identity(observed.get("software_environment")) != identity(prepared["software_environment"]):
            raise ValidationError("CER software observation differs from Setup")
        image = prepared["image"]
        expected = {"kind": image["kind"], "identity": image["identity"], **image["details"]}
        if identity(observed.get("image")) != identity(expected):
            raise ValidationError("CER image observation differs from Setup")
        if is_disposable(spec):
            from .disposable_inputs import verify_archived_environment
            verify_archived_environment(root, record, prepared)
