# SPDX-License-Identifier: Apache-2.0
"""Optional, setup-only construction of a derived execution image.

Recipes and package choices belong to Apps. This module never installs host
packages, selects GPU products, or adds a second execution/READY protocol.
It stages hash-pinned inputs, calls the selected backend's build port, and
hands the resulting image to the existing setup lifecycle.
"""
import copy
import hashlib
import os
from pathlib import Path
import re
import shlex
import shutil
import signal
import subprocess
import tempfile
import time
import uuid

from .artifacts import _tree_paths, owned_tree_paths
from .contracts import container_tools, executable_value
from .resource_acquisition import validate_source, acquire, resource_lock, valid_hash, _relative
from .util import ValidationError, atomic_json, check_no_secrets, identity, inside, sha256, strict, strict_json, publish_validated_directory

FORMAT = "sif-definition-v1"


def validate_build_environment(value):
    if not isinstance(value, dict):
        raise ValidationError("Build environment must be a mapping")
    check_no_secrets(value)
    for key, item in value.items():
        if (not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", key)
                or key.startswith(("BPCE_", "APPTAINER", "SINGULARITY"))
                or not isinstance(item, str) or any(c in item for c in "\x00\r\n")):
            raise ValidationError("Invalid/reserved build environment: " + str(key))
    return dict(value)


def _check_commands(commands):
    if not isinstance(commands, list) or not commands:
        raise ValidationError("image_build.checks must contain at least one container argv")
    for argv in commands:
        if (not isinstance(argv, list) or not argv
                or any(not isinstance(s, str) or any(c in s for c in "\x00\r\n") for s in argv)
                or not argv[0].startswith("/")):
            raise ValidationError("Build checks require absolute container executable argv")
        executable_value(argv[0], "Build check executable")
    return commands


def freeze_build(declaration, source_root, runtime, system_environment=None):
    """Pure init operation: freeze Apps files; never invoke a builder/network."""
    strict(declaration, ("schema_version", "format", "scripts", "files", "inputs", "tools",
                        "environment", "checks", "fakeroot", "resolve_script"), "image_build",
                       ("schema_version", "format", "scripts", "tools", "checks", "fakeroot"))
    if type(declaration["schema_version"]) is not int or declaration["schema_version"] != 1:
        raise ValidationError("Unsupported image_build schema")
    scripts = declaration["scripts"]
    if (not isinstance(scripts, list) or not scripts or not all(isinstance(v, str) for v in scripts)
            or len(set(scripts)) != len(scripts)):
        raise ValidationError("image_build.scripts must be nonempty and unique")
    files = declaration.get("files", [])
    if (not isinstance(files, list) or not all(isinstance(v, str) for v in files)
            or len(set(files)) != len(files)):
        raise ValidationError("image_build.files must be a unique list")
    for script in scripts:
        if not isinstance(script, str) or Path(script).suffix not in (".sh", ".bash"):
            raise ValidationError("Image build scripts must be .sh/.bash files")
    resources, frozen_files = {}, {}
    for rel in sorted(set(files) | set(scripts)):
        _relative(rel)
        source = inside(source_root, rel)
        if source.resolve() != source or not source.is_file():
            raise ValidationError("Build context must contain regular files only: " + rel)
        if source.stat().st_size > 2 * 1024 * 1024:
            raise ValidationError("Large build inputs must use hash-pinned acquire declarations")
        # All context files are reviewable text. Binary wheels/sources are
        # acquired using the same verified input store as model/data resources.
        try:
            raw = source.read_bytes()
            check_no_secrets(raw.decode("utf-8"))
        except UnicodeError as exc:
            raise ValidationError("Build context must be UTF-8 text") from exc
        target = "inputs/" + rel
        resources[target] = source
        frozen_files[rel] = {"resource": target, "sha256": hashlib.sha256(raw).hexdigest()}
    env = validate_build_environment(declaration.get("environment", {}))
    system_env = validate_build_environment({} if system_environment is None else system_environment)
    conflicts = {k for k in env.keys() & system_env.keys() if env[k] != system_env[k]}
    if conflicts:
        raise ValidationError("System/App build environment conflict: " + ",".join(sorted(conflicts)))
    result = {"schema_version": 1, "format": declaration["format"],
              "scripts": list(scripts), "files": frozen_files,
              "inputs": copy.deepcopy(declaration.get("inputs", {})),
              "tools": container_tools(declaration["tools"]),
              "environment": dict(env, **system_env),
              "checks": copy.deepcopy(_check_commands(declaration["checks"])),
              "fakeroot": declaration["fakeroot"]}
    if "resolve_script" in declaration:
        result["resolve_script"] = declaration["resolve_script"]
    validate_frozen_build(result, {v["resource"]: v["sha256"] for v in frozen_files.values()}, runtime)
    return result, resources


def validate_frozen_build(build, resources, runtime):
    strict(build, ("schema_version", "format", "scripts", "files", "inputs", "tools",
                   "environment", "checks", "fakeroot", "resolve_script"), "frozen image_build",
                  ("schema_version", "format", "scripts", "files", "inputs", "tools",
                   "environment", "checks", "fakeroot"))
    if type(build["schema_version"]) is not int or build["schema_version"] != 1 or build["format"] != FORMAT:
        raise ValidationError("Unsupported frozen image_build")
    if type(build["fakeroot"]) is not bool:
        raise ValidationError("image_build.fakeroot must be boolean")
    from .backends.registry import backend_class
    cls = backend_class(runtime["runtime"], runtime.get("providers", []))
    if FORMAT not in cls.capabilities.image_build_formats:
        raise ValidationError("Selected runtime does not support declared image build format")
    container_tools(build["tools"])
    validate_build_environment(build["environment"])
    _check_commands(build["checks"])
    if not isinstance(build["files"], dict) or not build["files"]:
        raise ValidationError("Frozen build context is empty")
    for rel, item in build["files"].items():
        _relative(rel)
        if any(str(parent) in build["files"] for parent in Path(rel).parents):
            raise ValidationError("Build context paths overlap")
        strict(item, ("resource", "sha256"), "build file", ("resource", "sha256"))
        if item["resource"] != "inputs/" + rel or resources.get(item["resource"]) != valid_hash(item["sha256"]):
            raise ValidationError("Build file is not bound to the staged source closure")
    if (not isinstance(build["scripts"], list) or not build["scripts"]
            or any(not isinstance(v, str) or Path(v).suffix not in (".sh", ".bash") for v in build["scripts"])
            or len(set(build["scripts"])) != len(build["scripts"])
            or not set(build["scripts"]) <= set(build["files"])):
        raise ValidationError("Build scripts are not in the fixed context")
    if "resolve_script" in build:
        script = build["resolve_script"]
        if not isinstance(script, str) or not script.endswith(".sh") or script not in build["files"]:
            raise ValidationError("Package resolution script must be a frozen build file")
    if not isinstance(build["inputs"], dict):
        raise ValidationError("Build inputs must be named acquire declarations")
    for name in build["inputs"]:
        _relative(name)
    for name, source in build["inputs"].items():
        if any(str(parent) in build["inputs"] for parent in Path(name).parents):
            raise ValidationError("Overlapping build input names")
        validate_source(source)
    check_no_secrets(build)
    return build


def run_logged(argv, log, timeout, env, *, cwd=None):
    """Bounded setup subprocess, with whole process-group cleanup on interruption."""
    log = Path(log)
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("xb") as out:
        process = subprocess.Popen(argv, stdout=out, stderr=subprocess.STDOUT,
                                   env=env, cwd=cwd, start_new_session=True)
        try:
            rc = process.wait(timeout=timeout)
        except BaseException:
            try:
                os.killpg(process.pid, signal.SIGTERM)
                process.wait(timeout=5)
            except (ProcessLookupError, subprocess.TimeoutExpired):
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                process.wait()
            raise
    from .backends.session import require_group_exit
    require_group_exit(process)
    if rc:
        raise ValidationError("Setup subprocess failed (exit %s); log: %s" % (rc, log))


def render_definition(base_path, build, context, inputs, shell, *, private_tmp=False):
    """The only host paths allowed in the definition are verified inputs.

    Never accept %setup (host execution), dynamic Bootstrap, or unpinned From
    text from Apps. Apps scripts execute under %post inside the build rootfs.
    """
    paths = [str(base_path), *(str(p) for p in context.values()), *(str(p) for p in inputs.values())]
    if any(any(c in path for c in "\x00\r\n") for path in paths):
        raise ValidationError("Invalid definition input path")
    # From is a header, not shell syntax. Quoting it would alter the path.
    text = ["Bootstrap: localimage", "From: " + str(base_path), "", "%files"]
    for rel, path in sorted(context.items()):
        text.append("    " + shlex.quote(str(path)) + " " + shlex.quote("/bpce-build/context/" + rel))
    for name, path in sorted(inputs.items()):
        text.append("    " + shlex.quote(str(path)) + " " + shlex.quote("/bpce-build/inputs/" + name))
    text += ["", "%post", "    set -eu", "    export BPCE_BUILD_CONTEXT=/bpce-build/context",
             "    export BPCE_BUILD_INPUTS=/bpce-build/inputs"]
    if private_tmp:
        for path, argument in (("/tmp", "bpce_tmp"), ("/var/tmp", "bpce_var_tmp")):
            text.append('    test "$(stat -Lc %d:%i ' + path + ')" = "{{ ' + argument + ' }}"')
        text.append("    cat /proc/self/mountinfo")
    for key, value in sorted(build["environment"].items()):
        text.append("    export " + key + "=" + shlex.quote(value))
    for rel in build["scripts"]:
        text.append("    " + shlex.join([shell, "/bpce-build/context/" + rel]))
    text += ["", "%test", "    set -eu"]
    if private_tmp:
        text.append("    /bin/bash --noprofile --norc -p /bpce-validation/guard.sh "
                    '"$BPCE_VALIDATION_TOKEN" validation-test /bin/true')
    # Require the declared final tools, not any tool from the host.
    for value in build["tools"].values():
        text.append("    command -v " + shlex.quote(value) + " >/dev/null")
    for argv in build["checks"]:
        text.append("    " + shlex.join(argv))
    return "\n".join(text) + "\n"


def _cache_files(directory):
    paths = {}
    for path in _tree_paths(directory):
        if path.is_symlink() or not (path.is_file() or path.is_dir()):
            raise ValidationError("Unexpected link or special file in build cache")
        if path.is_file():
            paths[path.relative_to(directory).as_posix()] = path
    return paths


def _validate_cache(directory, request):
    directory = Path(directory)
    if directory.resolve() != directory or not directory.is_dir():
        raise ValidationError("Invalid build cache directory")
    path = directory / "record.json"
    if path.is_symlink() or not path.is_file():
        raise ValidationError("Build cache has no record")
    record = strict_json(path.read_bytes())
    if not isinstance(record, dict) or not isinstance(record.get("files"), dict):
        raise ValidationError("Invalid build cache record")
    body = dict(record)
    digest = body.pop("record_sha256", None)
    if (type(record.get("schema_version")) is not int or record.get("schema_version") != 1
            or record.get("state") != "BUILT" or identity(record.get("request")) != identity(request)
            or record.get("key") != identity(request)
            or digest != identity(body)):
        raise ValidationError("Build cache record identity mismatch")
    if "base_oci_identity" in request:
        observed = record.get("base_image_identity", "")
        if not isinstance(observed, str) or not re.fullmatch(r"sha256:[0-9a-f]{64}", observed):
            raise ValidationError("Stack build record has no verified input SIF identity")
    files = record["files"]
    expected = {"image.def", "image.sif", "build.log", "image-info.log"}
    if not expected <= files.keys():
        raise ValidationError("Build cache lacks construction evidence")
    for name, item in request["build"]["files"].items():
        if files.get("context/" + name) != item["sha256"]:
            raise ValidationError("Build cache context differs from the fixed recipe")
    paths = _cache_files(directory)
    if set(paths) != set(files) | {"record.json"} or "record.json" in files:
        raise ValidationError("Build cache inventory changed")
    for rel, digest in files.items():
        if sha256(paths[rel]) != digest:
            raise ValidationError("Build cache content changed: " + rel)
    if "validation_contract" in request:
        required = {"build-argv.json", "test-argv.json", "test-result.json", "test.log", "image-info.log"}
        required.update("test-admission/" + name for name in
                        ("control/expected.tsv", "observed/accepted", "observed/mountinfo",
                         "observed/environment.tsv", "observed/namespaces.tsv", "release.json"))
        if record.get("validation") != request["validation_contract"] or not required <= record["files"].keys():
            raise ValidationError("Build cache lacks isolated candidate test evidence")
        result = strict_json((directory / "test-result.json").read_bytes())
        if identity(result) != identity({"exit_code": 0, "sif_sha256": record["output_sha256"], "cleanup": "removed"}):
            raise ValidationError("Invalid isolated candidate test result")
    if record["files"].get("image.sif") != record["output_sha256"]:
        raise ValidationError("Build cache output identity mismatch")
    return record


def _retain(directory, record, evidence):
    evidence.mkdir(parents=True, exist_ok=False)
    # Input blobs and SIFs remain in their content stores. Recipes, commands and
    # logs are retained in READY/CER through the existing evidence mechanism.
    for rel in record["files"]:
        if rel == "image.sif":
            continue
        source = inside(directory, rel, must_exist=True)
        target = inside(evidence, rel)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
        if sha256(target) != record["files"][rel]:
            raise ValidationError("Build cache evidence changed during retention")
    shutil.copyfile(Path(directory) / "record.json", evidence / "record.json")
    if identity(strict_json((evidence / "record.json").read_bytes())) != identity(record):
        raise ValidationError("Build cache record changed during retention")


def _plain_sif(base_image):
    if base_image is None or base_image.kind != "sif" or base_image.details.get("overlay"):
        raise ValidationError("SIF definition build requires a plain resolved SIF base")


def build_base_request(base, build):
    if "resolve_script" in build and base["kind"] == "sif":
        return {key: value for key, value in base.items() if key not in ("source", "uri")}
    return base


def _resolved_inputs(rows, declared, *, allow_empty=False):
    """Accept only immutable public locators; never persist raw solver output."""
    if not isinstance(rows, list) or (not rows and not allow_empty):
        raise ValidationError("Package solver produced no distribution records")
    inputs, packages = dict(declared), {}
    for item in rows:
        strict(item, ("filename", "name", "version", "architecture", "url", "sha256"),
               "resolved distribution", ("filename", "name", "version", "architecture", "url", "sha256"))
        filename = item["filename"]
        if not isinstance(filename, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._+%-]*", filename):
            raise ValidationError("Invalid resolved distribution filename")
        if filename in inputs or any(path.startswith(filename + "/") for path in inputs):
            raise ValidationError("Conflicting resolved distribution filename")
        for field in ("name", "version", "architecture"):
            if not isinstance(item[field], str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9.+_:~-]*", item[field]):
                raise ValidationError("Invalid resolved distribution " + field)
        url = item["url"]
        if not isinstance(url, str) or "?" in url or "#" in url:
            raise ValidationError("Resolution requires a public stable distribution URL")
        source = {"type": "https", "url": url, "sha256": item["sha256"]}
        validate_source(source)
        inputs[filename] = source
        packages[filename] = {k: item[k] for k in ("name", "version", "architecture")}
    return inputs, packages


def _resolve_build_inputs(build, spec, resources, rt, image, evidence, timeout):
    from .backends.session import completed_session, open_session
    if any(not m["readonly"] for m in rt.settings["backend_options"].get("site_mounts", ())):
        raise ValidationError("Package resolution requires read-only site mounts")
    rel = build["resolve_script"]
    entry = build["files"][rel]
    script = inside(resources, entry["resource"], must_exist=True)
    if sha256(script) != entry["sha256"]:
        raise ValidationError("Package resolution script changed")
    evidence.mkdir(mode=0o700)
    shell = spec["base"]["tools"]["shell"]
    with rt.setup_session_scope(evidence, "resolver-host") as private:
        scratch = private / "scratch"
        (scratch / "work").mkdir(parents=True)
        # Only declared, re-verified context files are visible to the solver.
        context = private / "inputs"
        for name, item in build["files"].items():
            source = inside(resources, item["resource"], must_exist=True)
            dest = context / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, dest)
            if sha256(dest) != item["sha256"]:
                raise ValidationError("Package solver context changed")
        with open_session(rt, image, scratch, context, [], shell, timeout, evidence / "session") as session:
            result = session.run([shell, "/bpce/inputs/" + rel], timeout, build["environment"], private_output=True)
            if result.returncode:
                raise ValidationError("Package resolution failed, exit " + str(result.returncode))
            try:
                rows = strict_json(result.stdout)
            except (UnicodeError, ValueError):
                raise ValidationError("Package solver did not return a distribution list") from None
            resolved = _resolved_inputs(rows, build["inputs"], allow_empty=True)
    if not completed_session(evidence / "session/shutdown.json"):
        raise ValidationError("Package resolution session was not released")
    return resolved


def ensure_image(spec, resources, rt, base_image, evidence, timeout, *, store_root=None,
                 software_stack=False):
    """Setup-only create-or-verify cache, independent of measurement parameters.

    A definition-managed Stack has a fixed OCI input, so its reuse identity
    does not depend on locally materialized Ubuntu SIF bytes. Generic derived
    builds (including Stage 2) retain their actual input-SIF cache identity.
    """
    build = validate_frozen_build(spec["image_build"], spec["resources"], spec["runtime"])
    from .backends.sif_policy import authorize_build
    stage = "benchmark_image_build" if not software_stack and "benchmark_image_build" in spec else "image_build"
    authorize_build(spec, stage, build)
    if software_stack:
        from .stack_contract import validate_frozen_stack
        validate_frozen_stack(spec)
        if base_image is not None:
            raise ValidationError("Stack lookup must precede OS image resolution")
        base_identity = {"base_oci_identity": spec["base"]["digest"]}
    else:
        _plain_sif(base_image)
        base_identity = {"base_image_identity": base_image.identity}
    observed = rt.observe_runtime()
    request = {"schema_version": 1, "base_request": build_base_request(spec["base"], build),
               **base_identity, "build": build,
               "platform": spec["base"]["platform"], "accelerator": spec["runtime"]["gpu"],
               "runtime": {k: observed[k] for k in ("name", "version")}}
    from .contracts import STACK_VALIDATION_A, uses_stack_validation
    separate_test = uses_stack_validation(spec)
    if separate_test:
        request["validation_contract"] = STACK_VALIDATION_A
        config = spec["runtime"]["backend_options"]["rootfs"].get("apptainer_config")
        request["validation_config_sha256"] = config["sha256"] if config else None
    mount_policy = spec["runtime"].get("backend_options", {}).get("singularity_mount_policy")
    if mount_policy:
        request["validation_mount_policy"] = mount_policy
        request["validation_runtime_sha256"] = spec["resources"]["runtime.pyz"]
    dynamic = "resolve_script" in build
    if dynamic:
        if not separate_test:
            raise ValidationError("Dynamic builds require isolated candidate validation")
        if spec["setup"]["offline"]:
            raise ValidationError("Offline dynamic resolution requires a fixed distribution lock")
        if software_stack:
            base_image = rt.resolve_image(spec["base"], timeout)
        _plain_sif(base_image)
        inputs, packages = _resolve_build_inputs(build, spec, resources, rt, base_image,
            Path(evidence).with_name(Path(evidence).name + "-resolution"), timeout)
        authorize_build(spec, stage, build, inputs=inputs)
        build = dict(build, inputs=inputs)
        request["resolver_image_identity"] = base_image.identity
        request["resolved_distributions"] = [
            dict(packages[name], filename=name, url=inputs[name]["url"], sha256=inputs[name]["sha256"])
            for name in sorted(packages)
        ]
    key = identity(request)
    store = Path(store_root) if store_root is not None else Path(rt.cache) / "bpce-image-builds-v1"
    final = store / "objects" / key
    if store.resolve() != store or final.parent.is_symlink():
        raise ValidationError("Linked build cache path")
    with resource_lock(store / "locks" / (key + ".lock"), timeout):
        if final.exists() or final.is_symlink():
            record = _validate_cache(final, request)
        else:
            if spec["setup"]["offline"]:
                raise ValidationError("OFFLINE_IMAGE_BUILD_MISSING: no verified derived image; arbitrary recipe networking is not inferred")
            if software_stack and base_image is None:
                # Resolve Ubuntu only on an actual miss, under the existing
                # per-object lock. A valid Stack hit works offline without it.
                base_image = rt.resolve_image(spec["base"], timeout)
                _plain_sif(base_image)
            final.parent.mkdir(parents=True, exist_ok=True)
            work = Path(tempfile.mkdtemp(prefix=".building-", dir=final.parent))
            try:
                context = {}
                for rel, item in build["files"].items():
                    src = inside(resources, item["resource"], must_exist=True)
                    if sha256(src) != item["sha256"]:
                        raise ValidationError("Build input changed: " + rel)
                    dest = inside(work / "context", rel)
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(src, dest)
                    if sha256(dest) != item["sha256"]:
                        raise ValidationError("Build input context changed during staging: " + rel)
                    context[rel] = dest
                inputs = {name: acquire(source, Path(rt.cache) / "bpce-inputs-v1", timeout=timeout)
                          for name, source in build["inputs"].items()}
                definition = work / "image.def"
                definition.write_text(render_definition(base_image.reference, build, context, inputs,
                                                       spec["base"]["tools"]["shell"], private_tmp=separate_test), encoding="utf-8")
                argv = rt.image_build_command(work / "image.sif", definition, fakeroot=build["fakeroot"])
                start = time.monotonic()
                if separate_test:
                    argv = rt.build_private_candidate(argv, work, timeout)
                else:
                    run_logged(argv, work / "build.log", timeout, rt.host_env())
                result = work / "image.sif"
                if result.is_symlink() or not result.is_file():
                    raise ValidationError("Image builder produced no regular output SIF")
                if separate_test:
                    rt.test_private_candidate(result, work, timeout)
                else:
                    rt.check_built_image(result, spec["base"]["platform"], work / "image-info.log", timeout)
                # Check the base and declared external inputs again after build.
                rt.load_prepared_image(spec["base"], {"kind": base_image.kind, "reference": base_image.reference,
                    "identity": base_image.identity, "details": dict(base_image.details)}, timeout)
                for source in build["inputs"].values():
                    acquire(source, Path(rt.cache) / "bpce-inputs-v1", offline=True, timeout=timeout)
                files = {name: sha256(p) for name, p in _cache_files(work).items()}
                record = {"schema_version": 1, "state": "BUILT", "key": key, "request": request,
                          "command": argv, "duration_seconds": time.monotonic() - start,
                          "output_sha256": files["image.sif"], "files": files,
                          "validation": "container-build-tests; GPU/workload validation not performed"}
                if separate_test:
                    record["validation"] = STACK_VALIDATION_A
                if software_stack:
                    record["base_image_identity"] = base_image.identity
                record["record_sha256"] = identity(record)
                atomic_json(work / "record.json", record)
                for path in owned_tree_paths(work):
                    if path.is_symlink():
                        raise ValidationError("Symlink in build cache")
                    path.chmod(0o555 if path.is_dir() else 0o444)
                work.chmod(0o555)
                record = _validate_cache(work, request)
                publish_validated_directory(work, final, store, "record.json")
            except BaseException as exc:
                if work.exists():
                    work.chmod(0o700)
                    atomic_json(work / "failure.json", {"state": "FAILED", "key": key,
                                "error_type": type(exc).__name__, "error": str(exc)})
                    os.rename(work, store / ("failed-" + key[:12] + "-" + uuid.uuid4().hex))
                raise
    _retain(final, record, Path(evidence))
    execution_base = {"kind": "sif", "source": str(final / "image.sif"),
                      "uri": (final / "image.sif").as_uri(), "sif_sha256": record["output_sha256"],
                      "platform": spec["base"]["platform"], "accelerator": spec["runtime"]["gpu"],
                      "tools": build["tools"]}
    image = rt.resolve_local_image(execution_base, timeout)
    return execution_base, image, record
