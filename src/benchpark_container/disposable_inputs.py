# SPDX-License-Identifier: Apache-2.0
"""Identities of the inputs *actually* presented to a disposable workload."""
import hashlib
import os
import re
from pathlib import Path

from .artifacts import content_identity, materialize
from .backends.base import GPU_ENV, gpu_environment
from .util import ValidationError, identity, inside, sha256, strict_json


def is_disposable(spec):
    return "rootfs" in spec.get("runtime", {}).get("backend_options", {})


def receipt_resource_name(receipt):
    digest = receipt.get("sha256")
    if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
        raise ValidationError("Invalid disposable mount receipt hash")
    return "disposable/mount-receipt-" + digest + ".json"


def frozen_mount_receipt(spec, resources):
    receipt = spec["runtime"]["backend_options"]["rootfs"].get("mount_receipt")
    if receipt is None:
        return None
    name = receipt_resource_name(receipt)
    path = inside(resources, name, must_exist=True)
    if (spec["resources"].get(name) != receipt["sha256"] or not path.is_file()
            or path.is_symlink() or sha256(path) != receipt["sha256"]):
        raise ValidationError("Frozen disposable mount receipt mismatch")
    return path


def config_resource_name(ref):
    return receipt_resource_name(ref).replace("mount-receipt-", "apptainer-config-").replace(".json", ".conf")


def frozen_apptainer_config(spec, resources):
    ref = spec["runtime"]["backend_options"]["rootfs"].get("apptainer_config")
    if ref is None:
        return None
    name = config_resource_name(ref)
    path = inside(resources, name, must_exist=True)
    if (spec["resources"].get(name) != ref["sha256"] or not path.is_file()
            or path.is_symlink() or sha256(path) != ref["sha256"]):
        raise ValidationError("Frozen Apptainer configuration mismatch")
    return path


def input_tree(spec, resources):
    """Check entry membership and shape. Resource bytes are verified by load_prepared."""
    root = Path(resources) / "inputs"
    declared = {k[len("inputs/"):]: v for k, v in spec["resources"].items()
                if k.startswith("inputs/")}
    if root.is_symlink() or (root.exists() and not root.is_dir()):
        raise ValidationError("Disposable inputs root must be a directory")
    if not root.exists():
        if declared:
            raise ValidationError("Disposable inputs directory is missing")
        return None

    allowed_dirs = {p.as_posix() for name in declared for p in Path(name).parents}
    entries = {}
    for path in root.rglob("*"):
        name = path.relative_to(root).as_posix()
        if path.is_dir() and not path.is_symlink():
            if name not in allowed_dirs:
                raise ValidationError("Unlisted directory in disposable inputs: " + name)
            continue
        if name not in declared or not path.is_file():
            raise ValidationError("Unexpected entry in disposable inputs: " + name)
        entry = {"sha256": declared[name], "executable": bool(path.stat().st_mode & 0o111)}
        if path.is_symlink():
            target = os.readlink(path)
            if os.path.isabs(target) or not path.resolve(strict=True).is_relative_to(root):
                raise ValidationError("Link leaves disposable inputs: " + name)
            entry["link"] = target
        entries[name] = entry
    if set(entries) != set(declared):
        raise ValidationError("Disposable inputs directory differs from the declared files")
    return identity(entries)


def fixed_mounts(mounts):
    """Reuse materialize's content scan, including the entire tree for directories."""
    fixed = {}
    for mount in mounts:
        if mount["location"] == "attempt":
            if mount["readonly"]:
                raise ValidationError("Attempt output declared read-only")
            continue
        if mount["readonly"] is not True:
            raise ValidationError("Writable external input in disposable execution")
        if "observed_tree" in mount:
            value = {"kind": "directory", "sha256": mount["observed_tree"]["sha256"]}
        else:
            source = Path(mount["resolved_source"])
            value = {"kind": "file", "sha256": mount["observed_sha256"],
                     "executable": bool(source.stat().st_mode & 0o111)}
        fixed[mount["target"]] = value
    return fixed


def verify_after(spec, resources, prepared, mounts):
    """Reverify live external sources after execution. READY verification covers prefixes/SIF/resources."""
    observed = materialize([a for a in prepared["artifacts"] if a["location"] != "attempt"],
                           resources, None)
    if fixed_mounts(observed) != prepared["lock"]["disposable_inputs"]["mounts"]:
        raise ValidationError("Disposable mounted input changed during execution")
    before_sources = {m["target"]: m["resolved_source"] for m in mounts if m["readonly"]}
    if before_sources != {m["target"]: m["resolved_source"] for m in observed}:
        raise ValidationError("Disposable mounted input source changed during execution")
    frozen_apptainer_config(spec, resources)
    receipt_path = frozen_mount_receipt(spec, resources)
    if receipt_path is not None:
        receipt = strict_json(receipt_path.read_bytes())
        for name, expected in receipt["configuration"].items():
            if sha256(Path(name)) != expected:
                raise ValidationError("Qualified runtime configuration changed: " + name)
        seen = {Path(m["resolved_source"]): (m["observed_tree"]["sha256"] if "observed_tree" in m
                                           else m["observed_sha256"]) for m in observed}
        for mount in receipt["mounts"]:
            source = Path(mount["source"]).resolve(strict=True)
            if source not in seen:
                seen[source] = content_identity(source)["sha256"]
            if seen[source] != mount["sha256"]:
                raise ValidationError("Qualified runtime mount changed: " + mount["target"])


def _execution_view(spec, environment, runtime_observation, *, allocation=None):
    """Use recorded allocation data for review, never the reviewer's device masks."""
    backend = spec["runtime"]["runtime"]
    options = dict(spec["runtime"]["backend_options"])
    policy = dict(options.pop("rootfs"))
    policy.pop("retention", None)  # Post-measurement policy, not initial state.
    config = policy.pop("apptainer_config", None)
    if config is not None:
        policy["apptainer_config_sha256"] = config["sha256"]
    receipt = policy.pop("mount_receipt", None)
    if receipt is not None:
        policy["mount_receipt_sha256"] = receipt["sha256"]
    # These locations select host-side tools/storage. Runtime version and receipt
    # and verified target identities characterize the managed container view.
    for name in ("config_dir", "control_timeout_seconds", "endpoint"):
        options.pop(name, None)
    site_mounts = options.pop("site_mounts", ())
    if site_mounts:
        options["site_mounts"] = sorted((m["target"], m["readonly"]) for m in site_mounts)
    env = dict(environment)
    if spec.get("parallel"):
        env.pop("BPCE_GROUP_ATTEMPT_ID", None)
    # This internal receipt includes filesystem fingerprints specific to a copy.
    # The artifact bytes that it attests to are already present in fixed above.
    env.pop("BPCE_VERIFIED_INPUTS_SHA256", None)
    env.update(gpu_environment(env, spec["runtime"].get("gpu"), allocation=allocation))
    env.setdefault("HOME", "/bpce/home")
    env.setdefault("TMPDIR", "/bpce/tmp")
    env.setdefault("XDG_CACHE_HOME", "/bpce/cache")
    return {
        "environment_sha256": identity(env),
        "platform": spec["base"]["platform"],
        "runtime": backend,
        "runtime_version": (runtime_observation or {}).get("version"),
        "accelerator": spec["runtime"].get("gpu", "none"),
        "runtime_options": options,
        "rootfs": policy,
    }


def effective_environment(spec, prepared, image, mounts, environment, script, resources,
                          *, runtime_observation=None):
    """A comparison of managed initial inputs. Omit host locations and per-attempt IDs."""
    fixed = prepared["lock"]["disposable_inputs"]
    if fixed_mounts(mounts) != fixed["mounts"] or input_tree(spec, resources) != fixed["inputs_tree"]:
        raise ValidationError("Disposable input identity differs from Setup")
    overlay = image.details.get("overlay")
    image_id = image.reference if image.kind == "oci" else image.identity
    components = {
        "image": {"kind": image.kind, "identity": image_id},
        "overlay_sha256": overlay["sha256"] if overlay else None,
        "prefixes": {layer["target"]: layer["identity"] for layer in prepared["layers"]},
        "fixed_inputs": fixed,
        "script_sha256": sha256(script),
        "shell": prepared["software_environment"]["tools"]["shell"],
        **_execution_view(spec, environment, runtime_observation),
        "outputs": {m["target"]: m.get("sharing_scope", "attempt")
                    for m in mounts if m["location"] == "attempt"},
    }
    return {"schema_version": 1, "components": components, "sha256": identity(components)}


def verify_disposable_invocations(attempt, events, expected_count, files=None, *,
                                  payload_outcome=(0, "COMPLETED"), policy=None, runtime_version=None):
    """Validate the same invocation receipts during execution and archived CER checks."""
    if not isinstance(events, list) or len(events) != expected_count:
        raise ValidationError("Missing or unexpected disposable runtime invocation")
    seen = set()
    for index, event in enumerate(events):
        token = event.get("invocation_id") if isinstance(event, dict) else None
        if not isinstance(token, str) or not re.fullmatch(r"[0-9a-f]{32}", token) or token in seen:
            raise ValidationError("Invalid or repeated disposable invocation ID")
        seen.add(token)
        if policy is not None:
            if identity(event.get("rootfs")) != identity(dict(policy, initial_state="fresh-empty-upper")):
                raise ValidationError("Disposable invocation policy differs from the plan")
            role = "payload" if index == len(events) - 1 else "probe"
            # Older disposable records predate the role marker; it is mandatory
            # when retention is enabled because probe state must never persist.
            if event.get("role", role if "retention" not in policy else None) != role:
                raise ValidationError("Disposable invocation role differs from the plan")
        admission = event.get("admission") or {}
        if (not isinstance(admission, dict) or admission.get("status") != "verified"
                or admission.get("scope") != "managed-filesystem"):
            raise ValidationError("DISPOSABLE_MOUNT_REJECTED: no verified mount observation")
        name = "mounts-" + token + ".json"
        path = Path(attempt) / name
        if admission.get("observed_mounts_file") != name or path.is_symlink() or not path.is_file():
            raise ValidationError("DISPOSABLE_INTEGRITY_FAILED: mount evidence missing or changed")
        proof = path.read_bytes()
        digest = hashlib.sha256(proof).hexdigest()
        if (digest != admission.get("observed_mounts_sha256")
                or (files is not None and files.get(name, {}).get("sha256") != digest)):
            raise ValidationError("DISPOSABLE_INTEGRITY_FAILED: mount evidence missing or changed")
        data = strict_json(proof)
        expected = data.get("expected_mounts") if isinstance(data, dict) else None
        if (not isinstance(expected, list) or not expected
                or any(not isinstance(row, str) or not row or "\n" in row for row in expected)
                or not isinstance(data.get("mountinfo"), list) or not data["mountinfo"]
                or data.get("invocation_id") != token or "status" in data or "error" in data):
            raise ValidationError("Invalid disposable mount observation")
        plan_digest = hashlib.sha256(("\n".join(expected) + "\n").encode("utf-8")).hexdigest()
        if plan_digest != data.get("mount_plan_sha256") or plan_digest != admission.get("mount_plan_sha256"):
            raise ValidationError("Recorded mount plan differs from the verified invocation plan")
        namespaces = data.get("namespaces")
        if (not isinstance(namespaces, dict) or set(namespaces) != {"mnt", "ipc", "pid"} or any(
                not isinstance(value, str) or not re.fullmatch(r"[0-9]+:[0-9]+", value)
                for value in namespaces.values())):
            raise ValidationError("Missing or malformed disposable namespace evidence")
        if len(set(namespaces.values())) != 3:
            raise ValidationError("Repeated disposable namespace evidence")
        lines = data["mountinfo"]
        if any(not isinstance(row, str) or not row or "\n" in row for row in lines):
            raise ValidationError("Invalid recorded mountinfo")
        raw_digest = hashlib.sha256(("\n".join(lines) + "\n").encode("utf-8")).hexdigest()
        if raw_digest != data.get("mountinfo_sha256"):
            raise ValidationError("Recorded mountinfo differs from its verified snapshot")
        from .disposable import retain_requested, validate_mount_history
        # Pre-contract R3 archives have no mount_contract. Current workers always write it.
        if "mount_contract" in data or "mount_contract" in admission or files is None:
            if (data.get("mount_contract") != "managed-storage-v1"
                    or admission.get("mount_contract", "managed-storage-v1") != data["mount_contract"]):
                raise ValidationError("Unsupported disposable mount contract")
            site = data.get("site_receipt")
            if (site is not None) != ("mount_receipt" in (policy or {})):
                raise ValidationError("Unexpected or missing disposable site receipt")
            validate_mount_history(expected, lines, site_receipt=site, runtime_version=runtime_version)
        outcome = event.get("process_result")
        code, state = payload_outcome if index == len(events) - 1 else (0, "COMPLETED")
        if (not isinstance(outcome, dict) or type(outcome.get("exit_code")) is not int
                or outcome != {"state": state, "exit_code": code}):
            raise ValidationError("Disposable invocation outcome differs from the owner's result")
        if event.get("cleanup") == "retained":
            retained = event.get("retained_state") or {}
            if not isinstance(retained, dict):
                raise ValidationError("DISPOSABLE_CLEANUP_UNCONFIRMED: invalid retained state")
            driver = event.get("rootfs", {}).get("driver")
            locator = retained.get("locator")
            sif_ok = (driver == "ext3" and retained.get("kind") == "sif-ext3"
                      and locator == ".runtime/" + token + "/rootfs.ext3"
                      and event.get("release_basis") == "contained-foreground-exit-and-verified-namespace")
            docker_ok = (driver == "native" and retained.get("kind") == "docker-container"
                         and isinstance(locator, str) and re.fullmatch(r"[0-9a-f]{64}", locator)
                         and locator == event.get("container_id")
                         and event.get("release_basis") == "verified-stopped-container"
                         and isinstance(event.get("container_state"), dict)
                         and event["container_state"].get("Running") is False)
            if not retain_requested(event) or not (sif_ok or docker_ok):
                raise ValidationError("DISPOSABLE_CLEANUP_UNCONFIRMED: invalid retained state")
        elif event.get("cleanup") != "removed" or "retained_state" in event or retain_requested(event):
            raise ValidationError("DISPOSABLE_CLEANUP_UNCONFIRMED: resources were not released as requested")


def _verify_mounts(mounts, outputs, fixed):
    """Do not stat the runtime host's paths when reviewing an archive."""
    if not isinstance(mounts, list):
        raise ValidationError("Missing disposable mounts")
    seen = set()
    for mount in mounts:
        target = mount.get("target") if isinstance(mount, dict) else None
        if not isinstance(target, str) or target in seen:
            raise ValidationError("Invalid or duplicate disposable mounts")
        seen.add(target)
        if mount.get("location") == "attempt":
            if (mount.get("readonly") is not False or target not in outputs
                    or mount.get("sharing_scope", "attempt") != outputs[target]):
                raise ValidationError("Disposable output scope differs from the prepared plan")
        else:
            item = fixed.get(target)
            tree = mount.get("observed_tree")
            kind = "directory" if isinstance(tree, dict) else "file"
            digest = tree.get("sha256") if kind == "directory" else mount.get("observed_sha256")
            if (mount.get("readonly") is not True or not isinstance(item, dict)
                    or kind != item.get("kind") or digest != item.get("sha256") or not digest):
                raise ValidationError("Disposable fixed mounts differ from the prepared plan")
    if seen != set(outputs) | set(fixed):
        raise ValidationError("Incomplete disposable mounts")


def verify_archived_environment(root, record, prepared):
    """Bind the comparison to the retained READY record and verified invocation evidence."""
    effective_digest(record)
    spec, observed = record["resolved"], record["observed"]
    components = observed["effective_environment"]["components"]
    image = prepared["image"]
    image_id = image["reference"] if image["kind"] == "oci" else image["identity"]
    overlay = image["details"].get("overlay")
    environment = observed.get("execution_environment")
    allocation = observed.get("allocation")
    runtime = observed.get("runtime")
    if (not isinstance(environment, dict) or not isinstance(allocation, dict)
            or not isinstance(runtime, dict) or not runtime.get("version")):
        raise ValidationError("Incomplete effective environment observations")
    binding = observed.get("container_binding")
    if binding is not None:
        masks = {key: str(environment[key]) for key in GPU_ENV if key in environment}
        masks.update(gpu_environment(masks, spec["runtime"].get("gpu"), allocation=allocation))
        if (not isinstance(binding, dict) or binding.get("device_visibility") != masks
                or binding.get("accelerator") != spec["runtime"].get("gpu", "none")):
            raise ValidationError("Recorded device visibility differs from the original allocation")
    shared = set((spec.get("parallel") or {}).get("shared_outputs", []))
    outputs = {m["target"]: "group" if m["name"] in shared else "attempt"
               for m in prepared["artifacts"] if m["location"] == "attempt"}
    _verify_mounts(observed.get("mounts"), outputs, prepared["lock"]["disposable_inputs"]["mounts"])
    expected = {
        "image": {"kind": image["kind"], "identity": image_id},
        "overlay_sha256": overlay["sha256"] if overlay else None,
        "prefixes": {layer["target"]: layer["identity"] for layer in prepared["layers"]},
        "fixed_inputs": prepared["lock"]["disposable_inputs"],
        "shell": prepared["software_environment"]["tools"]["shell"],
        "outputs": outputs,
        **_execution_view(spec, environment, runtime, allocation=allocation),
        "script_sha256": hashlib.sha256(("set -euo pipefail\n" + "\n".join(spec["command"]) + "\n").encode()).hexdigest(),
    }
    if identity(components) != identity(expected):
        raise ValidationError("Managed effective environment differs from retained execution evidence")
    uses_probe = "profiler_launch" in observed and spec.get("profiler", {}).get("job_api_version", 1) == 2
    verify_disposable_invocations(root, observed.get("runtime_invocations"), 2 if uses_probe else 1, record["files"],
                                  policy=spec["runtime"]["backend_options"]["rootfs"],
                                  runtime_version=runtime["version"])


def require_completed_disposable(record):
    """Reject non-comparable attempts before looking for their evidence."""
    spec = record.get("resolved", {})
    if spec.get("schema_version") != 3 or not is_disposable(spec) or record.get("status") != "COMPLETED":
        raise ValidationError("Effective-environment comparison needs completed disposable runs")


def effective_digest(record):
    """Validate the recorded environment components, without reading evidence files."""
    require_completed_disposable(record)
    observed = record["observed"]
    entry = observed.get("effective_environment")
    if (not isinstance(entry, dict) or type(entry.get("schema_version")) is not int
            or entry["schema_version"] != 1
            or not isinstance(entry.get("components"), dict)
            or entry.get("sha256") != identity(entry["components"])
            or observed.get("prepared_environment_integrity_after") != "verified"
            or observed.get("disposable_integrity") != "verified"):
        raise ValidationError("Missing or inconsistent disposable environment evidence")
    return entry["sha256"]


def require_same_effective_environment(left, right):
    digest = effective_digest(left)
    if digest != effective_digest(right):
        raise ValidationError("Managed effective environments differ")
    return digest
