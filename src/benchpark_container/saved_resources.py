# SPDX-License-Identifier: Apache-2.0
"""Recover only System-declared limits for new experiments on saved Slurm data.

Used at experiment init only. Do not import a live System, load a pickle,
rewrite a snapshot or infer permissions from the requested experiment.
"""
import hashlib
from pathlib import Path
import shlex

from benchpark_integration.repository_provider import (
    SystemRepositoryProvider, installed_providers, repository_descriptor, repository_names,
)
from benchpark_integration.support.io import present, unique_yaml

from .util import ValidationError, identity


def _conflict(field):
    raise ValidationError("Saved System conflict: " + field +
                          ". Check the saved System or run benchpark system init in a new directory.")


def _load(root, name):
    path = root / (name + ".yaml")
    if path.is_symlink() or not path.is_file():
        _conflict(path.name)
    raw = path.read_bytes()
    parsed = unique_yaml(raw, str(path))
    return parsed, hashlib.sha256(raw).hexdigest()


def _profile(name, namespace=None):
    found = []
    for provider in installed_providers().values():
        if not isinstance(provider, SystemRepositoryProvider):
            continue
        repo = Path(provider.paths()["systems"])
        metadata = repository_descriptor(repo)
        # A misspelled short name must not disable a known provider's policy.
        if "legacy_slurm_limits" in metadata and (
                namespace == metadata["namespace"] or name in repository_names(repo, "systems")):
            found.append(metadata)
    if len(found) > 1:
        _conflict("ambiguous System provider")
    return found[0] if found else None


def _partition_profile(root):
    if not present(root / "variables.yaml"):
        return None
    source, _ = _load(root, "variables")
    variables = source.get("variables", {})
    queue = variables.get("queue")
    if variables.get("scheduler") != "slurm" or not isinstance(queue, str):
        return None
    provider = _profile(queue)
    if provider is not None:
        return provider["legacy_slurm_limits"]["queues"].get(queue)
    return None


def saved_allocation(directory):
    root = Path(directory)
    if not present(root / "system_id.yaml"):
        if _partition_profile(root) is not None:
            _conflict("system_id.yaml")
        return None
    saved, system_sha = _load(root, "system_id")
    info = saved["system"]
    spec = info["spec"]
    qualified, _, _ = spec.partition(" ")
    namespace, _, name = qualified.rpartition(".")
    metadata = _profile(name, namespace)
    matches = hashlib.sha256(spec.encode()).hexdigest() == info.get("config-hash")
    if not metadata:
        # The hash covers only the spec, not the saved class or partition.
        # Never assign a provider on the strength of a partition alone.
        prior = _partition_profile(root)
        if prior is not None:
            if not matches:
                _conflict("config-hash")
            if prior.get("system_class") and prior["system_class"] == info.get("name"):
                _conflict("System class")
        return None
    if namespace and namespace != metadata["namespace"]:
        _conflict("provider")
    if not matches:
        _conflict("config-hash")
    site = metadata["legacy_slurm_limits"]
    if name not in site["queues"]:
        _conflict("unrecognized saved queue")
    profile = site["queues"][name]
    if "system_class" in profile and "name" in info and info["name"] != profile["system_class"]:
        _conflict("System class")
    source, variables_sha = _load(root, "variables")
    variables = source["variables"]
    args = {}
    for word in shlex.split(spec)[1:]:
        key, sep, value = word.partition("=")
        if sep:
            if key in args:
                _conflict(key)
            args[key] = value
    if args.get("queue") != name or args.get("slurm_node_access") not in ("upstream", "shared"):
        _conflict("queue or node access")
    shared = args["slurm_node_access"] == "shared"
    if shared and "required_step" in profile:
        _conflict("slurm_shared_node")
    fixed = {"scheduler": "slurm", "queue": name, "max_nodes": site["max_nodes"],
             "sys_gpus_per_node": profile["gpus"]}
    for field in ("sys_cores_per_node", "sys_mem_per_node_GB"):
        if field in variables:
            fixed[field] = variables[field]
    if profile.get("require_bank"):
        if not args.get("bank") or args["bank"] == "none":
            _conflict("bank")
        fixed["bank"] = args["bank"]
    required = profile.get("required_batch_options", [])
    user = args.get("extra_batch_opts", "none")
    user = "" if user == "none" else user
    batch = "\n".join(required + ([user] if user else []))
    expected = dict(fixed, bank=fixed.get("bank"), timeout=args["timeout"],
                    n_gpus=profile["request"], slurm_shared_node=1 if shared else None,
                    extra_batch_opts=batch or None)
    for field, value in expected.items():
        actual = variables.get(field)
        if type(actual) is not type(value) or actual != value:
            _conflict(field)
    limits = {"fixed": fixed, "max_minutes": site["max_minutes"],
              "max_gpus_per_node": profile.get("max_gpus_per_node", profile["gpus"]),
              "default_gpus": profile["request"], "allow_shared": shared,
              "required_batch_options": required, "user_batch_options": user}
    if "required_step" in profile:
        limits["required_step"] = profile["required_step"]
    return limits, {"provider": metadata["namespace"], "system_id_sha256": system_sha,
                    "variables_sha256": variables_sha, "declaration_sha256": identity(site)}
