# SPDX-License-Identifier: Apache-2.0
"""Optional site approvals for frozen, two-stage SIF builds.

Only the System supplies the reference. Never learn permissions on a cache
miss. A policy update is checked on reuse, independently of cache identity.
"""
import hashlib
import json
from pathlib import Path

from ..resource_acquisition import valid_hash
from ..util import ValidationError, identity, strict


def approval_key(platform, accelerator, stack, stage, build):
    if stage not in ("image_build", "benchmark_image_build") or not stack:
        raise ValidationError("Build approval requires a fixed Software Stack")
    sources = [stack["definition"]["sha256"]]
    if stage == "benchmark_image_build":
        sources.append(stack["recipe"]["sha256"])
    return identity(dict(platform=platform, accelerator=accelerator, sources=sources,
                         stage=stage, build=build))


def validate_reference(ref):
    strict(ref, ("path", "sha256"), "SIF build policy", ("path", "sha256"))
    path = ref["path"]
    if (not isinstance(path, str) or not Path(path).is_absolute()
            or ".." in Path(path).parts or any(c in path for c in "\r\n\0")):
        raise ValidationError("Expected absolute SIF build policy path")
    valid_hash(ref["sha256"])


def _unique(items):
    result = dict(items)
    if len(result) != len(items):
        raise ValidationError("Duplicate SIF build approval")
    return result


def _read(ref):
    validate_reference(ref)
    path = Path(ref["path"])
    try:
        if not path.is_file() or path.resolve(strict=True) != path:
            raise ValidationError("Missing or aliased SIF build policy")
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != ref["sha256"]:
            raise ValidationError("SIF build policy changed")
        policy = json.loads(data, object_pairs_hook=_unique)
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise ValidationError("Unreadable SIF build policy") from error
    keys = ("schema_version", "builds")
    strict(policy, keys, "SIF build policy", keys)
    if (type(policy["schema_version"]) is not int or policy["schema_version"] != 1
            or not isinstance(policy["builds"], dict)):
        raise ValidationError("Invalid SIF build policy")
    return {valid_hash(key): valid_hash(value) for key, value in policy["builds"].items()}


def authorize_build(spec, stage, build, *, inputs=None):
    runtime = spec["runtime"]
    options = runtime.get("backend_options", {})
    if "sif_build_policy" not in options:
        return
    approved = _read(options["sif_build_policy"])
    key = approval_key(spec["base"]["platform"], runtime["gpu"],
                       spec.get("software_stack"), stage, build)
    if key not in approved:
        raise ValidationError("Unapproved SIF build: " + stage)
    # Resolver output is unavailable at Init. Verify it before *any* cache
    # lookup and again when handing a prepared image to an execution.
    if inputs is None and "resolve_script" in build:
        return
    if identity(build["inputs"] if inputs is None else inputs) != approved[key]:
        raise ValidationError("SIF build inputs differ from site approval")
