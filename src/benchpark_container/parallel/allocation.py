# SPDX-License-Identifier: Apache-2.0
"""Validate owner-supplied task GPU allocations.

No device discovery, scheduling, masking or exclusivity inference.
"""
import json
import re
from ..util import ValidationError

ALLOCATION_ENV = "BPCE_TASK_GPU_ALLOCATIONS"

UUID = re.compile(
    r"(?:GPU-)?[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}"
)


def _unique_pairs(items):
    result = {}
    for key, value in items:
        if key in result:
            raise ValidationError("Duplicate allocation key")
        result[key] = value
    return result


def _allocation_tasks(shared_environment, expected, backend):
    raw = shared_environment.get(ALLOCATION_ENV)
    if not isinstance(raw, str) or len(raw.encode()) > 65536:
        raise ValidationError("Missing or oversized GPU allocation")

    try:
        data = json.loads(raw, object_pairs_hook=_unique_pairs)
    except ValueError as exc:
        raise ValidationError("Invalid GPU allocation JSON") from exc

    if (not isinstance(data, dict)
            or set(data) != {"schema_version", "gpu_backend", "tasks"}
            or type(data["schema_version"]) is not int
            or data["schema_version"] != 1
            or data["gpu_backend"] != backend
            or backend == "none"):
        raise ValidationError("GPU allocation contract/backend mismatch")

    tasks = data["tasks"]
    if not isinstance(tasks, dict) or set(tasks) != expected:
        raise ValidationError("GPU allocation task membership mismatch")

    seen = set()
    for values in tasks.values():
        if not isinstance(values, list) or not values:
            raise ValidationError("GPU allocation must contain UUIDs")
        for value in values:
            if not isinstance(value, str) or not UUID.fullmatch(value):
                raise ValidationError("Invalid GPU allocation UUID")
            canonical = value.lower().removeprefix("gpu-").replace("-", "")
            if canonical in seen:
                raise ValidationError("GPU allocation overlap")
            seen.add(canonical)

    return tasks


def task_gpu_uuids(plan, shared_environment, rank, backend):
    if (plan.get("schema_version") != 2
            or ALLOCATION_ENV not in plan.get("coordinator_environment", [])):
        raise ValidationError("GPU allocation requires frozen coordinator input")

    expected = {str(i) for i in range(plan["tasks"])}
    tasks = _allocation_tasks(shared_environment, expected, backend)
    if type(rank) is not int or str(rank) not in expected:
        raise ValidationError("Invalid allocation task rank")

    return list(tasks[str(rank)])


def serial_gpu_uuids(shared_environment, backend):
    """Explicit Owner allocation for one serial execution."""
    if backend not in ("amd", "nvidia"):
        raise ValidationError("Unsupported serial allocation backend")
    return list(_allocation_tasks(shared_environment, {"0"}, backend)["0"])
