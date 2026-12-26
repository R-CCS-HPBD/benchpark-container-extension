# SPDX-License-Identifier: Apache-2.0
"""Validate owner-supplied task GPU allocations.

No device discovery, scheduling, masking or exclusivity inference.
"""
import re
from ..util import ValidationError, strict_json

ALLOCATION_ENV = "BPCE_TASK_GPU_ALLOCATIONS"

UUID = re.compile(
    r"(?:GPU-)?[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}"
)


def _allocation_tasks(shared_environment, count, backend):
    raw = shared_environment.get(ALLOCATION_ENV)
    if not isinstance(raw, str) or len(raw.encode()) > 65536:
        raise ValidationError("Missing or oversized GPU allocation")

    try:
        data = strict_json(raw)
    except (ValueError, RecursionError) as exc:
        raise ValidationError("Invalid GPU allocation JSON") from exc

    if (not isinstance(data, dict)
            or set(data) != {"schema_version", "gpu_backend", "tasks"}
            or type(data["schema_version"]) is not int
            or data["schema_version"] != 1
            or data["gpu_backend"] != backend
            or backend not in ("amd", "nvidia")):
        raise ValidationError("GPU allocation contract/backend mismatch")

    tasks = data["tasks"]
    if (not isinstance(tasks, dict) or len(tasks) != count
            or any(str(i) not in tasks for i in range(count))):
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


def validated_task_allocations(plan, shared_environment, backend):
    """Parse the complete owner snapshot once, including unselected ranks."""
    if (not isinstance(plan, dict) or type(plan.get("schema_version")) is not int
            or plan["schema_version"] != 2 or type(plan.get("tasks")) is not int
            or plan["tasks"] < 1 or type(plan.get("coordinator_environment")) is not list
            or ALLOCATION_ENV not in plan["coordinator_environment"]):
        raise ValidationError("GPU allocation requires frozen coordinator input")

    return _allocation_tasks(shared_environment, plan["tasks"], backend)


def task_gpu_uuids(plan, shared_environment, rank, backend):
    tasks = validated_task_allocations(plan, shared_environment, backend)
    if type(rank) is not int or not 0 <= rank < plan["tasks"]:
        raise ValidationError("Invalid allocation task rank")

    return list(tasks[str(rank)])


def serial_gpu_uuids(shared_environment, backend):
    """Explicit Owner allocation for one serial execution."""
    if backend not in ("amd", "nvidia"):
        raise ValidationError("Unsupported serial allocation backend")
    return list(_allocation_tasks(shared_environment, 1, backend)["0"])
