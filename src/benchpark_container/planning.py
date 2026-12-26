# SPDX-License-Identifier: Apache-2.0
"""Pure versioned execution-plan validation; no runtime/collector imports."""
import json
import math
import re
from .util import ValidationError, identity, expand, check_no_secrets
from .contracts import (validate_accelerator_contract, validate_preparation,
                        validate_environment, validate_targets)
from .reproducibility_rules import validate_model_artifacts


def validate_plan_header(plan, *, archived=False):
    """Check portable fields before traversing a plan or reading older CERs."""
    if not isinstance(plan, dict) or (
            (not archived or "schema_version" in plan)
            and (type(plan.get("schema_version")) is not int or plan["schema_version"] not in (1, 2, 3))):
        raise ValidationError("Unsupported execution plan schema_version; expected 1, 2 or 3")
    runtime = plan.get("runtime", {})
    if not isinstance(runtime, dict) or not isinstance(runtime.get("backend_options", {}), dict):
        raise ValidationError("Invalid execution plan runtime or backend options")
    if "profiler" in plan:
        profiler = plan["profiler"]
        if (type(profiler) is not dict or type(profiler.get("enabled")) is not bool
                or (not profiler["enabled"] and set(profiler) != {"enabled"})):
            raise ValidationError("Invalid Profiler switch or conflicting disabled plan")


def validate_plan_version(plan):
    validate_plan_header(plan)
    from .environment_snapshot import validate_environment_binding, validate_frozen_catalog
    validate_frozen_catalog(plan)
    base = plan.get('base', {})
    snapshot = validate_environment_binding(base)
    if "rootfs" in plan.get("runtime", {}).get("backend_options", {}):
        if plan["schema_version"] != 3:
            raise ValidationError("Disposable rootfs requires a schema 3 prepared execution plan")
        from .disposable import validate_rootfs
        validate_rootfs(plan["runtime"])
    if plan['schema_version'] == 3:
        from .contracts import validate_setup_contract
        validate_setup_contract(plan)
    else:
        if any(k in plan for k in ('preparation_lifecycle', 'setup', 'image_build', 'image_publish', 'software_stack', 'benchmark_image_build')):
            raise ValidationError('Legacy plan cannot carry a setup lifecycle')
        if (plan['schema_version'] == 2) != (snapshot is not None):
            raise ValidationError('Environment snapshot requires execution plan schema_version=2')
    return plan


def _condition_payload(data):
    """Existing scientific condition projection; preserve legacy identity."""
    scientific = {k: data[k] for k in ("benchmark", "base", "runtime", "requirements",
        "setup_scripts", "artifacts", "parameters", "resources", "environment", "command",
        "dependency_policy", "provenance", "protected_packages", "smoke_imports", "benchmark_content_sha256") if k in data}
    if data.get('schema_version') == 3:
        scientific['preparation_lifecycle'] = data['preparation_lifecycle']
        scientific['setup'] = data['setup']
        for key in ('image_build', 'image_publish', 'software_stack', 'benchmark_image_build'):
            if key in data:
                scientific[key] = data[key]
    if "resource_request" in data:
        scientific["resource_request"] = data["resource_request"]
    if 'parallel' in data:
        scientific['parallel'] = data['parallel']
    if 'profiler' in data:
        scientific['profiler'] = data['profiler']
    for key in ("n_repeats", "repeat_index", "experiment_run_dir"):
        scientific["parameters"] = {k: v for k, v in scientific["parameters"].items() if k != key}
    return scientific


def workload_identity(data):
    """Concrete owner workload identity, independent of profiling assets."""
    scientific = _condition_payload(data)
    scientific.pop("profiler", None)
    scientific["resources"] = {
        k: v for k, v in scientific.get("resources", {}).items()
        if not k.startswith(("profiler/bundle/", "profiler/selection/"))
    }
    for key in ("schema_version", "timeout_seconds", "executables"):
        if key in data:
            scientific[key] = data[key]
    return identity({"schema_version": 1,
                     "kind": "benchpark-owner-workload",
                     "workload": scientific})


def worker_argv(resources, spec, path, digest):
    """The single coordinator launched by the standard Ramble template."""
    args = [spec["runtime"]["worker_python"], str(resources / "runtime.pyz"),
            "--spec", str(path), "--spec-sha256", digest, "--resources", str(resources),
            "--run-root", str(resources.parent / "runs" / spec["condition_id"])]
    if spec.get("parallel") is not None:
        args.append("--parallel-launch")
    return args


def validate_command(command):
    if (not isinstance(command, (list, tuple))
            or any(not isinstance(line, str) or "\x00" in line for line in command)
            or not any(line.strip() for line in command)):
        raise ValidationError("Expected a nonempty command with text lines")


def _measurement(key, value):
    if (not isinstance(value, (str, bool, int, float))
            or (isinstance(value, float) and not math.isfinite(value))
            or (isinstance(value, str) and re.search(r"(?<!\$)\{[A-Za-z_]\w*\}", value))):
        raise ValidationError("Expected a concrete measurement variable: " + key)
    return value


def concrete_plan(plan, variables, command, experiment="unknown", repeat="unknown",
                  *, resource_request=None):
    validate_plan_version(plan)
    # Values only; runtime helper never reopens System or experiment definitions.
    data = json.loads(json.dumps(plan))
    parameters = data["parameters"]
    if 'software_stack' in data:
        from .stack_contract import STACK_SELECTOR
        # Older frozen plans carried the build selector as a parameter. Never
        # allow it to select another recipe at run time; new plans omit it.
        if STACK_SELECTOR in parameters and STACK_SELECTOR in variables:
            if variables[STACK_SELECTOR] != parameters[STACK_SELECTOR]:
                raise ValidationError('Software Stack selection is fixed at Init')
        variables = {k: v for k, v in variables.items() if k != STACK_SELECTOR} | (
            {STACK_SELECTOR: parameters[STACK_SELECTOR]} if STACK_SELECTOR in parameters else {})
    for key, value in list(parameters.items()):
        if key in variables:
            parameters[key] = _measurement(key, variables[key])
        elif isinstance(value, list):
            raise ValidationError("Matrix value is not concrete: " + key)
    for key in plan.get("export_variables", []):
        if key not in variables:
            raise ValidationError("Missing exported measurement variable: " + key)
        parameters[key] = _measurement(key, variables[key])
    data["parameters"] = parameters
    if 'parallel' in data:
        from .parallel.contract import resolve
        data['parallel'] = resolve(data['parallel'], dict(parameters, **variables))
    validate_accelerator_contract(data)
    needs = validate_preparation(data)
    data["artifacts"] = expand(data["artifacts"], parameters)
    data["environment"] = expand(data["environment"], parameters)
    validate_environment(data["environment"], needs["python"])
    from .contracts import execution_tools
    validate_targets(data["artifacts"], execution_tools(data).values(), concrete=True, runtime=data["runtime"])
    models = validate_model_artifacts(data["artifacts"])
    data.setdefault("validation", {})["concrete_models"] = models
    validate_command(command)
    if resource_request is not None:
        data["resource_request"] = dict(resource_request)
    data["command"] = list(command)
    check_no_secrets(data["command"])
    data["plan_sha256"] = identity(plan)
    # Exclude record-only location/repeat values from condition identity.
    scientific = _condition_payload(data)
    data["condition_id"] = identity(scientific)
    data["ramble_experiment"] = experiment
    data["repeat_index"] = repeat
    return data
