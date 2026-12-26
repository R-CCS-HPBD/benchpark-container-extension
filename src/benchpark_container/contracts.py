# SPDX-License-Identifier: Apache-2.0
"""Execution contract, independent of Benchpark/Ramble and site defaults.

Paths below are versioned private container ABI, not host filesystem guesses.
Tool *values* come from System/Base declarations, never from fallback names.
"""
from pathlib import PurePosixPath
import math
import re
from .util import ValidationError, strict

CONTRACT_VERSION = 1
ROOT = '/bpce'
INPUTS = ROOT + '/inputs'
PYTHON_PREFIX = ROOT + '/python'
TOOLS_PREFIX = ROOT + '/tools'
WORK = ROOT + '/work'
BENCHMARK_SCRIPT = ROOT + '/benchmark.sh'
DEPENDENCY_POLICY = 'common-base-pip-requirements-v1'  # Frozen legacy plans only.
PREPARATION_POLICY = 'declared-preparation-v1'
BASE_PROTECTED_ROOTS = ('/usr', '/bin', '/sbin', '/lib', '/lib64', '/etc', '/proc', '/sys', '/dev')


def executable_value(value, label):
    if (not isinstance(value, str) or not value or value.startswith('-')
            or any(x in value for x in ('\n', '\r', '\x00', '{', '}', '$', '`'))):
        raise ValidationError(label + ' must be a declared executable name or absolute path (not shell code)')
    if '/' in value and not PurePosixPath(value).is_absolute():
        raise ValidationError(label + ' must not depend on the current directory')
    if '/' not in value and any(c.isspace() for c in value):
        raise ValidationError(label + ' is one executable, not command+arguments')
    if '..' in PurePosixPath(value).parts:
        raise ValidationError(label + ' must be normalized')
    return value


def container_tools(value):
    """Generic execution needs a declared Bash, not a Python environment."""
    strict(value, ('python', 'shell'), 'Container tools', ('shell',))
    return {key: executable_value(tool, 'Container tools.' + key)
            for key, tool in value.items()}


def base_tools(value):
    """Strict Python/Common Base contract; no implicit interpreter fallback."""
    strict(value, ('python', 'shell'), 'Common Base tools', ('python', 'shell'))
    return container_tools(value)


def preparation_needs(spec):
    """Derive prerequisites from declared work, never from a benchmark name.

    The old policy is recognized only for frozen pre-change plans. New plans
    use PREPARATION_POLICY and need pip only when requirements are declared.
    """
    for key in ('requirements', 'setup_scripts', 'smoke_imports'):
        values = spec.get(key, [])
        if not isinstance(values, list) or any(not isinstance(v, str) or not v for v in values):
            raise ValidationError(key + ' must be a list of nonempty strings')
    for key in ('protected_packages', 'requirement_pins'):
        if not isinstance(spec.get(key, {}), dict):
            raise ValidationError(key + ' must be a mapping')
    if spec.get('requirement_pins') and not spec.get('requirements'):
        raise ValidationError('Requirement pins without requirements')
    # Apply the same checks to the declaration and the frozen plan before
    # invoking the first preparation tool.
    from .reproducibility_rules import ReproducibilityError, pin_inventory, protected_names
    for key in ("requirements", "setup_scripts"):
        for path in spec.get(key, []):
            parts = PurePosixPath(path)
            if (not path.strip() or not parts.parts or parts.is_absolute() or ".." in parts.parts
                    or any(c in path for c in "\r\n\x00")):
                raise ValidationError(key + ": Unsafe relative artifact path: " + path)
    protected = spec.get("protected_packages", {})
    try:
        protected_names(protected)
        pin_inventory(spec.get("requirement_pins", {}))
    except ReproducibilityError as error:
        raise ValidationError(str(error)) from error
    for module in (*protected.values(), *spec.get("smoke_imports", [])):
        if not isinstance(module, str) or not re.fullmatch(r"[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*", module):
            raise ValidationError("Invalid import module")
    legacy = spec.get('dependency_policy') == DEPENDENCY_POLICY
    pip = legacy or bool(spec.get('requirements'))
    python = pip or bool(spec.get('protected_packages') or spec.get('smoke_imports'))
    # For the opt-in stack route collect the existing Python inventory/freeze
    # even when the Benchmark needs no additional Python packages.
    if 'software_stack' in spec:
        python = python or 'python' in (spec.get('benchmark_image_build') or spec.get('image_build', {})).get('tools', {})
    return {'python': python, 'pip': pip}


def execution_tools(spec):
    """Tools of the selected execution image, after an optional setup build."""
    build = spec.get("benchmark_image_build") or spec.get("image_build")
    return container_tools(build["tools"] if build is not None else spec["base"]["tools"])


def validate_preparation(spec):
    """Validate a frozen preparation contract at every execution boundary."""
    if spec.get('dependency_policy') not in (PREPARATION_POLICY, DEPENDENCY_POLICY):
        raise ValidationError('Unknown/missing dependency policy; generate a new experiment')
    needs = preparation_needs(spec)
    tools = execution_tools(spec)
    if needs['python']:
        base_tools(tools)
    return needs


def validate_environment(environment, python_required):
    if not isinstance(environment, dict):
        raise ValidationError('environment must be a mapping')
    for key, value in environment.items():
        if (not isinstance(key, str) or not re.fullmatch(r'[A-Za-z_][A-Za-z0-9_]*', key)
                or not isinstance(value, (str, int, float))
                or (isinstance(value, str) and any(c in value for c in "\n\r\x00"))
                or (isinstance(value, float) and not math.isfinite(value))):
            raise ValidationError('Invalid environment declaration')
        if key.startswith(('BPCE_', 'APPTAINER', 'SINGULARITY')):
            raise ValidationError('Container environment ownership conflict: ' + key)
        if python_required and (
            key.startswith('PIP_') or key in (
                'PATH', 'PYTHONPATH', 'PYTHONHOME', 'VIRTUAL_ENV',
                'PYTHONNOUSERSITE', 'PYTHONDONTWRITEBYTECODE')
        ):
            raise ValidationError('Python environment ownership conflict: ' + key)



def execution_timeout(value):
    """The launch limit applies to the coordinator and the underlying runtime."""
    if type(value) in (int, float, str):
        try:
            seconds = float(value)
        except (OverflowError, ValueError):
            pass
        else:
            if 0 < seconds <= 7 * 86400:
                return seconds
    raise ValidationError("Invalid timeout_seconds")


def validate_setup_timeout(timeout):
    if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or not 0 < timeout <= 7 * 86400:
        raise ValidationError("Invalid setup timeout_seconds")


def _runtime_settings(value, *, selected):
    """Validate declarations before activating external provider code."""
    from .backends.registry import backend_class, external_registration
    from .acquisition import validate_policy
    strict(value, ('runtime', 'executable', 'worker_python', 'image_cache', 'gpu', 'backend_options', 'providers', 'image_policy'),
           'System execution', ('runtime', 'executable', 'worker_python', 'image_cache'))
    external = external_registration(value['runtime'], value.get('providers', []))
    if not isinstance(value.get('backend_options', {}), dict):
        raise ValidationError('backend_options must be a System mapping')
    for key in ('executable', 'worker_python'):
        executable_value(value[key], 'System execution.' + key)
    if not isinstance(value['image_cache'], str) or not PurePosixPath(value['image_cache']).is_absolute():
        raise ValidationError('image_cache must be an absolute System path')
    if value.get('gpu', 'none') not in ('none', 'nvidia', 'amd'):
        raise ValidationError('Unknown GPU passthrough policy')
    if external is not None and not selected:
        # Its options and capabilities require loading trusted host code.
        return None
    result = dict(value, gpu=value.get('gpu', 'none'))
    backend = backend_class(result['runtime'], result.get('providers', []))
    validate_policy(result.get('image_policy', 'cache'), backend)
    backend.validate_config(result)
    if result['gpu'] not in backend.capabilities.accelerators:
        raise ValidationError('Selected runtime does not support the requested GPU policy')
    return result


def validate_runtime_registration(value):
    _runtime_settings(value, selected=False)


def runtime_settings(value):
    return _runtime_settings(value, selected=True)


def validate_targets(artifacts, tools=(), concrete=False, *, runtime=None):
    """Check the complete mount view, including selected System bindings."""
    targets = []
    site = runtime.get("backend_options", {}).get("site_mounts", []) if runtime else []
    absolute_tools = [str(PurePosixPath(tool)) for tool in tools if tool.startswith("/")]
    for artifact in (*artifacts, *site):
        target = artifact['target']
        if (not isinstance(target, str) or not target.startswith('/') or str(PurePosixPath(target)) == '/'
                or '..' in PurePosixPath(target).parts or '//' in target
                or any(c in target for c in ':,\n\r\x00')):
            raise ValidationError('Invalid mount target: ' + repr(target))
        if concrete and re.search(r'\{[A-Za-z_]\w*\}', target):
            raise ValidationError('Mount target is not concrete: ' + target)
        target = str(PurePosixPath(target))
        for protected in (ROOT,) + BASE_PROTECTED_ROOTS:
            if target == protected or target.startswith(protected + '/') or protected.startswith(target + '/'):
                raise ValidationError('Mount would replace a reserved/Base filesystem region: ' + target)
        for tool in absolute_tools:
            if tool == target or tool.startswith(target + '/'):
                raise ValidationError('Mount would hide a declared Base tool: ' + tool)
        if any(target == old or target.startswith(old + '/') or old.startswith(target + '/') for old in targets):
            raise ValidationError('Overlapping mount targets: ' + target)
        targets.append(target)


def validate_accelerator_contract(plan):
    """Recheck the v1.3 selection after expansion and before running a backend.

    Older saved plans without this field keep their original execution contract.
    A present field cannot silently contradict the concrete plan parameters.
    """
    runtime_selection = plan.get("runtime_selection", {})
    if isinstance(runtime_selection, dict) and "gpu_passthrough_policy" in runtime_selection:
        policy = runtime_selection["gpu_passthrough_policy"]
        if (not isinstance(policy, dict)
                or set(policy) != {"schema_version", "selection_origin", "system_gpu", "selected"}
                or type(policy["schema_version"]) is not int
                or policy["schema_version"] != 1
                or policy["selection_origin"] != "operator-explicit"
                or policy["system_gpu"] not in ("none", "amd", "nvidia")
                or policy["selected"] != "none"
                or "accelerator_selection" not in plan
                or plan["accelerator_selection"] is not None
                or plan["runtime"].get("gpu") != "none"
                or plan.get("parallel") is not None):
            raise ValidationError("Invalid explicit GPU passthrough policy")
    if 'accelerator_selection' not in plan:
        return  # Legacy plan; do not pretend it declared the v1.3 contract.
    selection = plan['accelerator_selection']
    parameters = plan.get('parameters', {})
    if not isinstance(parameters, dict):
        raise ValidationError('Accelerator parameters must be a mapping')

    def boolean(value):
        if type(value) is bool:
            return value
        # Ramble may expand booleans into their textual representation.
        if isinstance(value, str) and value.lower() in ('true', 'false'):
            return value.lower() == 'true'
        raise ValidationError('Accelerator flag must be boolean or an expanded true/false string')

    enabled = [name for name in ('cuda', 'rocm')
               if name in parameters and boolean(parameters[name])]
    if selection is None:
        if enabled or 'accelerator_backend' in parameters:
            raise ValidationError('Accelerator parameters have no recorded accelerator selection')
        return
    if not isinstance(selection, dict):
        raise ValidationError('Accelerator selection must be a mapping')
    backend = selection.get('backend')
    if not isinstance(backend, str):
        raise ValidationError('Accelerator backend must be a string')
    vendor = {'cuda': 'nvidia', 'rocm': 'amd'}.get(backend)
    if vendor is None or selection.get('accelerator') != vendor:
        raise ValidationError('Invalid accelerator selection/backend pair')
    if enabled != [backend]:
        raise ValidationError('Concrete accelerator flags differ from the resolved selection')
    if 'accelerator_backend' in parameters and parameters['accelerator_backend'] != backend:
        raise ValidationError('Exported accelerator_backend differs from the resolved selection')
    runtime, image = plan.get('runtime'), plan.get('image_selection')
    if not isinstance(runtime, dict) or not isinstance(image, dict):
        raise ValidationError('Accelerator runtime and image selections must be mappings')
    if (selection.get('system_gpu') != vendor or runtime.get('gpu') != vendor):
        raise ValidationError('System/runtime accelerator differs from the resolved selection')
    if image.get('accelerator') != vendor:
        raise ValidationError('Image accelerator differs from the resolved selection')


# Schema-3 lifecycle validation stays pure: no builder/backend initialization.
SETUP_LIFECYCLE = "ramble-setup-v1"
STACK_VALIDATION_A = "ramble-setup-stack-validation-a2"


BENCHMARK_GENERATION = "ramble-setup-stack-validation-a2-generation-b1"


def uses_stack_validation(spec):
    return spec.get("preparation_lifecycle") in (STACK_VALIDATION_A, BENCHMARK_GENERATION)


def validate_build_source(image, *, build, publish):
    """Setup supports building from a plain Base and publishing a single SIF."""
    if build and image.get("environment_snapshot") is not None:
        raise ValidationError("Image construction from composite Base+Overlay is not supported; select a plain Base")
    if publish and image.get("overlay") is not None:
        raise ValidationError("Setup publication currently requires a plain SIF result")


def validate_setup_contract(spec):
    validate_build_source(spec.get("base", {}), build="image_build" in spec or "benchmark_image_build" in spec,
                          publish="image_publish" in spec)
    if "software_stack" in spec:
        from .stack_contract import validate_frozen_stack
        validate_frozen_stack(spec)
    elif "benchmark_image_build" in spec:
        raise ValidationError("Benchmark image build requires a fixed Software Stack")
    if "image_publish" in spec:
        from .catalog_publication import validate_publication
        validate_publication(spec["image_publish"])
    if "image_build" in spec:
        from .image_build import validate_frozen_build
        validate_frozen_build(spec["image_build"], spec.get("resources", {}), spec["runtime"])
    if uses_stack_validation(spec):
        if "software_stack" not in spec or not spec["runtime"].get("backend_options", {}).get("rootfs"):
            raise ValidationError("Stack validation A requires a Software Stack and Disposable rootfs")
    elif spec.get("preparation_lifecycle") != SETUP_LIFECYCLE:
        raise ValidationError("Execution schema 3 requires ramble-setup-v1")
    options = spec.get("setup")
    strict(options, ("offline", "timeout_seconds"), "setup", ("offline", "timeout_seconds"))
    if type(options["offline"]) is not bool:
        raise ValidationError("setup.offline must be boolean")
    timeout = options["timeout_seconds"]
    validate_setup_timeout(timeout)
    if spec.get("runtime", {}).get("image_policy", "cache") != "cache":
        raise ValidationError("Setup lifecycle requires retained image_policy=cache; no run-time pull")
    if spec.get("base", {}).get("platform") not in ("linux/amd64", "linux/arm64"):
        raise ValidationError("Setup requires an explicit target platform")
