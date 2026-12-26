# SPDX-License-Identifier: Apache-2.0
"""Resource constraints exported by a System. The allocation modifier still owns rendering."""
import hashlib
import re
import shlex
from pathlib import Path

from .util import ValidationError, identity, strict, strict_json


def _reject(key, message):
    raise ValidationError(f"Resource constraint: {key} {message}")


def _number(key, value, maximum=None, minimum=1):
    if type(value) not in (str, int) or not re.fullmatch(r"[0-9]+", str(value)):
        _reject(key, "must be an integer")
    n = int(value)
    if n < minimum or (maximum is not None and n > maximum):
        _reject(key, f"outside the allowed range {minimum}..{maximum}")
    return n


# These switches compete with the allocation modifier. Other pass-through options,
# e.g. --constraint, --gpu-bind or accounting comments, remain available.
_OPTIONS = ("--nodes", "--ntasks", "--partition", "--account", "--time", "--gpus",
            "--gpus-per-node", "--gpus-per-task", "--gpus-per-socket", "--gres",
            "--exclusive", "--oversubscribe", "--share")


def _options(key, text, required=()):
    if not isinstance(text, str):
        _reject(key, "must be option text")
    lines = text.strip().splitlines()
    for item in required:
        if item not in lines:
            _reject(key, "missing a required System option")
        lines.remove(item)
    for line in lines:
        try:
            args = shlex.split(line)
        except ValueError:
            _reject(key, "invalid scheduler options")
        for arg in args:
            flag, _, value = arg.partition("=")
            if flag == "--gres" and value and not re.search(r"(^|,)gpu(:|,|$)", value):
                continue
            if (re.match(r"^-[NnpAtGs]", flag) or
                    (flag.startswith("--") and any(opt.startswith(flag) for opt in _OPTIONS))):
                _reject(key, "conflicts with a managed Slurm directive")


def _value(policy, key, value, *, nodes=None):
    locked = policy["fixed"]
    if key in locked:
        if type(value) not in (int, str) or str(value) != str(locked[key]):
            _reject(key, "is fixed by the System")
    elif key == "bank":
        if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", value):
            _reject(key, "must be a single account name")
    elif key == "timeout":
        _number(key, value, policy["max_minutes"])
    elif key == "slurm_shared_node":
        _number(key, value, int(policy["allow_shared"]), minimum=0)
    elif key in ("n_nodes", "num_nodes"):
        _number(key, value, locked["max_nodes"])
    elif key in ("n_gpus", "n_accelerators", "accelerators_per_node"):
        capacity = policy["max_gpus_per_node"]
        if key != "accelerators_per_node":
            capacity *= nodes or locked["max_nodes"]
        count = _number(key, value, capacity)
        if (policy.get("experiment_gpus") is not None and
                (key != "accelerators_per_node" or (nodes or locked["max_nodes"]) == 1)
                and count != policy["experiment_gpus"]):
            _reject(key, "differs from the Experiment GPU count")
    elif key == "extra_batch_opts":
        _options(key, value, policy["required_batch_options"])


def resource_policy(system, requirements, explicit):
    """At Init, enforce literal constraints on every supplied value before saving."""
    gpu_count = requirements.get("gpu_count")
    if "gpu_count" in requirements:
        _number("gpu_count", gpu_count)
    if "resource_limits" not in system:
        return None
    if not isinstance(system["resource_limits"], dict):
        _reject("resource_limits", "must be an object")
    policy = dict(system["resource_limits"])
    options = policy.pop("user_batch_options", "")
    _options("extra_batch_opts", options)
    fields = ("fixed", "max_minutes", "max_gpus_per_node", "default_gpus",
              "allow_shared", "required_batch_options")
    strict(policy, fields + ("required_step",), "resource_limits", fields)
    if "required_step" in policy:
        step = policy["required_step"]
        if (not isinstance(step, list) or len(step) != 2 or step[0] == step[1]
                or not all(isinstance(s, str) and s.strip() and len(s.splitlines()) == 1 for s in step)):
            _reject("step", "invalid System step boundaries")
    locked = policy["fixed"]
    fixed = ("scheduler", "queue", "sys_gpus_per_node", "max_nodes")
    strict(locked, fixed + ("bank", "sys_cores_per_node", "sys_mem_per_node_GB"), "fixed", fixed)
    if (locked["scheduler"] != "slurm" or type(policy["allow_shared"]) is not bool
            or not isinstance(policy["required_batch_options"], list)
            or not all(isinstance(opt, str) for opt in policy["required_batch_options"])):
        _reject("resource_limits", "invalid Slurm policy")
    for key in ("max_nodes", "sys_gpus_per_node"):
        if type(locked[key]) is not int or locked[key] < 1:
            _reject(key, "invalid capacity")
    for key in ("max_minutes", "max_gpus_per_node"):
        if type(policy[key]) is not int or policy[key] < 1:
            _reject(key, "invalid limit")
    _number("max_gpus_per_node", policy["max_gpus_per_node"], locked["sys_gpus_per_node"])
    if policy["default_gpus"] is not None:
        _value(policy, "n_gpus", policy["default_gpus"])
    if "gpu_count" in requirements:
        _value(policy, "n_accelerators", requirements["gpu_count"])
        policy["experiment_gpus"] = int(requirements["gpu_count"])
    for key, values in explicit.items():
        for value in values:
            if isinstance(value, str) and "{" in value:
                continue  # A Ramble expression must be checked after expansion.
            _value(policy, key, value)
    return policy


def effective_request(policy, expander):
    """Inspect the values used by allocation, after all Ramble variable scopes."""
    def read(key):
        value = expander.expand_var_name(key)
        return None if value in (None, "", "{" + key + "}") else value

    for key in policy["fixed"]:
        _value(policy, key, read(key))
    if read("bank") is not None:
        _value(policy, "bank", read("bank"))
    _value(policy, "timeout", read("timeout"))
    _value(policy, "slurm_shared_node", read("slurm_shared_node") or 0)
    _value(policy, "extra_batch_opts", read("extra_batch_opts") or "")
    nodes = _number("n_nodes", read("n_nodes"), policy["fixed"]["max_nodes"])
    gpus = read("n_gpus")
    if gpus is not None or policy["default_gpus"] is not None:
        _value(policy, "n_gpus", gpus, nodes=nodes)
    for option in policy["required_batch_options"]:
        gres = re.fullmatch(r"--gres[= ]gpu(?::[^: ]+)?:(\d+)", option)
        if gres and gpus is not None and int(gres[1]) * nodes != int(gpus):
            _reject("n_gpus", "does not match the System GPU GRES")
    # Ramble synthesizes 0 for unreported accelerator counts. Only require a
    # positive observation when the Experiment declares a workload count.
    reported = read("n_accelerators")
    if "experiment_gpus" in policy or reported not in (None, "0", 0):
        _value(policy, "n_accelerators", reported, nodes=nodes)
        if gpus is not None and int(gpus) != int(reported):
            _reject("n_accelerators", "does not match n_gpus")
    per_node = read("accelerators_per_node")
    if "experiment_gpus" in policy or per_node not in (None, "0", 0):
        _value(policy, "accelerators_per_node", per_node, nodes=nodes)
        total = int(gpus or reported or 0)
        if total and int(per_node) * nodes != total:
            _reject("accelerators_per_node", "does not match total GPU count")
    return {"n_nodes": nodes, "n_gpus": int(gpus) if gpus is not None else None,
            "n_accelerators": int(reported or 0), "accelerators_per_node": int(per_node or 0),
            "slurm_shared_node": int(read("slurm_shared_node") or 0),
            "queue": read("queue"), "timeout": int(read("timeout"))}


def _check_invocation(line, resources, plan, request, expander):
    """Match the literal BPCE command without interpreting arbitrary shell commands."""
    from .planning import worker_argv
    mismatch = "worker invocation differs from the concrete plan"
    # Check the literal opening before locating --spec by position. Non-shell
    # indentation followed by a tab would otherwise shift all parsed words.
    if not line.startswith("{ "):
        _reject("concrete", mismatch)
    try:
        args = shlex.split(line)
    except ValueError:
        _reject("concrete", "invalid worker invocation")
    if len(args) < 5 or args[3] != "--spec":
        _reject("concrete", "missing worker specification")
    path = Path(args[4])
    if (path.parent != resources.parent / "concrete" or not re.fullmatch("[a-f0-9]{64}[.]json", path.name)
            or path.parent.is_symlink() or path.is_symlink() or not path.is_file()):
        _reject("concrete", "missing or foreign worker specification")
    raw = path.read_bytes()
    spec = strict_json(raw)
    if (path.stem != identity(spec) or spec.get("plan_sha256") != identity(plan)
            or spec.get("resource_request") != request
            or spec.get("ramble_experiment") != expander.expand_var_name("experiment_name")
            or str(spec.get("repeat_index")) != str(expander.expand_var_name("repeat_index"))
            or spec.get("executables") != plan["executables"]
            or spec.get("runtime") != plan["runtime"]):
        _reject("concrete", "plan differs from the current experiment and allocation")
    expected = worker_argv(resources, spec, path, hashlib.sha256(raw).hexdigest())
    if line != "{ " + shlex.join(expected):
        _reject("concrete", mismatch)
    return expected


def _check_other_workers(lines, selected, argv):
    """Look for the same launcher and staged worker at the start of another line."""
    python, helper = (re.escape(shlex.quote(word)) for word in argv[:2])
    launch = re.compile(r"(?:\{[ \t]+)?" + python + r"[ \t]+" + helper + r"(?=[ \t;]|\Z)")
    if any(launch.match(line) for i, line in enumerate(lines) if i != selected):
        _reject("concrete", "additional worker invocation")


def check_script(plan, resources, app_inst):
    """Run in the setup and execute pipelines, including dry runs, before submission."""
    if getattr(getattr(app_inst, "repeats", None), "is_repeat_base", False):
        return
    expander = app_inst.expander
    request = effective_request(plan["resource_limits"], expander)
    path = Path(expander.expand_var_name("experiment_run_dir")) / "execute_experiment"
    if path.is_symlink() or not path.is_file():
        _reject("Slurm directives", "missing execution script")
    marker = " || { bpce_runtime_rc="
    header, workers = [], []
    in_header = True
    # Split only at LF so both step boundaries retain all other characters.
    raw_lines = path.read_bytes().decode("utf-8").split("\n")
    lines = [line.strip() for line in raw_lines]
    for index, line in enumerate(lines):
        if line and not line.startswith("#"):
            in_header = False
        if in_header and line.startswith("#SBATCH"):
            header.append(line)
        if not line.startswith("#") and marker in line:
            workers.append(index)
    expected = expander.expand_var_name("allocation_directives").splitlines()
    if not header or header != expected:
        _reject("Slurm directives", "generated script differs from the effective allocation")
    if len(workers) != 1:
        _reject("concrete", "missing or ambiguous worker invocation")
    step = plan["resource_limits"].get("required_step")
    if step:
        start, end = (expander.expand_var(s) for s in step)
        # Count even malformed lookalikes, then check the original lines at those positions.
        for boundary, label in ((start, "start"), (end, "terminator")):
            count = lines.count(boundary)
            if count == 0:
                _reject("step", f"missing {label} line")
            if count > 1:
                _reject("step", f"duplicate {label} lines")
        start_index, end_index = lines.index(start), lines.index(end)
        if raw_lines[start_index].strip(" \t") != start:
            _reject("step", "start line differs from the System declaration")
        if raw_lines[end_index] != end:
            _reject("step", "terminator line differs from the System declaration")
        if not start_index < workers[0] < end_index:
            _reject("step", "worker is outside its System allocation step")
    # Broad whitespace matching finds candidates. Only shell indentation may precede the group.
    worker = raw_lines[workers[0]].lstrip(" \t")
    invocation = worker.partition(marker)[0]
    argv = _check_invocation(invocation, resources, plan, request, expander)
    _check_other_workers(lines, workers[0], argv)
    return worker, argv
