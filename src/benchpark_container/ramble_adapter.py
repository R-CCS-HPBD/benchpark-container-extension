# SPDX-License-Identifier: Apache-2.0
"""Ramble public executable-modifier adapter, also shipped in the runtime zip."""
import hashlib
import os
from pathlib import Path
import re
import shlex
from .planning import concrete_plan, validate_command, worker_argv

# BEGIN BPCE EXECUTION PROFILE P0 (opt-in host shim)
_bpce_unprofiled_concrete_plan = concrete_plan

def concrete_plan(*args, **kwargs):
    # Without opt-in, preserve the original function, including all v1/native behavior.
    if not (os.environ.get("BPCE_EXECUTION_BINDING") or os.environ.get("BPCE_MPI_QUALIFIED_ROUTE")):
        return _bpce_unprofiled_concrete_plan(*args, **kwargs)
    from .execution_profile.integration import wrap_concrete_plan
    return wrap_concrete_plan(_bpce_unprofiled_concrete_plan)(*args, **kwargs)
# END BPCE EXECUTION PROFILE P0
from .contracts import preparation_needs
from .util import ValidationError, atomic_json_verified, identity, sha256, strict_json, json_bytes


def status_preserving_template(argv, exit_log, executable_name):
    """Produce a POSIX-shell group so Ramble's output redirect still wraps all output.

    On success the native Ramble `Exit code for ...: $?` remains authoritative.
    On failure the shell would otherwise run the native logging echo last and
    exit 0. Append the same failure line explicitly, then terminate the script
    with the worker's code. Never touch a generated execute_experiment file.
    """
    if not argv or any(not isinstance(arg, str) or not arg or "\x00" in arg for arg in argv):
        raise ValidationError("Invalid worker command")
    log_path = Path(exit_log)
    if not log_path.is_absolute() or "\x00" in str(exit_log):
        raise ValidationError("Ramble exit-code log must be an absolute path")
    if not executable_name or any(c in executable_name for c in "\r\n\x00"):
        raise ValidationError("Invalid executable name for exit-code record")
    # shlex protects argv, log path and Ramble's executable name from shell input.
    fmt = shlex.quote("Exit code for %s: %s\\n") + " " + shlex.quote(executable_name)
    log = shlex.quote(str(log_path))
    # IMPORTANT: braces form one shell command; Ramble appends its own output
    # redirect to the *entire* group. A normal return leaves Ramble's native
    # success logger unchanged. The failure path logs and exits explicitly.
    failure_log = "printf " + fmt + ' "$bpce_runtime_rc" >> ' + log + ' 2>&1 || exit 125'
    # Capture failure as the right side of an OR-list. This also works in
    # generated scripts with errexit enabled and preserves the caller's flags.
    return ('{ ' + shlex.join(argv) + ' || { bpce_runtime_rc=$?; ' + failure_log
            + '; exit "$bpce_runtime_rc"; }; }')


def _resolve_exit_log(expander, run_dir):
    # Respect a non-default Ramble exit-code path when its variable is expanded.
    # Older unit-test expanders and some Ramble revisions leave it unspecified:
    # the known upstream default is <experiment_run_dir>/exit_codes.out.
    exit_log = expander.expand_var_name("exit_code_log")
    if exit_log in (None, "", "{exit_code_log}"):
        exit_log = str(run_dir / "exit_codes.out")
    if (not isinstance(exit_log, str) or re.search(r"\{[A-Za-z_]\w*\}", exit_log)):
        raise ValidationError("Unresolved Ramble exit_code_log")
    return exit_log


def _parent_plan(resources):
    path = resources.parent / "plans/container.json"
    if path.is_symlink() or path.parent.is_symlink() or not path.is_file():
        raise ValidationError("Missing or linked parent plan")
    plan = strict_json(path.read_bytes())
    if (not isinstance(plan, dict) or type(plan.get("schema_version")) is not int
            or plan["schema_version"] not in (1, 2, 3)):
        raise ValidationError("Invalid parent plan")
    return plan


def _check_worker(resources, plan):
    if not isinstance(plan.get("resources"), dict):
        raise ValidationError("Invalid parent plan resources")
    helper = resources / "runtime.pyz"
    if (helper.is_symlink() or not helper.is_file()
            or sha256(helper) != plan["resources"].get("runtime.pyz")):
        raise ValidationError("Staged runtime helper missing, changed or linked")


def _validate_parallel_executable(parallel, executable):
    """Check launcher ownership without assuming all workers are MPI ranks."""
    if executable.run_in_background:
        raise ValidationError('Parallel profile requires one foreground upstream MPI-enabled executable')
    if (parallel.get('provider') == 'container-local-v1'
            and parallel.get('spawn_owner') == 'application'):
        return  # Container command owns MPI or torchrun; no host launcher.
    if not executable.mpi:
        raise ValidationError('Parallel profile requires one foreground upstream MPI-enabled executable')


def wrap_executable(modifier, name, executable, app_inst=None):
    # _file_path is supplied by the pinned Ramble repository loader. Contain
    # this compatibility dependency in the adapter, not Core or experiments.
    resources = Path(modifier._file_path).resolve().parents[2]
    expander = app_inst.expander if app_inst is not None else modifier.expander
    plan = _parent_plan(resources)
    if name not in plan["executables"]:
        return [], []
    # Ramble renders a non-executed repeat-base experiment plus the concrete
    # repeat children. ExecutePipeline intentionally skips the repeat base.
    # Do not create a BPCE concrete execution plan for something that Ramble
    # will never execute.
    repeats = getattr(app_inst, "repeats", None) if app_inst is not None else None
    if repeats is not None and bool(getattr(repeats, "is_repeat_base", False)):
        return [], []
    if getattr(executable, "bpce_wrapped", False):
        return [], []
    _check_worker(resources, plan)
    allocation = None
    if "resource_limits" in plan:
        from .resource_limits import effective_request
        allocation = effective_request(plan["resource_limits"], expander)
    parallel = plan.get('parallel')
    if parallel is None:
        if executable.mpi or executable.run_in_background:
            raise ValidationError("Initial adapter requires a foreground, non-MPI benchmark executable; it does not erase the scheduler/launcher")
        for name_ in ("n_nodes", "n_ranks"):
            value = str(expander.expand_var_name(name_))
            if value not in ("1", "1.0", "{" + name_ + "}"):
                raise ValidationError("Initial adapter requires one node/process: " + name_)
    else:
        _validate_parallel_executable(parallel, executable)
    validate_command(executable.template)
    extra = dict(executable.variables)
    values = {}
    required = set(plan["export_variables"])
    if parallel is not None:
        from .parallel.contract import variables as parallel_variables
        required.update(parallel_variables(parallel))
    for key, value in plan["parameters"].items():
        if isinstance(value, list):
            required.add(key)
    for a in plan["artifacts"]:
        for field in ("path", "revision", "target"):
            required.update(re.findall(r"\{([A-Za-z_]\w*)\}", str(a.get(field, ""))))
    for value in plan["environment"].values():
        required.update(re.findall(r"\{([A-Za-z_]\w*)\}", str(value)))
    for key in sorted(required):
        # Use the same executable variable scope as Ramble's command expansion.
        values[key] = expander.expand_var('{' + key + '}', extra_vars=extra)
        if isinstance(values[key], str) and re.search(r"(?<!\$)\{[A-Za-z_]\w*\}", values[key]):
            raise ValidationError("Ramble did not expand " + key)
    reserved = {"bpce_python": '"$BPCE_BASE_PYTHON"'}
    if any(key in extra for key in reserved):
        raise ValidationError("Application executable overrides a reserved execution tool variable")
    if not preparation_needs(plan)["python"] and any(
            "{bpce_python}" in text for text in executable.template):
        raise ValidationError("bpce_python requires declared Python preparation/validation; "
                              "otherwise use an explicit benchmark command")
    extra.update(reserved)
    command = [expander.expand_var(x, extra_vars=extra) for x in executable.template]
    run_dir = Path(expander.expand_var_name("experiment_run_dir")).resolve()
    experiment = expander.expand_var_name("experiment_name")
    repeat = expander.expand_var_name("repeat_index")
    repeat_resolved = repeat != "{repeat_index}"
    if not repeat_resolved:
        repeat = "unknown"
    concrete = concrete_plan(plan, values, command, experiment, repeat, resource_request=allocation)
    if "selection_template" in concrete.get("profiler", {}):
        from .profiler_setup import bind_concrete_selection
        concrete = bind_concrete_selection(concrete, resources)
    # Ramble can invoke executable modifiers once while rendering setup with
    # repeat_index still unresolved, then again for the executable repeat.
    # Only repeat-resolved specs are execution-accountable concrete plans.
    # Keep the setup-time render artifact separate so accounting never expects
    # a CER for a command Ramble will not execute. Both remain immutable.
    spec_dir = resources.parent / ("concrete" if repeat_resolved else "provisional")
    if spec_dir.is_symlink():
        raise ValidationError("Linked plan directory")
    exit_log = _resolve_exit_log(expander, run_dir)
    if repeat_resolved and parallel is None and callable(getattr(app_inst, "bpce_measurements", None)):
        from .measurement import bind_experiment
        binding = bind_experiment(resources.parent.parent, run_dir, expander, name, exit_log)
        if binding is not None:
            context = getattr(app_inst, "bpce_measurement_context", None)
            if context is not None:
                binding["fom_context"] = context
            concrete["measurement"] = binding
    spec_path = spec_dir / (identity(concrete) + ".json")
    # Derive the execution pin from the approved data, never from a second
    # read of the destination which another writer may already have replaced.
    spec_digest = hashlib.sha256(json_bytes(concrete) + b"\n").hexdigest()
    worker_command = worker_argv(resources, concrete, spec_path, spec_digest)
    wrapped = status_preserving_template(worker_command, exit_log, name)
    # Invalid renderings must not create plans that accounting will expect to run.
    atomic_json_verified(spec_path, concrete)
    if repeat_resolved and os.environ.get("BPCE_EXECUTION_BINDING") and os.environ.get("BPCE_PROFILE_SETUP_REPORTS"):
        # Host CLI owns a new private directory for this call. Report immutable
        # re-renders too, without changing the plan or the experiment identity.
        reports = Path(os.environ["BPCE_PROFILE_SETUP_REPORTS"])
        binding = Path(os.environ["BPCE_EXECUTION_BINDING"])
        if (reports.parent != binding.parent or not reports.name.startswith(".profile-setup-")
                or reports.is_symlink() or not reports.is_dir() or reports.stat().st_mode & 0o077):
            raise ValidationError("Invalid execution profile setup report directory")
        atomic_json_verified(reports / spec_path.name, {"plan": str(spec_path), "sha256": spec_digest})
    if parallel is not None:
        # Only the coordinator may invoke the expanded MPI command.
        executable.mpi = False
    executable.template = [wrapped]
    executable.bpce_wrapped = True
    if app_inst is not None and repeat_resolved and plan.get("schema_version") == 3:
        # Only a command returned by this modifier may request setup. The
        # workspace directory also contains immutable plans from previous runs.
        if not hasattr(modifier, "_bpce_rendered"):
            modifier._bpce_rendered = {}
        key = (expander.expand_var_name("experiment_namespace"), experiment, str(repeat))
        modifier._bpce_rendered.setdefault(key, {})[spec_path] = spec_digest
    return [], []


def measure_experiment(modifier, app_inst):
    from .measurement import analyze
    analyze(Path(modifier._file_path).resolve().parents[3], app_inst)


def _valid_worker_output(modifier, app_inst, name, suffix):
    """Match one generated capture or none. Do not infer the intended destination."""
    def finished(rest):
        tail = rest.lstrip(" \t")
        return not tail or (tail != rest and tail.startswith("#"))

    if finished(suffix):
        return True
    # The mapper quotes a single path. Keep spaces, # and ; inside its quotes,
    # without treating expansion or escape syntax as a literal file name.
    _, opening, rest = suffix.partition('"')
    path, closing, _ = rest.partition('"')
    if (not opening or not closing or not path or path.splitlines() != [path]
            or any(c in path for c in ("$", "\\", "`", "\x00"))):
        return False
    return any(suffix.startswith(form) and finished(suffix[len(form):])
               for form in modifier._bpce_output_forms(app_inst, name, path))


def check_allocation(modifier, workspace, app_inst=None):
    resources = Path(modifier._file_path).resolve().parents[2]
    plan = _parent_plan(resources)
    if "resource_limits" in plan:
        from .resource_limits import check_script
        checked = check_script(plan, resources, app_inst)
        if checked is None:  # Ramble's non-executed repeat base.
            return
        worker, argv = checked
        expander = app_inst.expander
        run_dir = Path(expander.expand_var_name("experiment_run_dir")).resolve()
        exit_log = _resolve_exit_log(expander, run_dir)
        name, = plan["executables"]
        group = status_preserving_template(argv, exit_log, name)
        if not worker.startswith(group):
            raise ValidationError("Resource constraint: concrete worker failure handling differs from the expected group")
        if not _valid_worker_output(modifier, app_inst, name, worker[len(group):]):
            raise ValidationError("Resource constraint: concrete invalid worker output capture")


def prepare_experiment(modifier, workspace, app_inst=None):
    """After make_experiments: prepare only specs belonging to this experiment.

    The helper is a separate process to isolate signal handling and imports
    from Ramble. Never resolve a mutable installed Extension from the host.
    """
    if workspace.dry_run:
        return  # No image/resource lookups and no READY or build directory.
    if app_inst is None:
        raise ValidationError("Setup adapter requires the concrete Ramble application")
    repeats = getattr(app_inst, "repeats", None)
    if repeats is not None and bool(getattr(repeats, "is_repeat_base", False)):
        return
    resources = Path(modifier._file_path).resolve().parents[2]
    plan = _parent_plan(resources)
    rendered = getattr(modifier, "_bpce_rendered", {})
    if plan.get("schema_version") != 3:
        if rendered:
            raise ValidationError("Concrete setup parent plan changed")
        return  # Previously frozen plans keep their original semantics.
    _check_worker(resources, plan)
    experiment = app_inst.expander.expand_var_name("experiment_name")
    repeat = str(app_inst.expander.expand_var_name("repeat_index"))
    key = (app_inst.expander.expand_var_name("experiment_namespace"), experiment, repeat)
    targets = rendered.get(key)
    if not targets:
        raise ValidationError("Setup found no generated container plan for " + str(experiment))
    if repeat in ("None", "", "unknown", "{repeat_index}"):
        raise ValidationError("Concrete setup plan has unresolved repeat_index")

    # Check every target before launching the first worker. Bind setup to
    # the same bytes as the rendered command, even across a later replacement.
    commands = []
    parent_hash = identity(plan)
    for path, digest in targets.items():
        if path.parent.is_symlink() or path.is_symlink() or not path.is_file():
            raise ValidationError("Concrete setup plan missing or linked: " + str(path))
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != digest:
            raise ValidationError("Concrete setup plan changed: " + str(path))
        spec = strict_json(raw)
        if spec["plan_sha256"] != parent_hash:
            raise ValidationError("Concrete setup parent plan changed: " + str(path))
        if (spec["ramble_experiment"], str(spec["repeat_index"])) != (experiment, repeat):
            raise ValidationError("Wrong concrete setup experiment or repeat")
        commands.append([spec["runtime"]["worker_python"], str(resources / "runtime.pyz"),
                         "--spec", str(path), "--spec-sha256", digest, "--resources", str(resources),
                         "--run-root", str(resources.parent / "runs" / spec["condition_id"]),
                         "--setup-environment"])
    import subprocess
    for command in commands:
        subprocess.run(command, check=True)
