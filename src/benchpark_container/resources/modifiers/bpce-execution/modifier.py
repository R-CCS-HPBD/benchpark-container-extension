# SPDX-License-Identifier: Apache-2.0
"""Load the workspace's staged helper; never depend on module __file__."""
import hashlib
import importlib
import json
from pathlib import Path
import sys
from ramble.modkit import *


def _unique_fields(items):
    fields = dict(items)
    if len(fields) != len(items):
        raise ValueError("ambiguous plan")
    return fields


def _checked_helper(resources):
    # No Extension is installed on the Ramble import path. Check the resource
    # pin using only the standard library, before executing any ZIP code.
    plan = resources.parent / "plans" / "container.json"
    bundle = resources / "runtime.pyz"
    try:
        for path in (plan, bundle):
            if path.is_symlink() or not path.is_file() or path.parent.is_symlink():
                raise ValueError("missing or linked file")
        parent = json.loads(plan.read_bytes(), object_pairs_hook=_unique_fields)
        if hashlib.sha256(bundle.read_bytes()).hexdigest() != parent["resources"]["runtime.pyz"]:
            raise ValueError("digest mismatch")
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise RuntimeError("Staged runtime helper cannot be verified: " + str(bundle)) from exc
    return str(bundle)


def _node_modules():
    return {k: m for k, m in sys.modules.copy().items()
            if k == "bpce_node" or k.startswith("bpce_node.")}


class BpceExecution(BasicModifier):
    name = "bpce-execution"
    mode("standard", description="External Common Base + additional requirements + CER")
    default_mode("standard")
    executable_modifier("wrap_benchmark")
    # The upstream modifier may synthesize a final zero from an empty
    # file and keep it across analyses. Require raw, successful commands
    # and reject conflicts even when that aggregate is already present.
    success_criteria("command returned", mode="string", file="{exit_code_log}",
                     match=r"^Exit code for [^:]+: 0$")
    success_criteria("clean exit records", mode="string", file="{exit_code_log}",
                     anti_match=r"^(?!Exit code for [^:]+: 0$|Final exit code: 0$).")

    register_phase("bpce_prepare", pipeline="setup", run_after=["make_experiments"])

    register_phase("bpce_check_allocation", pipeline="execute")
    register_phase("bpce_measurement", pipeline="analyze",
                   run_after=["analyze_experiments"], run_before=["append_results_to_workspace"])

    def _bpce_measurement(self, workspace, app_inst=None):
        if getattr(app_inst, "result", None) is not None and not app_inst.repeats.is_repeat_base:
            return self._staged_call("measure_experiment", app_inst)

    def _bpce_output_forms(self, app_inst, name, path):
        """Keep Ramble imports and executable selection outside the stdlib-only worker."""
        from ramble.util.output_capture import OUTPUT_CAPTURE, output_mapper

        mapper = output_mapper()
        for mode in OUTPUT_CAPTURE:
            yield mapper.generate_out_string(path, mode)

        # An external executable can declare a literal operator. Only its active
        # declaration can supply it, never the submitted line or an inactive variant.
        executable = app_inst.custom_executables.get(name)
        if executable is None:
            active, _ = app_inst._get_filtered_and_full_executables()
            executable = active.get(name)
        operator = getattr(executable, "output_capture", None)
        if isinstance(operator, str) and operator:
            yield mapper.generate_out_string(path, operator)

    def _bpce_check_allocation(self, workspace, app_inst=None):
        return self._staged_call("check_allocation", workspace, app_inst)

    def _bpce_prepare(self, workspace, app_inst=None):
        self._bpce_check_allocation(workspace, app_inst)
        if workspace.dry_run:
            return
        return self._staged_call("prepare_experiment", workspace, app_inst)

    def wrap_benchmark(self, executable_name, executable, app_inst=None):
        return self._staged_call("wrap_executable", executable_name, executable, app_inst)

    def _staged_call(self, method, *args):
        resources = Path(self._file_path).resolve().parents[2]
        bundle = _checked_helper(resources)
        # Ramble calls these hooks serially. A parent from this workspace
        # does not imply that every cached child came from the same ZIP.
        previous = _node_modules()
        search = sys.path[:]
        try:
            for name in previous:
                del sys.modules[name]
            sys.path.insert(0, bundle)
            module = importlib.import_module("bpce_node.ramble_adapter")
            for item in _node_modules().values():
                spec = getattr(item, "__spec__", None)
                if not str(getattr(spec, "origin", "")).startswith(bundle + "/"):
                    raise RuntimeError("Staged runtime module came from another workspace")
            return getattr(module, method)(self, *args)
        finally:
            sys.path[:] = search
            for name in _node_modules():
                del sys.modules[name]
            sys.modules.update(previous)
