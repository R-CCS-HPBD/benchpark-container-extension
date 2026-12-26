# SPDX-License-Identifier: Apache-2.0
"""Portable runtime-independent container job helper.

Design boundary:
- Benchpark/Extension provides declarations and immutable input artifacts.
- The Base Container supplies Bash and the tools needed by declared preparation.
  Python/pip are required only by the corresponding Python preparation work.
- The extension NEVER injects a Python interpreter, pip, package manager or
  installer binary into the container.
- Optional command/tool installation is expressed as source-controlled shell
  scripts from the experiment and executed inside the Common Base.
"""
import fcntl
import hashlib
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from urllib.parse import urlparse

from .util import (ValidationError, native_image_platform, atomic_json, check_no_secrets, identity,
                   inside, sha256, expand, strict_json, json_bytes)
from .artifacts import materialize
from .reproducibility_rules import validate_model_artifacts, canonical
from .cer.recording import start_run, finish_run
from .cer.outcome import runtime_cleanup_failed
from .cer.source_evidence import retain_source_evidence
from .contracts import (runtime_settings, execution_timeout, validate_targets, validate_accelerator_contract,
                        validate_preparation, validate_environment, ROOT, INPUTS, WORK, BENCHMARK_SCRIPT)
from .preparation import prepare_environment, EnvironmentBuildError, validate_layer_inventory, dependency_check_delta


# Compatibility import for callers of the earlier Apptainer helper.
from .backends.apptainer import ApptainerBackend as Apptainer
from .backends import create_backend
from .backends.base import command_scope, prepared_command


class _ExecutionSignal(KeyboardInterrupt):
    def __init__(self, signum):
        self.signum = signum
        super().__init__("Execution interrupted by signal " + str(signum))


# Compatibility re-export for saved callers.
from .planning import concrete_plan, validate_plan_version


def _disposable_failure(result, error, fallback=None):
    """Retain the lifecycle cause separately from a confirmed payload exit."""
    category = str(error).partition(":")[0]
    if category not in {"DISPOSABLE_UNSUPPORTED", "DISPOSABLE_MOUNT_REJECTED", "DISPOSABLE_CREATE_FAILED",
                        "DISPOSABLE_INTEGRITY_FAILED", "DISPOSABLE_CLEANUP_UNCONFIRMED"}:
        category = fallback
    if category is None:
        return
    result.setdefault("disposable_error_code", category)
    if "error_code" not in result or (
            category == "DISPOSABLE_MOUNT_REJECTED" and result.get("runtime_process_exit_code") == 125):
        result["error_code"] = category


def run_logged(command, log_path, timeout, env, *, owner_poll=None, cwd=None):
    """Tee benchmark stdout for Ramble FoM and also retain each attempt's log."""
    process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                               env=env, cwd=cwd, start_new_session=True)
    interrupted = []
    old_handlers = {}
    def handle(sig, frame):
        interrupted.append(sig)
        try:
            os.killpg(process.pid, sig)
        except ProcessLookupError:
            pass
    for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        old_handlers[sig] = signal.signal(sig, handle)
    def tee():
        with open(log_path, "wb") as log:
            while True:
                chunk = process.stdout.read(8192)
                if not chunk:
                    break
                log.write(chunk); log.flush()
                try:
                    sys.stdout.buffer.write(chunk); sys.stdout.buffer.flush()
                except (AttributeError, BrokenPipeError):
                    pass
    thread = threading.Thread(target=tee, daemon=True)
    thread.start()
    state = "FAILED"
    deadline = time.monotonic() + timeout

    def stop_owned_process():
        if process.poll() is None:
            try:
                os.killpg(process.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                process.wait()

    def cancelled():
        return bool(interrupted) or process.poll() is not None
    try:
        try:
            if owner_poll is None:
                code = process.wait(timeout=timeout)
            else:
                approval_finished = False
                while True:
                    code = process.poll()
                    if code is not None:
                        break
                    if interrupted or time.monotonic() >= deadline:
                        raise subprocess.TimeoutExpired(command, timeout)
                    if not approval_finished:
                        approval_finished = owner_poll(deadline, cancelled) is not None
                    try:
                        code = process.wait(timeout=min(
                            .05,max(0,deadline-time.monotonic())))
                        break
                    except subprocess.TimeoutExpired:
                        pass
        except subprocess.TimeoutExpired:
            stop_owned_process()
            code, state = 124, "TIMEOUT"
        if interrupted:
            code, state = 128 + interrupted[-1], "INTERRUPTED"
        elif state != "TIMEOUT":
            state = "COMPLETED" if code == 0 else "FAILED"
        return code, state
    except BaseException:
        stop_owned_process()
        if interrupted:
            return 128 + interrupted[-1], "INTERRUPTED"
        if owner_poll is not None and time.monotonic() >= deadline:
            return 124, "TIMEOUT"
        raise
    finally:
        thread.join(timeout=10)
        process.stdout.close()
        for sig, old in old_handlers.items():
            signal.signal(sig, old)



def execute(spec, resources, run_root, execution_context=None, *,
            profiler_gpu_context=None):
    # GPU allocation metadata is supplied by the execution owner.
    # Never infer allocation or exclusivity from application parameters.
    resources = Path(resources).resolve()
    inputs = resources / "inputs"
    disposable = "rootfs" in spec.get("runtime", {}).get("backend_options", {})
    if disposable:
        run_root = Path(run_root).resolve()
    attempt, record = start_run(run_root, spec)
    scratch = attempt / "scratch"
    scratch.mkdir(); (scratch / "work").mkdir()
    code = 1
    preparation_start = time.monotonic()
    phase = "preparation"
    rt = None
    image_lease = None
    generation_owner = None
    setup_record = None
    setup_root = None
    profiler_decoration = None
    profiler_reference = None
    composed = "co_capture" in spec.get("profiler", {})
    composed_launch = None
    composed_registration = None
    composed_approval = None
    expected_invocations = 1
    old_handlers = {}
    if threading.current_thread() is threading.main_thread():
        def interrupted(signum, frame):
            raise _ExecutionSignal(signum)
        for signum in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
            old_handlers[signum] = signal.signal(signum, interrupted)
    try:
        # In-process legacy callers may omit the version. File entrypoints may not.
        if "schema_version" in spec or disposable:
            validate_plan_version(spec)
        if composed:
            if spec["profiler"].get("enabled") is not True:
                raise ValidationError("Invalid composed profiler state")
            if (spec.get("parallel") is not None
                    or execution_context is not None):
                raise ValidationError("MEASUREMENT_PLAN_REQUIRED: parallel composition pending")
            vendor = spec["runtime"]["gpu"]
            if (vendor=="none") != (profiler_gpu_context is None):
                raise ValidationError("Composed Owner allocation required or unexpected")
        from .generation import Ownership, managed
        if managed(spec):
            owner = Ownership(spec, resources)
            if execution_context is None:
                if "parallel" in spec:
                    raise ValidationError("Parallel generation requires coordinator")
                binding = owner.claim(attempt)
            else:
                binding = owner.join(execution_context.group, attempt)
            generation_owner = owner
            record["observed"]["benchmark_generation"] = binding
        if execution_context is not None:
            execution_context.started(attempt, record)
        from .environment_snapshot import validate_environment_binding, verify_environment_files
        environment_snapshot = validate_environment_binding(spec["base"])
        if environment_snapshot is not None and spec.get("schema_version") not in (2, 3):
            raise ValidationError("Composite environment requires execution plan schema=2")
        validate_accelerator_contract(spec)
        needs = validate_preparation(spec)
        validate_environment(spec["environment"], needs["python"])
        timeout = execution_timeout(spec.get("timeout_seconds"))
        for relative, expected in spec["resources"].items():
            p = inside(resources, relative, must_exist=True)
            if sha256(p) != expected:
                raise ValidationError("Fixed resource has changed: " + relative)
        source = retain_source_evidence(resources, attempt, spec)
        if source is not None:
            record["observed"]["benchmark_source"] = source
        expected = spec["base"].get("platform", "unverified")
        architecture = record["observed"]["host"]["machine"]
        native = native_image_platform(architecture)
        if expected != "unverified" and expected != native:
            raise ValidationError("Declared image platform does not match execution host")
        if environment_snapshot is not None:
            record["observed"]["environment_integrity_before"] = verify_environment_files(spec["base"])
        rt = create_backend(spec["runtime"])
        rt.attach_attempt(attempt)
        from .acquisition import ImageLease
        if spec.get("schema_version") != 3 and hasattr(rt, "cache"):
            image_lease = ImageLease(rt, spec["runtime"].get("image_policy", "cache"), attempt)
            record["observed"]["image_acquisition"] = image_lease.record()
        runtime_observation = rt.observe_runtime()
        record["observed"]["runtime"] = runtime_observation
        record["observed"]["runtime_version"] = runtime_observation["version"]
        if spec.get("schema_version") == 3:
            from .setup_environment import load_prepared, bind_prepared, retain_prepared, execution_base
            setup_root, setup_record = load_prepared(spec, resources)
            image = rt.load_prepared_image(execution_base(spec, setup_record), setup_record["image"], timeout)
            bind_prepared(rt, scratch, setup_root, setup_record)
            record["observed"]["prepared_environment"] = retain_prepared(attempt, setup_root, setup_record)
            execution_artifacts = setup_record["artifacts"]
        else:
            image = rt.resolve_image(spec["base"], timeout)
            execution_artifacts = spec["artifacts"]
        record["observed"]["image"] = rt.observe_image(image)
        verified_inputs = {}
        verification_options = ({"verified_inputs": verified_inputs}
                                if setup_record is not None else {})
        if execution_context is None:
            mounts = materialize(execution_artifacts, resources, attempt, **verification_options)
        else:
            mounts = materialize(execution_artifacts, resources, attempt,
                                 shared_root=execution_context.group / 'shared-outputs',
                                 shared_names=execution_context.plan['shared_outputs'],
                                 **verification_options)
        verification_env = {}
        if verified_inputs:
            from .setup_environment import publish_verified_inputs
            verification_env = publish_verified_inputs(rt, scratch, attempt, verified_inputs)
        record["observed"]["mounts"] = mounts

        if setup_record is not None:
            env_record = setup_record["software_environment"]
        else:
            env_record = prepare_environment(rt, image, scratch, inputs, mounts, spec, attempt, timeout)
        record["observed"]["software_environment"] = env_record
        record["result"]["preparation_seconds"] = time.monotonic() - preparation_start

        script = "set -euo pipefail\n" + "\n".join(spec["command"]) + "\n"
        (scratch / "benchmark.sh").write_text(script, encoding="utf-8")
        if "measurement" in spec:
            record["observed"]["benchmark_script_sha256"] = sha256(scratch / "benchmark.sh")
            submission = Path.cwd() / "execute_experiment"
            if submission.is_file() and not submission.is_symlink():
                record["observed"]["submission_sha256"] = sha256(submission)
        environment = dict(spec["environment"])
        if execution_context is not None:
            passed = execution_context.environment()
            if set(environment) & set(passed):
                raise ValidationError('Application environment overrides parallel/site-owned bindings')
            environment.update(passed)
        activation = env_record.get("runtime_environment")
        if env_record.get("state") != "ready" or not isinstance(activation, dict):
            raise ValidationError("Dependency construction did not produce a ready activation contract")
        environment.update(activation)
        if set(environment) & set(verification_env):
            raise ValidationError("Override of internal verification environment")
        environment.update(verification_env)
        if disposable:
            from .disposable_inputs import effective_environment, frozen_mount_receipt, frozen_apptainer_config
            script_path = scratch / "benchmark.sh"
            rt.disposable_script_sha256 = sha256(script_path)
            rt.disposable_mount_receipt_path = frozen_mount_receipt(spec, resources)
            rt.disposable_apptainer_config_path = frozen_apptainer_config(spec, resources)
            record["observed"]["effective_environment"] = effective_environment(
                spec, setup_record, image, mounts, environment, script_path, resources,
                runtime_observation=runtime_observation)
            rt.disposable_fixed_mounts = {
                m["target"]: m["resolved_source"] for m in mounts if m["readonly"]
            }
            if inputs.is_dir():
                rt.disposable_fixed_mounts["/bpce/inputs"] = str(inputs)
            rt.disposable_group_outputs = set()
            rt.disposable_runs_root = Path(run_root).resolve()
            if execution_context is not None:
                rt.disposable_runs_root = execution_context.group.parent.resolve()
                rt.disposable_group_outputs = {
                    (execution_context.group / "shared-outputs" / name).resolve()
                    for name in execution_context.plan["shared_outputs"]
                }
        benchmark_argv = [env_record["tools"]["shell"], BENCHMARK_SCRIPT]
        selected_capture = False
        if composed:
            selected_capture = True
        elif spec.get("profiler", {}).get("enabled"):
            from .profiler_interop import (
                capture_rank_selected, capture_selection_record,
                _verify_frozen_bundle,
            )
            rank = 0
            if spec.get("parallel") is not None:
                if execution_context is None:
                    raise ValidationError("Parallel capture requires owner rank context")
                if profiler_gpu_context is not None:
                    raise ValidationError("Parallel allocation cannot be overridden")
                rank = execution_context.binding["rank"]
            selected_capture = capture_rank_selected(spec, rank)
            selection_record = capture_selection_record(spec, rank)
            if selection_record is not None:
                record["observed"]["profiler_rank_selection"] = selection_record
            if not selected_capture:
                _verify_frozen_bundle(spec, resources)

        if selected_capture:
            from .profiler_interop import prepare_capture, parallel_gpu_context
            capture_options = {}
            if execution_context is not None:
                if profiler_gpu_context is not None:
                    raise ValidationError("Parallel allocation cannot be overridden")
                rank = execution_context.binding["rank"]
                capture_options["rank_context"] = {
                    "rank_id": rank, "node_id": execution_context.node_id}
                capture_options["gpu_context"] = parallel_gpu_context(
                    spec, execution_context.shared_environment, rank)
            elif profiler_gpu_context is not None:
                capture_options["gpu_context"] = profiler_gpu_context
            owner_options = {}
            if spec["profiler"].get("job_api_version", 1) == 2:
                from .profiler_interop import probe_owner_binding
                expected_invocations += 1
                binding = probe_owner_binding(rt, spec, resources, attempt,
                    image, scratch, inputs, mounts, environment, timeout)
                capture_options["owner_binding"] = binding
                owner_options["owner_script_sha256"] = binding["script_sha256"]
            if composed:
                from .profiler_co_capture import prepare_co_capture
                composed_launch, profiler_mounts = prepare_co_capture(
                    spec,resources,attempt,image,benchmark_argv,mounts,
                    owner_binding=capture_options["owner_binding"],
                    gpu_context=capture_options.get("gpu_context"))
                inner_argv = composed_launch["inner_argv"]
                launch = composed_launch["launch"]
                record["observed"]["profiler_launch"] = {
                    "api_version":2,"composition":"co-capture",
                    "primary_capture_id":launch["primary_capture_id"],
                    "capture_ids":sorted(launch["jobs"]),
                    "launch_sha256":composed_launch["launch_sha256"],
                    "jobs_sha256":launch["jobs_sha256"]}
            else:
                profiler_decoration, profiler_mounts = prepare_capture(
                    spec, resources, attempt, image, benchmark_argv, mounts,
                    **capture_options)
                # The existing backend handles both runtime families; mounts remain
                # source/target/read-only data, not guessed docker/apptainer flags.
                inner_argv = profiler_decoration.inner_argv
                record["observed"]["profiler_launch"] = {
                    "api_version": 2, "capture_id": spec["profiler"]["capture_id"],
                    "job_sha256": profiler_decoration.job_sha256,
                    "bundle_manifest_sha256": spec["profiler"]["manifest_sha256"]}
            if disposable:
                rt.disposable_fixed_mounts.update({
                    m["target"]: m["resolved_source"] for m in profiler_mounts if m["readonly"]
                })
            command = rt.argv(image, scratch, inputs, mounts + profiler_mounts,
                              inner_argv, environment, **owner_options)
            if spec["runtime"].get("gpu", "none") != "none":
                record["observed"]["profiler_launch"]["allocation_context_source"] = (
                    "owner-supplied" if profiler_gpu_context is not None
                    else "not-observed")
        else:
            command = rt.argv(image, scratch, inputs, mounts,
                              benchmark_argv, environment)
        record["observed"]["command"] = command
        if hasattr(rt, "applied_binding"):
            record["observed"]["container_binding"] = dict(rt.applied_binding)
        record["observed"]["execution_environment"] = environment
        profiling = profiler_decoration is not None or composed_launch is not None
        phase = "profiler-worker" if profiling else "benchmark"
        with prepared_command(rt, command) as prepared:
            record["observed"]["command"] = list(prepared.argv)
            launch_options = {"cwd": prepared.host_cwd} if disposable and prepared.host_cwd else {}
            measurement_start = time.monotonic()
            if composed_launch is not None:
                from .profiler_co_capture_approval import poll_co_capture_approval
                def owner_poll(deadline,cancelled):
                    nonlocal composed_approval
                    composed_approval = poll_co_capture_approval(
                        composed_launch,spec,resources,
                        deadline=deadline,cancelled=cancelled)
                    return composed_approval
                code,state = run_logged(
                    prepared.argv,attempt/"benchmark.log",timeout,
                    prepared.host_environment,owner_poll=owner_poll,**launch_options)
            else:
                code,state = run_logged(
                    prepared.argv,attempt/"benchmark.log",timeout,
                    prepared.host_environment, **launch_options)
            prepared.report_outcome(code, state)
            if disposable or "measurement" in spec:
                record["result"]["runtime_process_exit_code"] = code
            record["result"].update(exit_code=code,
                benchmark_process_seconds=time.monotonic() - measurement_start,
                measurement_note="Process time is not a replacement for application FoM; application controls warmup/measurement.")
            if profiling:
                record["result"]["profiler_worker_exit_code"] = code
            if code != 0:
                record["result"]["failure_phase"] = phase
                record["result"]["error_code"] = (
                    "PROFILER_WORKER_NONZERO_EXIT" if profiling
                    else "BENCHMARK_NONZERO_EXIT")
            record["status"] = state
    except _ExecutionSignal as error:
        code, record["status"] = 128 + error.signum, "INTERRUPTED"
        record["result"].update(exit_code=code, failure_phase=phase, signal=error.signum)
    except KeyboardInterrupt:
        code, record["status"] = 130, "INTERRUPTED"
        record["result"].update(exit_code=130, failure_phase=phase)
    except Exception as e:
        previous_code = record["result"].get("exit_code", 1)
        code = previous_code if previous_code else 1
        if record["status"] not in ("FAILED", "TIMEOUT", "INTERRUPTED"):
            record["status"] = "PREPARATION_FAILED" if phase == "preparation" else "EXECUTION_ERROR"
        record["result"].update(exit_code=code, failure_phase=phase, error_type=type(e).__name__, error=str(e),
            preparation_seconds=time.monotonic() - preparation_start)
        if disposable:
            _disposable_failure(record["result"], e)
        print("BPCE " + phase + " failed: " + str(e), file=sys.stderr)
    finally:
        # A second termination request must not interrupt owned-resource cleanup
        # or prevent the final failure CER from being written.
        for signum in old_handlers:
            signal.signal(signum, signal.SIG_IGN)
        if rt is not None:
            try:
                rt.close()
            except Exception as error:
                record["result"]["runtime_close_error"] = str(error)
                if code == 0:
                    code, record["status"] = 1, "EXECUTION_ERROR"
                    record["result"].update(exit_code=1, failure_phase="cleanup")
            record["observed"]["runtime_invocations"] = rt.events
            if runtime_cleanup_failed(rt.events):
                record["result"]["runtime_cleanup_failed"] = True
                if disposable:
                    _disposable_failure(record["result"], "", "DISPOSABLE_CLEANUP_UNCONFIRMED")
                if code == 0:
                    code, record["status"] = 1, "EXECUTION_ERROR"
                    record["result"].update(exit_code=1, failure_phase="cleanup")
            if disposable:
                try:
                    from .disposable_inputs import verify_disposable_invocations
                    if "runtime_process_exit_code" not in record["result"]:
                        raise ValidationError("No recorded outcome for the disposable payload")
                    verify_disposable_invocations(attempt, rt.events, expected_invocations,
                        payload_outcome=(record["result"]["runtime_process_exit_code"], state),
                        policy=spec["runtime"]["backend_options"]["rootfs"],
                        runtime_version=record["observed"]["runtime"]["version"])
                    record["observed"]["disposable_integrity"] = "verified"
                except (OSError, ValueError) as error:
                    record["observed"]["disposable_integrity"] = "failed"
                    record["result"]["disposable_error"] = str(error)
                    if "runtime_process_exit_code" in record["result"]:
                        _disposable_failure(record["result"], error, "DISPOSABLE_INTEGRITY_FAILED")
                    if code == 0:
                        code, record["status"] = 1, "EXECUTION_ERROR"
                        record["result"].update(exit_code=1, failure_phase="disposable-verification")
        if image_lease is not None:
            try:
                image_lease.close()
                record["observed"]["image_acquisition"]["lease_cleanup"] = "complete"
            except Exception as error:
                record["result"]["image_cleanup_error"] = str(error)
                if code == 0:
                    code, record["status"] = 1, "EXECUTION_ERROR"
                    record["result"].update(exit_code=1, failure_phase="cleanup")
        if spec.get("base", {}).get("environment_snapshot") is not None:
            try:
                from .environment_snapshot import verify_environment_files
                record["observed"]["environment_integrity_after"] = verify_environment_files(spec["base"])
            except Exception as error:
                record["observed"]["environment_integrity_after"] = {"status": "failed", "error": str(error)}
                record["result"]["application_exit_code"] = record["result"].get("exit_code", code)
                if code == 0:
                    code, record["status"] = 1, "EXECUTION_ERROR"
                    record["result"].update(exit_code=1, failure_phase="environment-integrity")
        if setup_record is not None:
            try:
                from .setup_environment import load_prepared
                _, after_record = load_prepared(spec, resources)
                rt.load_prepared_image(execution_base(spec, setup_record), setup_record["image"], timeout)
                if after_record != setup_record:
                    raise ValidationError("Prepared record changed during execution")
                if disposable and "effective_environment" in record["observed"]:
                    from .disposable_inputs import verify_after
                    verify_after(spec, resources, setup_record, mounts)
                record["observed"]["prepared_environment_integrity_after"] = "verified"
            except Exception as error:
                record["observed"]["prepared_environment_integrity_after"] = "failed"
                if disposable:
                    _disposable_failure(record["result"], error, "DISPOSABLE_INTEGRITY_FAILED")
                record["result"]["application_exit_code"] = record["result"].get("exit_code", code)
                record["result"]["prepared_environment_error"] = str(error)
                if code == 0:
                    code, record["status"] = 1, "EXECUTION_ERROR"
                    record["result"].update(exit_code=1, failure_phase="environment-integrity")
        partial = attempt / "environment.json"
        if partial.is_file() and "software_environment" not in record["observed"]:
            try:
                if partial.is_symlink():
                    raise ValidationError("Linked partial environment")
                recovered = strict_json(partial.read_bytes())
                if (not isinstance(recovered, dict)
                        or recovered.get("state") not in ("preparing", "failed", "ready")):
                    raise ValidationError("Invalid partial environment")
                # A bad diagnostic (including a lone UTF-16 surrogate) must
                # not prevent the original failure from being sealed.
                json_bytes(recovered)
                record["observed"]["software_environment"] = recovered
            except (OSError, ValueError, RecursionError):
                record["result"]["environment_record_error"] = "Invalid partial environment"
        if execution_context is not None:
            try:
                probe_ok = execution_context.capture_probe(attempt, record)
            except Exception as error:
                probe_ok = False
                record['result']['parallel_probe'] = 'failed'
                record['result']['parallel_probe_error'] = str(error)
            if not probe_ok and code == 0:
                code, record['status'] = 1, 'FAILED'
                record['result'].update(exit_code=1, failure_phase='parallel-validation')
        if composed_launch is not None:
            from .profiler_co_capture_evidence import (
                collect_co_capture, retain_failed_co_capture)
            try:
                if (composed_approval is None
                        or composed_approval["decision"] != "APPROVED"):
                    raise ValidationError("Missing successful Owner approval")
                composed_registration = collect_co_capture(
                    spec,resources,attempt,record,composed_launch,
                    expected_approval=composed_approval)
                workload = composed_registration["workload"]
                record["result"].update(
                    profiler_status="COLLECTED",
                    profiler_accepted=True,
                    profiler_workload_status=workload["status"],
                    application_exit_codes=workload["exit_codes"])
            except Exception as error:
                record["result"].update(
                    profiler_status="CO_CAPTURE_INCOMPLETE",
                    profiler_accepted=False,
                    profiler_registration={
                        "status":"FAILED","error_type":type(error).__name__,
                        "error":str(error)})
                try:
                    diagnostic = retain_failed_co_capture(
                        attempt,record,composed_launch)
                    workload = diagnostic.get("workload",{})
                    record["result"]["profiler_workload_status"] = (
                        workload.get("status","UNKNOWN"))
                    record["result"]["application_exit_codes"] = (
                        workload.get("exit_codes",[]))
                except Exception as diagnostic_error:
                    record["result"]["profiler_diagnostic_error"] = str(diagnostic_error)
                if code == 0:
                    code,record["status"] = 1,"FAILED"
                    record["result"].update(
                        exit_code=1,failure_phase="profiler-evidence")
        elif profiler_decoration is not None:
            # Never let an unverified or changed capture look like a successful
            # benchmark/CER simply because the workload happened to exit 0.
            try:
                from .profiler_interop import collect_capture
                profiler_reference = collect_capture(attempt, record, profiler_decoration)
                record["result"]["profiler_status"] = profiler_reference["profiling_status"]
                record["result"]["profiler_accepted"] = profiler_reference["accepted"]
                # A Profiler Worker is not the benchmark itself. Preserve the
                # benchmark's observed exit codes separately where available.
                from .profiler_interop import inspect_capture as read_profiler_observation
                details = read_profiler_observation(profiler_decoration)
                workload = details.get("workload", {})
                record["result"]["profiler_workload_status"] = workload.get("status")
                record["result"]["application_exit_codes"] = workload.get("exit_codes", [])
                # `failure_phase` remains the outer lifecycle stage (profiler-worker).
                # Set a separate cause only after verifying a genuine nonzero
                # application exit in the Profiler's finalized observation.
                from .profiler_interop import verified_benchmark_nonzero
                if code != 0 and verified_benchmark_nonzero(profiler_reference, details):
                    record["result"]["failure_origin"] = "benchmark"
                if not profiler_reference["accepted"] and code == 0:
                    code, record["status"] = 1, "FAILED"
                    record["result"].update(exit_code=1, failure_phase="profiler-validation")
            except Exception as error:
                record["result"]["profiler_registration"] = {
                    "status": "FAILED", "error_type": type(error).__name__, "error": str(error)}
                if code == 0:
                    code, record["status"] = 1, "FAILED"
                    record["result"].update(exit_code=1, failure_phase="profiler-evidence")
        try:
            def release_generation():
                nonlocal code
                try:
                    record["observed"]["generation_release"] = generation_owner.finish(
                        attempt, [(attempt, record)], code)
                except Exception as exc:
                    generation_owner.interrupt(attempt, exc)
                    code, record["status"] = 1, "EXECUTION_ERROR"
                    record["result"].update(exit_code=1, generation_release_error=str(exc))
            if generation_owner is not None and execution_context is None:
                finish_run(attempt, record, before_seal=release_generation)
            else:
                finish_run(attempt, record)
            print("BPCE_CER=" + str(attempt / "cer.json"), file=sys.stderr)
            if "measurement" in spec:
                from .measurement import record_attempt
                try:
                    record_attempt(resources, record)
                except (ValueError, OSError, KeyError, TypeError, RuntimeError) as error:
                    print("BPCE_ATTEMPT_UNAVAILABLE=" + type(error).__name__, file=sys.stderr)
            if composed_registration is not None:
                from .profiler_co_capture_evidence import link_co_capture
                receipt_directory = attempt.parent/"profiler-links"/attempt.name
                try:
                    result = link_co_capture(
                        attempt,composed_launch,composed_registration,
                        receipt_directory=receipt_directory)
                    for link in result["links"].values():
                        print("BPCE_PROFILER_LINK="+link["receipt"],file=sys.stderr)
                except Exception as error:
                    print("BPCE_PROFILER_LINK_PENDING="+type(error).__name__
                          +": "+str(error),file=sys.stderr)
            elif profiler_reference is not None:
                # No mutations are permitted after seal; an external receipt is
                # supplemental and can be retried with the same final CER hash.
                from .profiler_interop import link_capture
                receipt_directory = attempt.parent / "profiler-links" / attempt.name
                try:
                    link = link_capture(attempt, profiler_decoration, profiler_reference,
                                        receipt_directory=receipt_directory)
                    print("BPCE_PROFILER_LINK=" + link["receipt"], file=sys.stderr)
                except Exception as error:
                    print("BPCE_PROFILER_LINK_PENDING=" + type(error).__name__ + ": " + str(error),
                          file=sys.stderr)
            if execution_context is not None:
                execution_context.completed(attempt, record, code)
                if generation_owner is not None:
                    generation_owner.leave(execution_context.group, attempt)
        finally:
            for signum, handler in old_handlers.items():
                signal.signal(signum, handler)
    return code


def _serial_profiler_context(spec, environment):
    from .parallel.allocation import ALLOCATION_ENV, serial_gpu_uuids

    if not spec.get("profiler", {}).get("enabled"):
        return None
    if ALLOCATION_ENV not in environment:
        return None
    vendor = spec["runtime"]["gpu"]
    uuids = serial_gpu_uuids(environment, vendor)
    result = {
        "allocated_hip_uuids": uuids if vendor == "amd" else [],
        "allocated_cuda_uuids": uuids if vendor == "nvidia" else [],
        "node_exclusive": False,
        "gpu_exclusive": False,
    }
    from .profiler_interop import _gpu_capture_context
    return _gpu_capture_context(vendor, result)


def main():
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--spec", required=True, type=Path)
    p.add_argument("--spec-sha256", required=True)
    p.add_argument("--resources", required=True, type=Path)
    p.add_argument("--run-root", required=True, type=Path)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument('--setup-environment', action='store_true')
    mode.add_argument('--parallel-launch', action='store_true')
    mode.add_argument('--parallel-task', type=Path)
    args = p.parse_args()
    if args.spec.is_symlink() or not args.spec.is_file():
        p.error("Concrete spec missing or linked")
    try:
        raw = args.spec.read_bytes()
        if hashlib.sha256(raw).hexdigest() != args.spec_sha256:
            p.error("Concrete spec hash mismatch")
        spec = strict_json(raw)
    except (OSError, ValueError):
        p.error("Concrete spec unreadable or ambiguous")
    validate_plan_version(spec)
    if args.setup_environment:
        from .setup_environment import prepare
        ready = prepare(spec, args.resources)
        print("BPCE_SETUP_READY=" + ready["record_sha256"])
        return 0
    if args.parallel_launch:
        from .parallel.runner import launch
        return launch(spec, args.spec, args.resources, args.run_root, Path(sys.argv[0]).resolve(),
                      spec_sha256=args.spec_sha256)
    if args.parallel_task:
        from .parallel.runner import task
        return task(spec, args.resources, args.run_root, args.parallel_task)
    if 'parallel' in spec:
        p.error('A parallel plan must be entered through its coordinator')
    from os import environ
    try:
        allocation = _serial_profiler_context(spec, environ)
    except ValidationError as exc:
        p.error(str(exc))
    if allocation is not None:
        return execute(spec, args.resources, args.run_root,
                       profiler_gpu_context=allocation)
    return execute(spec, args.resources, args.run_root)


if __name__ == "__main__":
    sys.exit(main())
