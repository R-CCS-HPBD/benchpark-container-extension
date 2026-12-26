# SPDX-License-Identifier: Apache-2.0
"""One coordinator per attempt. Task spawning/stopping is delegated upstream."""
from pathlib import Path
import sys
import uuid
from ..util import ValidationError, execution_environment, atomic_json, identity
from ..contracts import execution_timeout
from .contract import validate_resolved
from .session import session_provider
from .evidence import create_group, finalize_group, TaskContext


def launch(spec, spec_path, resources, run_root, helper, *, spec_sha256):
    from ..runtime import run_logged
    plan=validate_resolved(spec['parallel'])
    provider=session_provider(plan,spec['runtime'].get('providers',[]))
    timeout = execution_timeout(spec.get("timeout_seconds"))
    group = create_group(run_root, spec)
    generation = None
    frozen_hash = None
    code, state = 1, 'EXECUTION_ERROR'
    try:
        from ..generation import Ownership, managed
        if managed(spec):
            owner = Ownership(spec, resources)
            binding = owner.claim(group)
            generation = owner
            atomic_json(group/"generation.json", binding)
        # The coordinator already verified these bytes. Re-hashing the path
        # here would authorize a second version in the worker.
        worker = [spec['runtime']['worker_python'], str(helper), '--spec', str(spec_path),
                  '--spec-sha256', spec_sha256, '--resources', str(resources),
                  '--run-root', str(group/'containers'), '--parallel-task', str(group)]
        if plan['schema_version'] == 2:
            from .admission import freeze_runtime_inputs
            frozen = freeze_runtime_inputs(group, spec, execution_environment())
            frozen_hash = identity(frozen['environment'])
        if spec.get("profiler", {}).get("enabled"):
            from ..profiler_interop import (
                _frozen_bundle, validate_gpu_capture_admission)
            _frozen_bundle(spec, resources)
            shared = {}
            if plan["schema_version"] == 2:
                from .admission import load_runtime_inputs
                shared = load_runtime_inputs(group, spec)

            validate_gpu_capture_admission(spec, shared)

        command=provider.command(plan,worker)
        if not isinstance(command,(list,tuple)) or not command or not all(isinstance(x,str) and '\x00' not in x for x in command):
            raise ValidationError('Session provider must return a host argv')
        atomic_json(group/'launcher.json',{'command':command,'worker_argv':worker,
                   'provider':plan['provider'],'ownership':('container-local-direct' if plan['provider']=='container-local-v1' else 'existing-upstream-launcher')})
        code,state=run_logged(command,group/'launcher.log',timeout,execution_environment())
    except BaseException as exc:
        atomic_json(group/'launcher-error.json',{'type':type(exc).__name__,'error':str(exc)})
    finally:
        try:
            code, record = finalize_group(group, code, state, spec=spec, generation=generation,
                                          frozen_hash=frozen_hash)
        except BaseException as exc:
            if generation is not None:
                generation.interrupt(group, exc)
            raise
        print('BPCE_GROUP='+str(group/'group.json'),file=sys.stderr)
    return code


def task(spec,resources,run_root,group):
    from ..runtime import execute
    try:
        context=TaskContext(group,spec)
        return execute(spec,resources,run_root,execution_context=context)
    except BaseException as exc:
        directory=Path(group)/'rejections'
        if directory.is_dir():
            atomic_json(directory/(uuid.uuid4().hex+'.json'),{'type':type(exc).__name__,'error':str(exc)})
        print('BPCE parallel task failed: '+str(exc),file=sys.stderr)
        return 1
