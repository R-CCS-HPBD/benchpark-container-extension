# SPDX-License-Identifier: Apache-2.0
"""Group membership, per-node evidence and container links; never a Node CER tree.

Filesystem publication is deliberately the initial transport contract. All
participating nodes must see the same group/resources directory. Each member
owns a directory and immutable records; only the coordinator finalizes a group.
"""
import copy
import fcntl
import os
from pathlib import Path
import socket
import uuid
from ..util import ValidationError, execution_environment, atomic_json, identity, check_no_secrets
from ..cer.recording import now
from ..cer.collectors.base import CollectorContext, CommandRunner
from ..cer.collectors.registry import collect_hardware_safely
from .contract import validate_resolved
from .session import session_provider

from .probe import read_probe
from .admission import MAX_TASK_RECORD_BYTES, member_slots, read_shared, validate_membership
from .validation import checked_child, checked_node, checked_runtime, record as read_record, reference


MAX_GROUP_RECORD_BYTES = 32 * 1024 * 1024


def node_identity():
    try:boot=Path('/proc/sys/kernel/random/boot_id').read_text().strip()
    except OSError:boot='unavailable'
    data={'hostname':socket.gethostname(),'boot_id':boot}
    return identity(data),data


def create_group(root,spec):
    validate_resolved(spec["parallel"])
    root=Path(root).resolve();root.mkdir(parents=True,exist_ok=True)
    group=root/uuid.uuid4().hex;group.mkdir(mode=0o700)
    for name in ('members','nodes','shared-outputs','rejections'):(group/name).mkdir()
    atomic_json(group/'started.json', _start_record(group, spec, now()))
    return group


def _start_record(group, spec, timestamp):
    plan = spec["parallel"]
    data={'schema_version':1,'kind':'benchpark-execution-group','attempt_id':group.name,
          'condition_id':spec['condition_id'],'repeat_index':spec.get('repeat_index'),
          'ramble_experiment':spec.get('ramble_experiment'),'started_at':timestamp,
          'spec_sha256':identity(spec),'resolved':plan,'status':'RUNNING',
          'filesystem_contract':'shared-visible-paths','scientific_validity':'not-assessed',
          'measurement_validity':'apps-owned'}
    if spec.get("profiler", {}).get("enabled"):
        data["profiler"] = copy.deepcopy(spec["profiler"])
    return data


def _read_start(group, spec):
    data = read_shared(group/'started.json', MAX_GROUP_RECORD_BYTES)
    if (data.get("attempt_id") != group.name or not isinstance(data.get("started_at"), str)
            or (spec is not None and identity(data) != identity(_start_record(group, spec, data["started_at"])))):
        raise ValidationError("Group/spec mismatch")
    validate_resolved(data["resolved"])
    return data


def _node_evidence(group):
    node_id, node = node_identity()
    directory = group/'nodes'/node_id
    if ((group/'nodes').is_symlink() or directory.is_symlink()
            or (directory/'collection.lock').is_symlink()):
        raise ValidationError('Linked node evidence directory')
    directory.mkdir(exist_ok=True)
    with (directory/'collection.lock').open('a+b') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        target=directory/'node.json'
        if not target.exists():
            data={'schema_version':1,'kind':'benchpark-node-evidence','node_id':node_id,
                  'group_attempt_id':group.name,'identity':node,'capture_phase':'pre-container-execution',
                  'captured_at':now(), 'scope':'host-visible; device visibility may be allocation-restricted'}
            try:
                ctx=CollectorContext(directory,capture_phase='pre-container-execution')
                result=collect_hardware_safely(ctx,CommandRunner())
                data.update(observed=result.observed,files=result.files,status=result.status,errors=result.errors)
            except Exception as exc:
                data.update(status='partial',errors=[type(exc).__name__+': '+str(exc)])
            data['record_sha256']=identity(data);atomic_json(target,data)
        saved = read_record(target)
        if saved['node_id'] != node_id or saved['group_attempt_id'] != group.name or saved.get("identity") != node:
            raise ValidationError('Node evidence identity mismatch')
    return node_id,reference(target,group)


class TaskContext:
    def __init__(self,group,spec):
        self.group=Path(group).resolve(strict=True);self.spec=spec;self.plan=validate_resolved(spec['parallel'])
        _read_start(self.group, spec)
        if (self.group/'closed.json').exists() or (self.group/'closed.json').is_symlink():
            raise ValidationError('Group is already closed')
        member_slots(self.group, self.plan)
        provider=session_provider(self.plan,spec['runtime'].get('providers',[]))
        self.binding=provider.binding(self.plan,execution_environment())
        # Validate external providers' output too; shape does not imply app MPI success.
        if (not isinstance(self.binding, dict) or set(self.binding)!= {'rank','size','local_rank'} or
                any(type(v) is not int or v<0 for v in self.binding.values()) or
                self.binding['size']!=self.plan['tasks'] or self.binding['rank']>=self.plan['tasks'] or
                self.binding['local_rank']>=self.plan['tasks']):
            raise ValidationError('Invalid provider task binding')
        self.slot=self.group/'members'/str(self.binding['rank'])
        self.slot.mkdir(mode=0o700,exist_ok=False) # duplicate rank is never last-wins
        self.node_id,self.node_ref=_node_evidence(self.group)
        self.mapping={'schema_version':1,'group_attempt_id':self.group.name,
            'node_id':self.node_id,'role_id':self.plan['role'],'session_id':self.plan['session'],
            'task_rank':self.binding['rank'],'task_world_size':self.binding['size'],
            'task_local_rank':self.binding['local_rank'],'spawn_owner':self.plan['spawn_owner'],
            'host_helper_pid':os.getpid(),'host_affinity':sorted(os.sched_getaffinity(0)) if hasattr(os,'sched_getaffinity') else None,
            'device_visibility':{k:os.environ[k] for k in ('CUDA_VISIBLE_DEVICES','ROCR_VISIBLE_DEVICES','HIP_VISIBLE_DEVICES') if k in os.environ},
            'worker_observation':'not-yet-collected','generation':0}
        self.shared_environment = {}
        if self.plan['schema_version'] == 2:
            from .admission import load_runtime_inputs, wait_for_members
            self.shared_environment = load_runtime_inputs(self.group, spec, execution_environment())
            self.mapping['runtime_environment_sha256'] = identity(self.shared_environment)
        atomic_json(self.slot/'task-started.json',self.mapping)
        if self.plan['schema_version'] == 2:
            admitted = wait_for_members(self.group, self.plan)
            atomic_json(self.slot/'admission.json', admitted)

    def started(self,attempt,record):
        record['observed']['execution_mapping']=copy.deepcopy(self.mapping)
        record['observed']['node_evidence']=dict(self.node_ref,group_path=str(self.group))
        atomic_json(self.slot/'container-started.json',{'attempt_id':record['attempt_id'],
             'directory':Path(attempt).relative_to(self.group).as_posix(),
             'group_attempt_id':self.group.name,'node_id':self.node_id})

    def environment(self):
        names=set(self.plan['environment'])|set(self.plan['rank_environment'].values())
        values={k:v for k,v in execution_environment().items() if k in names or any(k.startswith(p) for p in self.plan['environment_prefixes'])}
        check_no_secrets(values)
        reserved={'BPCE_GROUP_ATTEMPT_ID':self.group.name,'BPCE_TASK_RANK':str(self.binding['rank']),
                  'BPCE_TASK_COUNT':str(self.binding['size']),'BPCE_TASK_LOCAL_RANK':str(self.binding['local_rank']),
                  'BPCE_EXPECTED_WORKERS':str(self.plan['expected_workers']),
                  'BPCE_WORKERS_PER_TASK':str(self.plan['workers_per_task']),
                  'BPCE_NODE_ID':self.node_id,'BPCE_PARALLEL_PROBE':'/bpce/work/parallel-probe.json'}
        if self.plan['schema_version'] == 2:
            reserved.update(BPCE_NODE_COUNT=str(self.plan['nodes']),
                            BPCE_TASK_PLACEMENT=self.plan['placement'])
        if set(values) & set(reserved):
            raise ValidationError('Site environment collides with BPCE ownership')
        if self.plan['schema_version'] == 2:
            from .admission import load_runtime_inputs
            shared = load_runtime_inputs(self.group, self.spec, execution_environment())
            if shared != self.shared_environment:
                raise ValidationError('Coordinator inputs changed after admission')
            values.update(shared)
        values.update(reserved);return values

    def capture_probe(self,attempt,record):
        source=Path(attempt)/'scratch/work/parallel-probe.json'
        if not source.exists() and not source.is_symlink():
            record['result']['parallel_probe']='missing' if self.plan['probe_required'] else 'not-requested'
            return not self.plan['probe_required']
        raw, probe = read_probe(source, self.plan, self.group.name, self.binding, getattr(self, "node_id", None))
        workers = probe["workers"]
        # Keep the bytes we validated. Do not re-open a mutable application path.
        with (Path(attempt) / "parallel-probe.json").open("xb") as stream:
            stream.write(raw)
        record['observed']['execution_mapping'].update(workers=workers,worker_observation='application-probe')
        record['result']['parallel_probe']='passed'
        return True

    def completed(self,attempt,record,code):
        atomic_json(self.slot/'result.json',{'schema_version':1,'group_attempt_id':self.group.name,
            'node_id':self.node_id,'task_rank':self.binding['rank'],'exit_code':code,
            'container_attempt_id':record['attempt_id'],'cer':reference(Path(attempt)/'cer.json',self.group),
            'mapping':copy.deepcopy(record['observed'].get('execution_mapping',{})),
            'parallel_probe':record['result'].get('parallel_probe','missing')})


def _check_slot(group, slot, result, plan, cer):
    task = read_shared(slot/"task-started.json", MAX_TASK_RECORD_BYTES)
    initial = {k: v for k, v in result["mapping"].items() if k != "workers"}
    initial["worker_observation"] = "not-yet-collected"
    if identity(initial) != identity(task) or str(result["task_rank"]) != slot.name:
        raise ValidationError("Child task registration differs")
    expected = {"attempt_id": result["container_attempt_id"], "node_id": result["node_id"],
                "group_attempt_id": group.name, "directory": cer.parent.relative_to(group).as_posix()}
    if read_shared(slot/"container-started.json", MAX_TASK_RECORD_BYTES) != expected:
        raise ValidationError("Container registration differs")
    if plan["schema_version"] == 2:
        admitted = read_shared(slot/"admission.json", MAX_TASK_RECORD_BYTES)
        if identity(admitted) != identity(dict(task_count=plan["tasks"], node_count=plan["nodes"],
                                              placement=plan["placement"])):
            raise ValidationError("Task admission differs")


def finalize_group(group, launcher_code, launcher_state, *, spec=None, generation=None, frozen_hash=None):
    group = Path(group)
    if (group/'group.json').exists() or (group/'group.json').is_symlink():
        raise ValidationError('Execution group is already finalized')
    errors = []
    if (type(launcher_code) is not int or (launcher_code == 0) != (launcher_state == 'COMPLETED')):
        errors.append('inconsistent-launcher-result')
        launcher_code = 1
    atomic_json(group/'closed.json', {'closed_at': now(), 'launcher_exit_code': launcher_code})
    try:
        data = _read_start(group, spec)
    except ValidationError as exc:
        if spec is None:
            raise
        data = _start_record(group, spec, None)
        errors.append('invalid-start-record: '+str(exc))
    plan = data["resolved"]
    results, ranks, nodes, workers = [], [], set(), []
    profiled = "profiler" in data or bool(
        spec and spec.get("profiler", {}).get("enabled"))
    profile_plan = None
    shared = {}
    if profiled:
        try:
            if (spec is None or identity(spec) != data["spec_sha256"]
                    or identity(data.get("profiler")) != identity(spec.get("profiler"))):
                raise ValidationError("Group Profiler plan identity mismatch")
            if plan["schema_version"] == 2:
                from .admission import load_runtime_inputs
                shared = load_runtime_inputs(group, spec)
            profile_plan = spec
        except Exception as exc:
            errors.append("profiler-plan: "+str(exc))
    verified_cases = []
    unprofiled_attempts = set()
    node_records = {}
    collection_partial = False
    if (group/'nodes').is_symlink() or not (group/'nodes').is_dir():
        errors.append("invalid-node-directory")
    else:
        for directory in sorted((group/'nodes').iterdir()):
            try:
                path = directory/'node.json'
                ref = reference(path, group)
                node = checked_node(path, ref, group.name)
                node_records[node["node_id"]] = ref
                collection_partial |= node.get("status") != "complete"
            except Exception as exc:
                errors.append('node-evidence-integrity: '+str(exc))
                collection_partial = True
    node_refs = list(node_records.values())
    try:
        slots = sorted(member_slots(group, plan))
        if list((group/'rejections').glob('*.json')):
            errors.append('rejected-task-entry')
    except ValidationError as exc:
        slots = []
        errors.append('invalid-registration: '+str(exc))
    for slot in slots:
        try:
            result = read_shared(slot/'result.json', MAX_GROUP_RECORD_BYTES)
            cer, child = checked_child(group, data, result, node_records, require_success=False)
            _check_slot(group, slot, result, plan, cer)
            ranks.append(result['task_rank']);nodes.add(result['node_id'])
            workers.extend(result['mapping'].get('workers',[]));results.append(result)
            if result['exit_code']!=0:errors.append('task-failed:'+str(result['task_rank']))
            if profiled:
                try:
                    if profile_plan is None:
                        raise ValidationError("Group Profiler plan not verified")
                    from ..profiler_group import verify_group_capture
                    detail, receipt = verify_group_capture(
                        cer.parent, child, profile_plan, shared)
                    if receipt is not None:
                        detail["receipt"] = reference(receipt, group)
                    result["profiler_evidence"] = detail
                    if detail["capture_status"] == "NOT_SELECTED" and detail["link_status"] == "NOT_APPLICABLE":
                        unprofiled_attempts.add(cer.parent)
                    else:
                        if not detail["accepted"]:
                            errors.append("profiler-not-accepted:"+str(result["task_rank"]))
                        if detail["link_status"] != "VERIFIED":
                            errors.append("profiler-link-"+detail["link_status"].lower()
                                          +":"+str(result["task_rank"]))
                except Exception as exc:
                    result["profiler_evidence"] = {
                        "capture_status":"INVALID_OR_UNAVAILABLE",
                        "accepted":False,"link_status":"UNAVAILABLE",
                        "error":str(exc)}
                    errors.append("profiler-evidence:"+str(result["task_rank"]))
            if generation is not None:
                verified_cases.append((cer.parent, child))
        except Exception as exc:
            errors.append('task-'+slot.name+': '+str(exc))
    if len(ranks) != plan['tasks'] or sorted(ranks) != list(range(len(ranks))):
        errors.append('incomplete-or-duplicate-task-membership')
    if len(nodes) != plan['nodes'] or nodes != set(node_records):
        errors.append('participating-node-count-mismatch')
    probe='unverified'
    if len(results)==plan['tasks'] and all(x['parallel_probe']=='passed' for x in results):
        if len(workers) == plan['expected_workers'] and sorted(x['rank'] for x in workers) == list(range(len(workers))):
            probe='application-probe-passed'
        else:errors.append('application-world-membership-mismatch');probe='failed'
    elif plan['probe_required']:
        errors.append('required-application-probe-missing-or-failed');probe='failed'
    runtime_inputs_ref = None
    if plan['schema_version'] == 2:
        from .probe import validate_framework_groups
        try:
            runtime_inputs_ref = reference(group/'runtime-inputs.json', group)
            values = checked_runtime(group, runtime_inputs_ref, data, plan)
            digest = identity(values)
            if ((frozen_hash is not None and digest != frozen_hash)
                    or any(r['mapping'].get('runtime_environment_sha256') != digest for r in results)):
                raise ValidationError('Coordinator inputs changed after admission')
            validate_membership(plan, [r['mapping'] for r in results], group.name)
            if probe == 'application-probe-passed':
                validate_framework_groups(results, plan)
        except Exception as exc:
            errors.append('v2-contract: '+str(exc))
    shared_files=[]
    outputs = group/'shared-outputs'
    if outputs.is_symlink() or not outputs.is_dir():
        errors.append("invalid-shared-outputs-directory")
    for p in sorted(outputs.rglob('*')) if outputs.is_dir() and not outputs.is_symlink() else ():
        if p.is_symlink():
            errors.append('shared-output-symlink: '+p.relative_to(group).as_posix())
        elif p.is_file():
            try:shared_files.append(reference(p,group))
            except Exception as exc:errors.append('shared-output-integrity: '+str(exc))
    code=launcher_code if launcher_code else (1 if errors else 0)
    status='COMPLETED' if code==0 else (launcher_state if launcher_state in ('TIMEOUT','INTERRUPTED') else 'FAILED')
    incomplete='incomplete-or-duplicate-task-membership' in errors
    if incomplete and launcher_code==0:status='INCOMPLETE'
    data.update(status=status,finished_at=now(),launcher_status=launcher_state,exit_code=code,
        members=results,nodes=node_refs,shared_outputs=shared_files,
        errors=errors,parallel_validation=probe,
        cleanup_status='unverified-missing-members' if incomplete else 'child-runtime-status-recorded',
        evidence_completeness='partial' if incomplete or collection_partial else 'membership-records-complete',
        resource_binding_validation='host-visible-only; no new enforcement',
        communication_validation='application-reported' if probe=='application-probe-passed' else 'unverified')
    if plan['schema_version'] == 2:
        data['runtime_inputs'] = runtime_inputs_ref
        data['placement_validation'] = 'passed' if not errors else 'failed'
    if profile_plan is not None:
        from ..profiler_group import summarize_rank_captures
        data.update(summarize_rank_captures(profile_plan, results))
    elif profiled:
        data.update(profiler_validation="failed", profiler_provenance="INCOMPLETE",
                    profiler_workload_status="UNKNOWN")
    if generation is not None:
        try:
            if incomplete or errors and any(not e.startswith("task-failed:") for e in errors):
                raise ValidationError("Incomplete group evidence for generation release")
            data["generation_release"] = generation.finish(
                group, verified_cases, code, parallel=True, unprofiled_attempts=unprofiled_attempts)
        except Exception as exc:
            generation.interrupt(group, exc)
            code = 1
            data.update(exit_code=1, status="FAILED")
            data["errors"].append("generation-release: " + str(exc))
    data['record_sha256']=identity(data);atomic_json(group/'group.json',data)
    return code,data
