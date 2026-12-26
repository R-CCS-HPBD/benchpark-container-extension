# SPDX-License-Identifier: Apache-2.0
"""Validation of explicit application observations, never inferred MPI success."""
from pathlib import Path

from ..util import ValidationError, check_no_secrets, strict_json

MAX_PROBE_BYTES = 1024 * 1024


def read_probe(path, plan, group_id, binding, node_id):
    """Apply the same application observation rules during capture and offline replay."""
    path = Path(path)
    if path.is_symlink() or not path.is_file():
        raise ValidationError("Invalid parallel probe file")
    with path.open("rb") as stream:
        raw = stream.read(MAX_PROBE_BYTES + 1)
    if len(raw) > MAX_PROBE_BYTES:
        raise ValidationError("Invalid parallel probe file")
    probe = strict_json(raw)
    if (type(probe) is not dict or type(probe.get("schema_version")) is not int
            or probe["schema_version"] != plan["schema_version"] or probe.get("group_attempt_id") != group_id):
        raise ValidationError("Parallel probe schema/group mismatch")
    workers = probe.get("workers")
    if type(workers) is not list or len(workers) != plan["workers_per_task"]:
        raise ValidationError("Parallel probe worker count mismatch")
    ranks = []
    for worker in workers:
        if (type(worker) is not dict or type(worker.get("rank")) is not int
                or not 0 <= worker["rank"] < plan["expected_workers"]
                or type(worker.get("world_size")) is not int or worker["world_size"] != plan["expected_workers"]):
            raise ValidationError("Parallel probe rank/world mismatch")
        ranks.append(worker["rank"])
    if len(set(ranks)) != len(ranks):
        raise ValidationError("Parallel probe duplicate ranks")
    if plan["spawn_owner"] == "launcher" and ranks != [binding["rank"]]:
        raise ValidationError("Application rank differs from launcher task rank")
    if plan["schema_version"] == 2:
        validate_worker_bindings(workers, plan, binding, node_id)
    if probe.get("collective_ok") is not True:
        raise ValidationError("Application collective probe failed")
    check_no_secrets(probe)
    return raw, probe


def validate_worker_bindings(workers, plan, binding, node_id):
    """v2 checks local identity without assuming c10d rank == outer task rank."""
    local = []
    groups = set()
    for worker in workers:
        if (worker.get('node_id') != node_id or type(worker.get('task_rank')) is not int
                or worker['task_rank'] != binding['rank']
                or type(worker.get('pid')) is not int or worker['pid'] <= 0
                or worker.get('pid_scope') != 'container'
                or type(worker.get('local_rank')) is not int or worker['local_rank'] < 0):
            raise ValidationError('Probe worker/task/node identity mismatch')
        local.append(worker['local_rank'])
        if 'group_rank' in worker:
            if type(worker['group_rank']) is not int or not 0 <= worker['group_rank'] < plan['tasks']:
                raise ValidationError('Invalid framework group rank')
            groups.add(worker['group_rank'])
    if plan['spawn_owner'] == 'launcher':
        if local != [binding['local_rank']]:
            raise ValidationError('MPI local rank differs from outer task binding')
    else:
        if sorted(local) != list(range(plan['workers_per_task'])):
            raise ValidationError('Application local worker membership mismatch')
        if any(type(w.get('local_world_size')) is not int or w['local_world_size'] != plan['workers_per_task'] for w in workers):
            raise ValidationError('Application local world size mismatch')
        if groups and (len(groups) != 1 or any('group_rank' not in w for w in workers)):
            raise ValidationError('Framework group rank inconsistent within an agent')


def validate_framework_groups(results, plan):
    workers = [w for result in results for w in result['mapping'].get('workers', [])]
    if not any('group_rank' in w for w in workers):
        return
    if any('group_rank' not in w for w in workers):
        raise ValidationError('Incomplete framework group evidence')
    groups = [set(w['group_rank'] for w in r['mapping'].get('workers', [])) for r in results]
    if any(len(g) != 1 for g in groups) or sorted(next(iter(g)) for g in groups) != list(range(plan['tasks'])):
        raise ValidationError('Framework group membership mismatch')
    # No arithmetic mapping of c10d group/global ranks to Scheduler task ranks.
