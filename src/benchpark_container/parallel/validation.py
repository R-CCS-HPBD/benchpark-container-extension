# SPDX-License-Identifier: Apache-2.0
"""Shared checks at group closure and read-only v2 acceptance."""
from collections import Counter
import hashlib
import shlex
from uuid import UUID
from pathlib import Path

from ..util import ValidationError, identity, inside, strict_json, sha256
from .contract import validate_resolved
from .admission import validate_membership, validate_runtime_inputs, MAX_RUNTIME_INPUT_BYTES
from .probe import read_probe, validate_framework_groups
from ..cer.outcome import validate_outcome
from ..cer.evidence import validate_files, validate_directory_symlinks


def reference(path,root):
    path=Path(path); root=Path(root)
    rel=path.relative_to(root)
    current=root
    for part in rel.parts:
        current=current/part
        if current.is_symlink():raise ValidationError('Symlink in evidence reference')
    if not path.is_file():raise ValidationError('Invalid evidence reference')
    return {'path':path.relative_to(root).as_posix(),'sha256':sha256(path),'bytes':path.stat().st_size}


def record(path, expected_sha256=None):
    if path.is_symlink() or not path.is_file() or path.stat().st_size > 32*1024*1024:
        raise ValidationError('Invalid or excessive record size')
    raw = path.read_bytes()
    if expected_sha256 is not None and hashlib.sha256(raw).hexdigest() != expected_sha256:
        raise ValidationError("Evidence changed: " + str(path))
    data = strict_json(raw)
    if type(data) is not dict:
        raise ValidationError("Expected a record object")
    h = data.pop("record_sha256", None)
    if identity(data) != h:
        raise ValidationError('Record hash mismatch: ' + str(path))
    return data


def _success(code):
    return type(code) is int and code == 0


def schema(data, version):
    return type(data.get("schema_version")) is int and data["schema_version"] == version


def checked_node(path, ref, attempt_id):
    node = record(path, ref["sha256"])
    key = node.get("node_id")
    if (not schema(node, 1) or node.get("kind") != "benchpark-node-evidence"
            or node.get("group_attempt_id") != attempt_id or type(node.get("identity")) is not dict
            or identity(node["identity"]) != key or ref["path"] != f"nodes/{key}/node.json"):
        raise ValidationError("Node evidence identity mismatch")
    validate_files(path.parent, node.get("files", {}))
    return node


def _nodes(data, plan, root):
    refs = data.get("nodes")
    if type(refs) is not list or len(refs) != plan["nodes"]:
        raise ValidationError("Node evidence count differs")
    by_id = {}
    for ref in refs:
        path = inside(root, ref["path"], must_exist=True)
        if identity(reference(path, root)) != identity(ref):
            raise ValidationError("Node evidence changed")
        node = checked_node(path, ref, data["attempt_id"])
        if node["node_id"] in by_id:
            raise ValidationError("Duplicate Node evidence")
        by_id[node["node_id"]] = ref
    return by_id


def checked_runtime(root, ref, data, plan):
    if (not isinstance(ref, dict) or ref.get("path") != "runtime-inputs.json"
            or type(ref.get("bytes")) is not int or ref["bytes"] > MAX_RUNTIME_INPUT_BYTES):
        raise ValidationError("Invalid runtime input reference")
    path = root / ref["path"]
    if identity(reference(path, root)) != identity(ref):
        raise ValidationError("Runtime input file changed")
    runtime = record(path, ref["sha256"])
    return validate_runtime_inputs(runtime, plan, data["attempt_id"], data["spec_sha256"])


def _ddp(probe, resolved):
    plan = resolved["parallel"]
    parameters = resolved.get("parameters", {})
    device = parameters.get("probe_device")
    steps = str(parameters.get("steps"))
    # Early acceptance archives stored only the exact fixed smoke command.
    # Never infer DDP parameters from arbitrary user shell fragments.
    base = resolved.get("base", {})
    if (resolved.get("benchmark") == "torchrun-multinode-smoke" and base.get("release") == "acceptance-fixed"
            and "probe_device" not in parameters and "steps" not in parameters):
        python = base.get("tools", {}).get("python")
        if isinstance(python, str) and python:
            for candidate in ("cpu", "cuda", "rocm"):
                argv = [python, "/bench/torchrun_probe.py", "--device", candidate, "--steps", "3"]
                if candidate != "cpu":
                    argv.append("--require-device-uuid")
                if resolved.get("command") == [shlex.join(argv)]:
                    device, steps = candidate, "3"
    if (plan["spawn_owner"] != "application" or plan["placement"] != "one-task-per-node"
            or plan["nodes"] != plan["tasks"] or probe.get("rendezvous_backend") != "c10d"
            or device not in ("cpu", "cuda", "rocm")):
        raise ValidationError("DDP requires an observed c10d agent per node")
    for worker in probe["workers"]:
        observed = worker.get("device")
        if (worker.get("ddp_ok") is not True or worker.get("collective_ok") is not True
                or not _success(worker.get("restart_count")) or worker.get("test_double")
                or worker.get("rendezvous_backend") != "c10d" or "group_rank" not in worker
                or worker.get("backend") != ("gloo" if device == "cpu" else "nccl")
                or type(observed) is not dict or observed.get("type") != device
                or type(worker.get("torch_version")) is not str or not worker["torch_version"].strip()
                or type(worker.get("steps")) is not int or not 1 <= worker["steps"] <= 100
                or str(worker["steps"]) != steps):
            raise ValidationError("Missing or inconsistent DDP worker observation")


def _gpu_identity(worker, resolved):
    device = worker.get("device")
    vendor = resolved.get("runtime", {}).get("gpu")
    torchrun = (resolved.get("benchmark") == "torchrun-multinode-smoke"
                or "probe_device" in resolved.get("parameters", {}))
    if (worker.get("test_double") or type(device) is not dict
            or (device.get("type"), vendor) not in (("cuda", "nvidia"), ("rocm", "amd"))
            or type(device.get("uuid")) is not str
            or device.get("identity_status") == "unavailable"
            or (torchrun and (type(device.get("ordinal")) is not int
                              or device.get("identity_status") != "reported-by-pytorch"
                              or device["ordinal"] != worker["local_rank"]))):
        raise ValidationError("GPU identity is not verified")
    raw = device["uuid"].lower()
    try:
        key = UUID(raw[4:] if raw.startswith(("gpu-", "mig-")) else raw)
    except ValueError as exc:
        raise ValidationError("Invalid GPU identity") from exc
    if not key.int:
        raise ValidationError("Empty GPU identity")
    return worker["node_id"], key


def checked_child(root, data, member, nodes, *, require_success, require_mpi=False, require_ddp=False):
    """Keep failed children for diagnostics, never credit them as successful."""
    plan = data["resolved"]
    ref = member["cer"]
    path = inside(root, ref["path"], must_exist=True)
    if identity(reference(path, root)) != identity(ref):
        raise ValidationError("Child CER hash/size mismatch")
    child = record(path, ref["sha256"])
    result = child.get("result")
    if not isinstance(result, dict):
        raise ValidationError("Invalid child CER result")
    code = result.get("exit_code")
    if (type(code) is not int or type(member.get("exit_code")) is not int
            or member["exit_code"] != code or (code == 0) != (child.get("status") == "COMPLETED")
            or (require_success and code != 0)):
        raise ValidationError("Child execution incomplete or contradictory")
    validate_outcome(child["status"], result, child.get("observed"))
    files = child.get("files", {})
    validate_files(path.parent, files)
    from ..profiler_interop import verify_report_permission
    verify_report_permission(path.parent, child)
    observed = child["observed"]
    validate_directory_symlinks(path.parent, observed)
    mapping = observed["execution_mapping"]
    if (not schema(member, 1) or not schema(mapping, 1) or not schema(child, 2)
            or child.get("kind") != "benchpark-container-execution-record"
            or identity(mapping) != identity(member["mapping"])
            or type(member.get("task_rank")) is not int or type(mapping.get("task_rank")) is not int
            or member["task_rank"] != mapping["task_rank"] or member["node_id"] != mapping["node_id"]
            or member["group_attempt_id"] != data["attempt_id"] or mapping["group_attempt_id"] != data["attempt_id"]
            or mapping.get("role_id") != plan["role"] or mapping.get("session_id") != plan["session"]
            or mapping.get("spawn_owner") != plan["spawn_owner"] or type(mapping.get("task_world_size")) is not int
            or mapping["task_world_size"] != plan["tasks"] or type(mapping.get("task_local_rank")) is not int
            or not 0 <= mapping["task_local_rank"] < plan["tasks"]
            or child["condition_id"] != data["condition_id"] or child["attempt_id"] != member["container_attempt_id"]
            or child.get("run_id") != child["attempt_id"] or ref["path"] != f"containers/{child['attempt_id']}/cer.json"):
        raise ValidationError("Child membership identity differs")
    resolved = child["resolved"]
    if (identity(resolved) != data["spec_sha256"] or resolved["condition_id"] != data["condition_id"]
            or identity(resolved["parallel"]) != identity(plan)):
        raise ValidationError("Child resolved plan differs from group spec")
    node_ref = dict(observed.get("node_evidence", {}))
    node_ref.pop("group_path", None)  # The capture location can change when archived.
    if identity(node_ref) != identity(nodes.get(mapping["node_id"])):
        raise ValidationError("Child node reference differs")
    status = member.get("parallel_probe")
    if status != result.get("parallel_probe", "missing"):
        raise ValidationError("Child application probe status differs")
    if status != "passed":
        if (require_success or "workers" in mapping or "parallel-probe.json" in files
                or status not in ("failed", "missing", "not-requested")
                or (code == 0 and (plan["probe_required"] or status != "not-requested"))):
            raise ValidationError("Missing or inconsistent application probe")
        return path, child
    if ("parallel-probe.json" not in files or mapping.get("worker_observation") != "application-probe"):
        raise ValidationError("Missing recorded application probe")
    binding = {"rank": mapping["task_rank"], "local_rank": mapping["task_local_rank"]}
    raw, probe = read_probe(path.parent / "parallel-probe.json", plan, data["attempt_id"], binding, mapping["node_id"])
    if (hashlib.sha256(raw).hexdigest() != files["parallel-probe.json"]["sha256"]
            or identity(probe["workers"]) != identity(mapping["workers"])):
        raise ValidationError("Child probe differs from recorded workers")
    if require_ddp:
        _ddp(probe, resolved)
    if require_mpi:
        n = plan["expected_workers"]
        if type(probe.get("allreduce_sum")) is not int or probe["allreduce_sum"] != n * (n + 1) // 2:
            raise ValidationError("Wrong or missing MPI Allreduce sum")
        for worker in probe["workers"]:
            version = worker.get("mpi_library_version")
            if worker.get("test_double") or type(version) is not str or not version.strip():
                raise ValidationError("Missing MPI worker library observation")
    return path, child


def check(group_file, require_nodes=None, require_ddp=False, require_device_uuid=False, require_mpi=False,
          *, expected_sha256=None):
    group_file = Path(group_file).absolute()
    data = record(group_file, expected_sha256)
    root = group_file.parent
    if (not schema(data, 1) or data.get("launcher_status") != "COMPLETED"
            or data.get("kind") != "benchpark-execution-group" or data.get("status") != "COMPLETED"
            or not _success(data.get("exit_code")) or data.get("errors") != []):
        raise ValidationError("Group is not a successful, error-free execution")
    if data.get("placement_validation") != "passed":
        raise ValidationError("Group lacks verified task placement")
    plan = validate_resolved(data['resolved'])
    if plan['schema_version'] != 2:
        raise ValidationError('This acceptance gate requires v2 admission/evidence')
    if require_mpi and (plan["spawn_owner"] != "launcher" or plan["workers_per_task"] != 1):
        raise ValidationError("MPI acceptance requires one rank per outer task")
    if require_nodes is not None and (type(require_nodes) is not int or plan['nodes'] != require_nodes):
        raise ValidationError('Requested physical node count differs from acceptance gate')
    if data.get('parallel_validation') != 'application-probe-passed':
        raise ValidationError('Group has no complete application probe')
    shared = checked_runtime(root, data["runtime_inputs"], data, plan)
    nodes = _nodes(data, plan, root)
    members = data["members"]
    if type(members) is not list or len(members) != plan["tasks"]:
        raise ValidationError("Invalid task count in Group")
    mappings, devices = [], set()
    for member in members:
        _, child = checked_child(root, data, member, nodes, require_success=True,
                                 require_mpi=require_mpi, require_ddp=require_ddp)
        mapping = child["observed"]["execution_mapping"]
        mappings.append(mapping)
        if require_device_uuid:
            for worker in mapping["workers"]:
                key = _gpu_identity(worker, child["resolved"])
                if key in devices:
                    raise ValidationError("Duplicate per-node GPU identity")
                devices.add(key)
    if any("runtime_environment_sha256" in m and m["runtime_environment_sha256"] != identity(shared) for m in mappings):
        raise ValidationError("Task coordinator inputs differ from recorded inputs")
    if {m["node_id"] for m in mappings} != set(nodes):
        raise ValidationError("Task hosts differ from Node evidence")
    all_workers = [w for m in mappings for w in m["workers"]]
    if require_mpi:
        local_tasks = Counter(m["node_id"] for m in mappings)
        if any(type(w.get("local_world_size")) is not int or
               w["local_world_size"] != local_tasks[w["node_id"]] for w in all_workers):
            raise ValidationError("MPI local world differs from task placement")
    validate_membership(plan, mappings, data['attempt_id'])
    validate_framework_groups(members, plan)
    if sorted(w['rank'] for w in all_workers) != list(range(plan['expected_workers'])):
        raise ValidationError('Global worker membership is incomplete')
    for ref in data.get('shared_outputs',[]):
        if identity(reference(inside(root, ref['path'], must_exist=True), root)) != identity(ref):
            raise ValidationError('Shared output evidence changed')
    result = {'status':'ACCEPTANCE_PASS','physical_nodes':plan['nodes'],
            'outer_tasks':plan['tasks'],'workers':plan['expected_workers'],
            'scope':'declared launch/communication probe; NOT general scientific validity',
            'benchmark_condition_id':data['condition_id'],'group_attempt_id':data['attempt_id']}
    if require_ddp:
        result["ddp_workers"] = len(all_workers)
    if require_device_uuid:
        result["reported_gpu_identities"] = len(devices)
    if require_mpi:
        result["mpi_allreduce_sum"] = len(all_workers) * (len(all_workers) + 1) // 2
    return result
