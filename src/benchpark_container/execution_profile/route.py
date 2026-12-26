# SPDX-License-Identifier: Apache-2.0
"""Read and bind existing MPI qualification evidence without running any probe."""
from __future__ import annotations

import copy
import hashlib
import json
import re
from pathlib import Path

from .common import (ProfileError, check_digest, check_seal, identity, need,
                     read_json, read_json_with_digest, sha_file, strict)
from .binding import bind_plan, expected_launcher
from .model import validate_profile
from .receipt import verify_receipt


KINDS = {"site-direct", "container-follows-host", "experiment-shared", "host-follows-container"}
STATUS = "REAL_V2_COMMUNICATION_QUALIFIED_FOR_TOPOLOGY"
ROUTE_COLLECTOR = "execution-mpi-route-v1"


def _real(path):
    need(isinstance(path, (str, Path)), "Invalid evidence path")
    p = Path(path)
    need(p.is_absolute() and ".." not in p.parts, "An absolute evidence path without '..' is required")
    return p.resolve()


def _reference(path):
    path = _real(path)
    need(path.is_file(), "Evidence file missing: " + str(path))
    return {"path": str(path), "sha256": sha_file(path)}


def _check_reference(ref):
    strict(ref, {"path", "sha256"}, "Evidence reference")
    check_digest(ref["sha256"], "Evidence SHA256")
    p = _real(ref["path"])
    need(p.is_file() and sha_file(p) == ref["sha256"], "Evidence changed: " + str(p))
    return p


def _validate_topology(p):
    strict(p, {"schema_version", "nodes", "tasks", "workers_per_task", "spawn_owner", "placement"}, "Topology")
    need(type(p["schema_version"]) is int and p["schema_version"] == 2, "Only Parallel Schema v2")
    need(all(type(p[k]) is int and p[k] > 0 for k in ("nodes", "tasks", "workers_per_task")), "Invalid node/task counts")
    need(p["tasks"] >= p["nodes"], "Tasks less than nodes")
    need((p["spawn_owner"], p["placement"]) in (("launcher", "task"), ("application", "one-task-per-node")),
         "Unsupported spawn/placement combination")
    if p["spawn_owner"] == "launcher":
        need(p["workers_per_task"] == 1, "MPI rank owner cannot also spawn workers")
    else:
        need(p["tasks"] == p["nodes"], "Exactly one node agent per node")
    return p


def topology_from_plan(plan):
    return _validate_topology({k: plan[k] for k in
                               ("schema_version", "nodes", "tasks", "workers_per_task", "spawn_owner", "placement")})


def validate_candidate(candidate, profile, policy, receipt, spec):
    """Check *declared* topology and prepared actual prefix; no MPI version inference."""
    validate_profile(profile, policy)
    verify_receipt(receipt, profile, policy)
    strict(candidate, {"schema_version", "route_id", "kind", "system_id", "profile_sha256",
                       "receipt_sha256", "container_sha256", "container_mpi_sha256",
                       "container_mpi_path", "launcher_sha256", "extension_git_sha", "topology"}, "MPI candidate")
    need(type(candidate["schema_version"]) is int and candidate["schema_version"] == 1 and
         type(candidate["kind"]) is str and candidate["kind"] in KINDS, "MPI route type")
    need(type(candidate["route_id"]) is str and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,95}", candidate["route_id"]), "Route ID")
    need(type(candidate["system_id"]) is str and candidate["system_id"] == policy["site_id"], "Site identity differs")
    for key in ("profile_sha256", "receipt_sha256", "container_sha256", "container_mpi_sha256", "launcher_sha256"):
        check_digest(candidate[key], key)
    need(type(candidate["extension_git_sha"]) is str and re.fullmatch(r"[0-9a-f]{40}", candidate["extension_git_sha"]), "Extension revision")
    need(candidate["profile_sha256"] == identity(profile) and candidate["receipt_sha256"] == receipt["record_sha256"], "Different prepared profile/receipt")
    need(candidate["container_sha256"] == profile["container"]["digest"], "Container artifact differs")
    need(type(candidate["container_mpi_path"]) is str and candidate["container_mpi_path"].startswith("/")
         and ".." not in Path(candidate["container_mpi_path"]).parts, "Invalid container MPI library path")
    need(candidate["kind"] == profile["runtime"]["mpi_policy"] or
         (candidate["kind"] == "site-direct" and profile["launch"]["kind"] == "site"), "MPI policy differs")
    need(profile["application"]["uses_mpi"] and profile["application"]["entrypoint"] == "rank", "MPI rank entrypoint required")
    need(profile["launch"]["kind"] in ("mpi", "site"), "MPI rank needs external launcher")
    launcher = next((entry for entry in receipt["outputs"] if entry["id"] == profile["launch"]["executable_id"]), None)
    need(launcher is not None and launcher["sha256"] == candidate["launcher_sha256"], "Prepared MPI launcher identity differs")
    parallel = spec["parallel"]
    topology = topology_from_plan(parallel)
    need(topology == _validate_topology(candidate["topology"]), "MPI topology differs")
    need(topology["nodes"] <= profile["qualification"]["max_nodes"], "Profile topology bound exceeded")
    need(topology["spawn_owner"] == "launcher" and type(parallel.get("expected_workers")) is int
         and parallel["expected_workers"] == topology["tasks"], "MPI rank accounting differs")
    need(parallel.get("rank_environment") == profile["launch"]["rank_environment"], "MPI rank bindings differ")
    need(parallel["provider"] == "ramble-launcher-v1", "MPI validation requires upstream launcher")
    need(parallel["launcher"] == expected_launcher(profile, receipt, parallel), "Launcher prefix differs from prepared profile")
    need(spec["base"]["kind"] == "sif" and spec["base"]["sif_sha256"] == candidate["container_sha256"], "SIF digest differs")
    need(spec["runtime"]["runtime"] == profile["runtime"]["name"], "Container runtime differs")
    need(parallel.get("probe_required") is True, "MPI probe is required")
    return candidate


def _read_pin(ref):
    strict(ref, {"path", "sha256"}, "Evidence reference")
    path = _real(ref["path"])
    data, digest = read_json_with_digest(path)
    need(ref["sha256"] == digest, "Evidence changed: " + str(path))
    return data


def _trial_engine(runtime):
    # The smoke runs CPU-only. Compare the engine, not GPU selection or collectors.
    return identity({"runtime": runtime["runtime"], "executable": runtime.get("executable"),
                     "options": runtime.get("backend_options", {}),
                     "providers": [p for p in runtime.get("providers", []) if p["kind"] == "runtime"]})


def check_trial_plan(tested, spec, expected):
    parallel = tested["parallel"]
    need(topology_from_plan(parallel) == expected, "Test topology differs")
    need(parallel.get("launcher") == spec["parallel"]["launcher"], "Test launcher differs from intended plan")
    need(parallel.get("rank_environment") == spec["parallel"]["rank_environment"], "Test rank bindings differ")
    need(tested.get("base", {}).get("sif_sha256") == spec["base"]["sif_sha256"], "Test SIF differs")
    need(_trial_engine(tested["runtime"]) == _trial_engine(spec["runtime"]), "Test runtime differs")


def _trial_children(group_path, group, tested, spec, expected):
    """Correlate the dedicated MPI smoke case with the target's launch conditions."""
    need(group.get("status") == "COMPLETED" and type(group.get("exit_code")) is int and
         group["exit_code"] == 0, "MPI Group not completed")
    need(group.get("placement_validation") == "passed"
         and group.get("parallel_validation") == "application-probe-passed", "No real placement/communication probe")
    need(len(group.get("nodes", [])) == expected["nodes"], "Physical node count differs")
    check_trial_plan(tested, spec, expected)
    parallel = tested["parallel"]
    need(group.get("spec_sha256") == identity(tested) and group.get("condition_id") == tested.get("condition_id")
         and identity(group.get("resolved")) == identity(parallel), "Group spec differs from tested plan")
    members = group.get("members", [])
    need(len(members) == expected["tasks"], "Child task count differs")
    children = []
    for member in members:
        ref = member["cer"]
        path = (group_path.parent / ref["path"]).resolve()
        need(group_path.parent in path.parents and path.is_file(), "Child CER outside Group")
        item = {"path": str(path), "sha256": ref["sha256"]}
        cer = _read_pin(item)
        need(cer.get("status") == "COMPLETED", "Child CER not completed")
        obs = cer["observed"]
        need(obs["runtime"]["name"] == spec["runtime"]["runtime"], "Child Container Runtime mismatch")
        mapping = obs["execution_mapping"]
        rank = mapping["task_rank"]
        need(type(rank) is int and type(mapping["task_world_size"]) is int
             and mapping["task_world_size"] == expected["tasks"], "Child outer task mapping invalid")
        workers = mapping["workers"]
        need(len(workers) == 1 and type(workers[0]["world_size"]) is int
             and workers[0]["world_size"] == expected["tasks"], "Child MPI worker world differs")
        children.append({**item, "rank": rank})
    need(sorted(c["rank"] for c in children) == list(range(expected["tasks"])), "Duplicate or missing MPI task rank")
    return children


def verify_route_record(record, profile, policy, receipt, spec, *, verify_files=True):
    """Fail closed after Setup and before v2 plan publication."""
    strict(check_seal(record), {"schema_version", "status", "candidate", "candidate_sha256",
                               "profile_sha256", "receipt_sha256", "tested_spec", "group", "children",
                               "validator_sha256", "container_libmpi", "topology", "upstream_status",
                               "full_benchpark_ramble_e2e", "operationally_qualified", "remote_cleanup", "transport"}, "MPI route record")
    need(type(record["schema_version"]) is int and record["schema_version"] == 1, "Unsupported MPI route schema")
    check_digest(record["validator_sha256"], "MPI validator")
    need(record["status"] == STATUS and record["upstream_status"] == "ACCEPTANCE_PASS", "Unqualified MPI route")
    candidate = record["candidate"]
    validate_candidate(candidate, profile, policy, receipt, spec)
    need(record["candidate_sha256"] == identity(candidate) and identity(record["topology"]) == identity(candidate["topology"]), "Candidate was changed")
    need(record["profile_sha256"] == identity(profile) and record["receipt_sha256"] == receipt["record_sha256"], "Profile/receipt differs")
    need(record["container_libmpi"] == {"path": candidate["container_mpi_path"],
         "sha256": candidate["container_mpi_sha256"], "sif_sha256": candidate["container_sha256"]},
         "MPI library fingerprint differs")
    children = record["children"]
    need(type(children) is list and len(children) == record["topology"]["tasks"], "Child evidence count differs")
    if verify_files:
        from ..parallel.validation import check
        group_path = _real(record["group"]["path"])
        group = _read_pin(record["group"])
        tested = _read_pin(record["tested_spec"])
        for child in children:
            _check_reference({"path": child["path"], "sha256": child["sha256"]})
        actual = _trial_children(group_path, group, tested, spec, record["topology"])
        need(identity(actual) == identity(children), "Child evidence differs from validated Group")
        try:
            check(group_path, require_nodes=record["topology"]["nodes"], require_mpi=True,
                  expected_sha256=record["group"]["sha256"])
        except (ValueError, OSError, KeyError, TypeError) as error:
            raise ProfileError("Evidence changed: " + str(error)) from error
    need(record["full_benchpark_ramble_e2e"] is False and record["operationally_qualified"] is False
         and record["remote_cleanup"] == record["transport"] == "not_observed",
         "Misleading operation/Benchpark certification")
    return record


def _embedded_collector(record):
    """Separate additive provider: does not alter existing host/profile CER collector."""
    summary = {"schema_version": 1, "status": record["status"],
               "route_id": record["candidate"]["route_id"], "route_sha256": identity(record),
               "mpi_policy": record["candidate"]["kind"], "container_libmpi_sha256": record["candidate"]["container_mpi_sha256"],
               "launcher_sha256": record["candidate"]["launcher_sha256"],
               "qualification_group_sha256": record["group"]["sha256"],
               "qualified_topology": record["topology"], "scope": "validated-prior-v2-communication-not-current-attempt",
               "operationally_qualified": False}
    # Encoded input has no secrets/environments; static source safe for zip bundled Provider API v1.
    code = '''import json\n_INFO = json.loads(''' + repr(json.dumps(summary, sort_keys=True)) + ''')\ndef factory(api):\n    def collect(ctx, record, runner):\n        return api.CollectorResult(name="execution-mpi-route", status="complete", observed={"execution_mpi_route_p1": _INFO}, files={}, errors=[])\n    return collect\n'''
    compile(code, "<execution-mpi-route>", "exec")
    return {"schema_version": 1, "api_version": 1, "kind": "collector", "name": ROUTE_COLLECTOR,
            "code": code, "sha256": hashlib.sha256(code.encode()).hexdigest()}


def verify_plan_route(plan, profile, policy, receipt, record):
    """Confirm that the child honored the exact request and kept its evidence."""
    actual = [p for p in plan["runtime"]["providers"] if p.get("name") == ROUTE_COLLECTOR]
    expected = [] if record is None else [_embedded_collector(record)]
    need(identity(actual) == identity(expected), "MPI route in Concrete Plan differs from request")
    if record is not None:
        # Only the session provider changes between the original and profiled launcher.
        upstream = dict(plan, parallel=dict(plan["parallel"], provider="ramble-launcher-v1"))
        verify_route_record(record, profile, policy, receipt, upstream)


def attach_to_bound_plan(bound, raw, profile, policy, receipt, record, *, identity_fn=identity):
    """Add pinned route evidence while preserving upstream v2 and original launcher."""
    # Raw spec keeps upstream ramble-launcher-v1; bound spec has execution-profile-v1.
    verify_route_record(record, profile, policy, receipt, raw)
    expected = bind_plan(raw, profile, policy, receipt, identity_fn=identity_fn)
    need(identity(bound) == identity(expected), "Unexpected bound plan for MPI route")
    out = copy.deepcopy(bound)
    providers = out["runtime"]["providers"]
    need(type(providers) is list and not any(p.get("name") == ROUTE_COLLECTOR for p in providers), "Route already embedded")
    d = _embedded_collector(record)
    providers.append(d)
    out["condition_id"] = identity_fn({"original_profiled_condition_id": bound["condition_id"],
                                    "mpi_route_sha256": identity(record), "mpi_route_provider_sha256": d["sha256"]})
    return out


def load_qualified_route(path):
    return read_json(path)


def select_qualified_route(paths, profile, policy, receipt, raw_spec):
    """Select one eligible, content-verified record; never guess from version labels."""
    need(type(paths) in (list, tuple) and paths, "At least one qualified candidate record is required")
    selected = []
    rejected = []
    for path in paths:
        try:
            source = _real(path)
            record, digest = read_json_with_digest(source)
            verify_route_record(record, profile, policy, receipt, raw_spec)
            selected.append(({"path": str(source), "sha256": digest}, record))
        except (ProfileError, KeyError, OSError, TypeError, ValueError) as exc:
            rejected.append({"file": str(path), "reason": str(exc)[:200]})
    need(len(selected) == 1, "No unique qualified MPI route (count=" + str(len(selected)) + "); rejected=" + str(rejected))
    return {"status": STATUS, "selected": selected[0][0],
            "candidate": selected[0][1]["candidate"]["route_id"], "rejected": rejected}


def load_selected_route(path):
    """Load either an immutable qualified route record or a unique-route selection."""
    obj = read_json(path)
    if obj.get("status") == STATUS and "selected" in obj:
        ref = obj["selected"]
        route = _read_pin(ref)
        need(route.get("candidate", {}).get("route_id") == obj.get("candidate"), "Selected route changed")
        return route
    return obj
