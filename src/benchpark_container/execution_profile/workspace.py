# SPDX-License-Identifier: Apache-2.0
"""Host side of the explicit execution-profile workspace setup operation."""
from __future__ import annotations

import os
from pathlib import Path
import subprocess
import tempfile

from .binding import SESSION, descriptors, load_binding, new_binding
from .common import ProfileError, identity, need, read_json, read_json_with_digest, sha_file
from .prepare import prepare
from .route import load_selected_route, verify_plan_route


def check_extension(root: Path) -> Path:
    """Allow a matching installed wheel or checkout, including its portable helper."""
    requested = (root / "src/benchpark_container").resolve()
    loaded = Path(__file__).resolve().parents[1]
    if requested != loaded:
        modules = ["ramble_adapter.py", "resources/runtime.pyz"]
        modules.extend(p.relative_to(loaded) for p in (loaded / "execution_profile").glob("*.py"))
        for relative in modules:
            target = requested / relative
            need(target.is_file() and sha_file(target) == sha_file(loaded / relative),
                 f"Requested Extension differs from active code: {relative}")
    return requested


def _workspace(command):
    need(len(command) >= 5 and Path(command[0]).is_absolute() and Path(command[0]).name == "ramble"
         and command[-2:] == ["workspace", "setup"], "Use an explicit Ramble workspace setup command")
    options = command[1:-2]
    need(options.count("--workspace-dir") == 1, "Use the explicit --workspace-dir form")
    index = options.index("--workspace-dir")
    need(index + 1 < len(options) and options[index+1] and not options[index+1].startswith("-")
         and all(o in ("--debug", "-d", "--verbose", "-v") for o in options[:index] + options[index+2:]),
         "Ambiguous workspace setup command")
    meta = Path(options[index+1]).resolve() / ".benchpark-extensions"
    need(not any(path.is_symlink() for path in (meta, meta / "concrete", meta / "resources", meta / "runs")),
         "Linked workspace state")
    need(not any((meta / "runs").rglob("cer.json")) and not any((meta / "runs").rglob("group.json")),
         "Refuse workspace setup over existing execution evidence")
    need(Path(command[0]).is_file() and os.access(command[0], os.X_OK), "Ramble executable missing")
    return meta


def _verify_plans(meta, reports, profile, policy, receipt, helper_digest, route):
    # A warm setup may legitimately leave every existing plan byte and mtime unchanged.
    seen = {p.name: read_json(p) for p in reports.glob("*.json") if not p.is_symlink()}
    need(seen, "Ramble rendered no Concrete Plans in this invocation")
    plans = sorted((meta / "concrete").glob("*.json"))
    need(not (meta / "concrete").is_symlink() and {p.name for p in plans} == set(seen),
         "Concrete Plans differ from the current workspace setup")
    for path in plans:
        need(path.is_file() and not path.is_symlink(), "Linked or missing Concrete Plan")
        plan, digest = read_json_with_digest(path)
        need(seen[path.name] == {"plan": str(path), "sha256": digest}
             and path.stem == identity(plan), "Concrete Plan changed after rendering")
        need(plan["resources"]["runtime.pyz"] == helper_digest, "Concrete Plan has a different Extension")
        need(plan["parallel"]["provider"] == SESSION, "Ramble ignored the execution-profile hook")
        providers = plan["runtime"]["providers"]
        need(all(d in providers for d in descriptors(profile, policy, receipt, plan["parallel"])),
             "Concrete Plan does not contain the prepared Profile descriptors")
        verify_plan_route(plan, profile, policy, receipt, route)
    return len(plans)


def setup(args):
    from ..ramble_adapter import _check_worker, _parent_plan

    command = args.ramble_command
    if command and command[0] == "--":
        command = command[1:]
    meta = _workspace(command)
    requested = check_extension(args.extension_root)
    helper_digest = sha_file(requested / "resources/runtime.pyz")
    resources = meta / "resources"
    parent = _parent_plan(resources)
    need(type(parent.get("resources")) is dict and parent["resources"].get("runtime.pyz") == helper_digest,
         "Workspace uses another Extension")
    try:
        _check_worker(resources, parent)
    except ValueError as error:
        raise ProfileError(f"Workspace Extension mismatch: {error}") from error
    profile, policy = read_json(args.profile), read_json(args.policy)
    route_path = os.environ.get("BPCE_MPI_QUALIFIED_ROUTE")
    route = load_selected_route(Path(route_path)) if route_path else None
    receipt = prepare(profile, policy, args.receipt, execute=args.execute)
    if not args.binding.exists():
        new_binding(args.profile, args.policy, args.receipt, args.binding)
    need(identity(load_binding(args.binding)) == identity((profile, policy, receipt)), "Existing binding differs")
    binding = args.binding.absolute()
    pin = sha_file(binding)
    with tempfile.TemporaryDirectory(prefix=".profile-setup-", dir=binding.parent) as reports:
        env = dict(os.environ, BPCE_EXECUTION_BINDING=str(binding), BPCE_PROFILE_SETUP_REPORTS=reports)
        if route_path:
            env["BPCE_MPI_QUALIFIED_ROUTE"] = str(Path(route_path).absolute())
        rc = subprocess.run(command, env=env, check=False).returncode
        if rc:
            return rc, None
        need(sha_file(binding) == pin, "Execution binding changed during setup")
        load_binding(binding)
        need(identity(_parent_plan(resources)) == identity(parent), "Workspace parent changed during setup")
        _check_worker(resources, parent)
        if route_path:
            need(identity(load_selected_route(Path(route_path))) == identity(route), "MPI route changed during setup")
        count = _verify_plans(meta, Path(reports), profile, policy, receipt, helper_digest, route)
    return 0, {"status": "PROFILED_WORKSPACE_SETUP", "concrete_plans": count,
               "runtime_executed": False, "mpi_compatibility": "NOT_TESTED"}
