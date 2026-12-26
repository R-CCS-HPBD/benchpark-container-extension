"""Small preparation/binding front end; MPI installation remains in existing tools."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .binding import new_binding
from .common import ProfileError, atomic_new, identity, read_json
from .model import host_fingerprint, validate_profile
from .prepare import prepare
from .qualification import qualify


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("host", help="Print observed host fingerprint; does not approve a Profile")
    d = sub.add_parser("digest", help="Canonical JSON digest for explicit operator approval")
    d.add_argument("file", type=Path)
    for cmd in ("validate", "prepare", "binding"):
        p = sub.add_parser(cmd)
        p.add_argument("--profile", required=True, type=Path)
        p.add_argument("--policy", required=True, type=Path)
        if cmd != "validate":
            p.add_argument("--receipt", required=True, type=Path)
        if cmd == "prepare":
            p.add_argument("--execute", action="store_true", help="Authorize approved local setup commands")
            p.add_argument("--dry-run", action="store_true")
        if cmd == "binding":
            p.add_argument("--output", required=True, type=Path)
    w = sub.add_parser("workspace-setup", help="Prepare approved host software, then invoke existing Ramble workspace setup")
    w.add_argument("--profile", required=True, type=Path)
    w.add_argument("--policy", required=True, type=Path)
    w.add_argument("--receipt", required=True, type=Path)
    w.add_argument("--binding", required=True, type=Path)
    w.add_argument("--execute", action="store_true")
    w.add_argument("--extension-root", required=True, type=Path)
    w.add_argument("ramble_command", nargs=argparse.REMAINDER)
    b = sub.add_parser("bind-plan", help="Create a new candidate Spec; never edits the original")
    b.add_argument("--binding", required=True, type=Path)
    b.add_argument("--spec", required=True, type=Path)
    b.add_argument("--output", required=True, type=Path)
    b.add_argument("--extension-root", required=True, type=Path)
    q = sub.add_parser("qualify")
    q.add_argument("--group", required=True, type=Path)
    q.add_argument("--nodes", required=True, type=int)
    q.add_argument("--profile-sha256", required=True)
    q.add_argument("--extension-root", required=True, type=Path)
    q.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    try:
        if args.command == "host":
            result = host_fingerprint()
        elif args.command == "digest":
            print(identity(read_json(args.file)))
            return 0
        elif args.command == "validate":
            p, s = read_json(args.profile), read_json(args.policy)
            validate_profile(p, s)
            result = {"status": "VALID_DECLARATION", "profile_sha256": identity(p), "mpi_compatibility": "NOT_TESTED"}
        elif args.command == "prepare":
            result = prepare(read_json(args.profile), read_json(args.policy), args.receipt,
                             execute=args.execute, dry_run=args.dry_run)
        elif args.command == "binding":
            result = new_binding(args.profile, args.policy, args.receipt, args.output)
        elif args.command == "workspace-setup":
            from .workspace import setup
            rc, result = setup(args)
            if rc:
                return rc
        elif args.command == "bind-plan":
            from .workspace import check_extension
            check_extension(args.extension_root)
            from benchpark_container.planning import validate_plan_version
            from .integration import wrap_concrete_plan
            plan = wrap_concrete_plan(lambda: validate_plan_version(read_json(args.spec)), binding=args.binding)
            result = plan()
            atomic_new(args.output, result)
            result = {"status": "NEW_SPEC_WRITTEN", "path": str(args.output), "runtime_executed": False}
        elif args.command == "qualify":
            from functools import partial
            from .qualification import run_validator
            from .workspace import check_extension
            check_extension(args.extension_root)
            check = partial(run_validator, args.extension_root / "tools/validate_multinode_result.py")
            result = qualify(args.group, require_nodes=args.nodes,
                             profile_sha256=args.profile_sha256, upstream_check=check, output=args.output)
        print(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))
        return 0
    except (ProfileError, OSError, ValueError, KeyError, TypeError, ImportError) as exc:
        print(f"BPCE_PROFILE_ERROR={type(exc).__name__}: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
