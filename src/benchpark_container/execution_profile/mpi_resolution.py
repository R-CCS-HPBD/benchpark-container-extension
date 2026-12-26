"""Fail-closed route qualification for a prepared Execution Profile P0.

No MPI package manager, version guessing, or altered system MPI.  The site
selects a concrete approved profile.  A real Parallel-v2 communication result
and fingerprints authorize *only* the tested topology, image and launcher.
"""
from __future__ import annotations

import copy
import os
import re
import shutil
import subprocess
from pathlib import Path

from .common import atomic_new, identity, need, read_json, sealed, sha_file
from .qualification import check_verdict, run_validator
# Retain the operator API while keeping probe execution outside the archive.
from .route import (
    STATUS, KINDS as KINDS, ROUTE_COLLECTOR as ROUTE_COLLECTOR, _real, _reference,
    _trial_children, _validate_topology as _validate_topology, topology_from_plan, validate_candidate,
    verify_route_record as verify_route_record, attach_to_bound_plan as attach_to_bound_plan,
    load_qualified_route as load_qualified_route, load_selected_route as load_selected_route,
    select_qualified_route as select_qualified_route,
)


def _git(repo, *args):
    p = subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True, check=False)
    need(p.returncode == 0, "Cannot inspect source revision")
    return p.stdout.strip()


def _verify_source(extension, sha):
    extension = _real(extension)
    need(extension.is_dir(), "Extension path missing")
    need(type(sha) is str and re.fullmatch(r"[0-9a-f]{40}", sha), "Expected full Git SHA")
    need(_git(extension, "rev-parse", "HEAD") == sha, "Extension commit mismatch")
    need(not _git(extension, "status", "--porcelain", "--untracked-files=all"), "Extension source is dirty")
    checker = extension / "tools" / "validate_multinode_result.py"
    need(checker.is_file(), "Authoritative v2 validator missing")
    return checker


def inspection_runtime(spec, override=None):
    """Use the System command. Preserve argv[0] even for site symlinks."""
    runtime = spec["runtime"]
    need(runtime["runtime"] in ("apptainer", "singularity"), "Unsupported System runtime")
    if "executable" not in runtime:
        # Older standalone P1 plans supply this path explicitly.
        need(override is not None, "Missing System runtime executable")
        return str(override)
    command = runtime["executable"]
    need(type(command) is str and command and ("/" not in command or command.startswith("/")),
         "Invalid System runtime executable")
    executable = shutil.which(command)
    need(executable and os.path.isabs(executable), "System runtime executable unavailable")
    need(override is None or Path(override) == Path(executable), "Override differs from System runtime")
    return executable


def _image_identity(path):
    state = path.stat()
    return state.st_dev, state.st_ino, state.st_size, state.st_mtime_ns, state.st_ctime_ns


def container_mpi_fingerprint(sif, container_path, *, apptainer, timeout=90, expected_sif=None):
    """Read SHA256 of the actual *container file*; never guess from a version string."""
    sif = _real(sif)
    need(sif.is_file(), "SIF missing")
    need(type(container_path) is str and container_path.startswith("/") and ".." not in Path(container_path).parts,
         "Invalid MPI library path")
    app = Path(apptainer)
    need(app.is_absolute() and app.is_file() and os.access(app, os.X_OK), "Approved absolute runtime required")
    need(type(timeout) is int and 1 <= timeout <= 300, "Invalid timeout")
    state = _image_identity(sif)
    digest = sha_file(sif)
    need(expected_sif is None or expected_sif == digest, "SIF digest differs")
    need(_image_identity(sif) == state, "SIF changed during inspection")
    proc = subprocess.run([str(app), "exec", "--cleanenv", str(sif), "/usr/bin/sha256sum", container_path],
                          capture_output=True, text=True, timeout=timeout, check=False)
    need(_image_identity(sif) == state, "SIF changed during inspection")
    need(proc.returncode == 0, "Failed to fingerprint container MPI library")
    match = re.fullmatch(r"([0-9a-f]{64})\s+(.+)\n?", proc.stdout)
    need(match is not None and match.group(2) == container_path, "Unexpected container MPI fingerprint")
    return {"path": container_path, "sha256": match.group(1), "sif_sha256": digest}


def _group_evidence(case, spec, expected):
    # Existing v2 runner writes exactly one real Group. Reject synthetic top-level PASS.
    case = _real(case)
    need(case.is_dir() and (case / "spec.json").is_file(), "v2 case missing spec")
    groups = sorted((case / "runs").rglob("group.json"))
    need(len(groups) == 1, "Expected one new Execution Group")
    group_path = groups[0]
    group = read_json(group_path)
    tested = read_json(case / "spec.json")
    children = _trial_children(group_path, group, tested, spec, expected)
    return group_path, children


def qualify_real_route(*, candidate, profile, policy, receipt, spec, case, extension,
                       sif, apptainer, result_path, validator=None):
    """Promote a candidate only after a *real v2* Group passes its authoritative validator.

    Validator is loaded from the exact fixed Extension source; no caller override.
    Newly produced record never claims full Ramble E2E or remote cleanup.
    """
    need(validator is None, "The fixed source validator cannot be replaced")
    validate_candidate(candidate, profile, policy, receipt, spec)
    need(candidate["extension_git_sha"] == _git(extension, "rev-parse", "HEAD"), "Candidate source differs")
    checker = _verify_source(extension, candidate["extension_git_sha"])
    fingerprint = container_mpi_fingerprint(
        sif, candidate["container_mpi_path"], apptainer=inspection_runtime(spec, apptainer),
        expected_sif=candidate["container_sha256"])
    need(fingerprint["sif_sha256"] == candidate["container_sha256"], "Actual SIF digest differs")
    need(fingerprint["sha256"] == candidate["container_mpi_sha256"], "Actual libmpi digest differs")
    group_file, children = _group_evidence(case, spec, candidate["topology"])
    checker_before = sha_file(checker)
    group_pin = _reference(group_file)
    spec_pin = _reference(Path(case) / "spec.json")
    verdict = run_validator(checker, group_file, require_nodes=candidate["topology"]["nodes"], require_mpi=True)
    check_verdict(read_json(group_file), verdict, require_mpi=True)
    need(_reference(group_file) == group_pin and _reference(Path(case) / "spec.json") == spec_pin,
         "Evidence changed during route validation")
    need(sha_file(checker) == checker_before, "Upstream MPI checker changed")
    _verify_source(extension, candidate["extension_git_sha"])
    result = sealed({"schema_version": 1, "status": STATUS,
                     "candidate": candidate, "candidate_sha256": identity(candidate),
                     "profile_sha256": identity(profile), "receipt_sha256": receipt["record_sha256"],
                     "tested_spec": spec_pin, "group": group_pin, "children": children,
                     "validator_sha256": checker_before,
                     "container_libmpi": fingerprint,
                     "topology": copy.deepcopy(candidate["topology"]),
                     "upstream_status": verdict["status"],
                     "full_benchpark_ramble_e2e": False,
                     "operationally_qualified": False,
                     "remote_cleanup": "not_observed", "transport": "not_observed"})
    verify_route_record(result, profile, policy, receipt, spec)
    atomic_new(result_path, result)
    return result
