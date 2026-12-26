# SPDX-License-Identifier: Apache-2.0
import datetime
import os
from pathlib import Path
import platform
import socket
import uuid
from ..util import atomic_json, identity, sha256
from .collectors import collect_v1
from .collectors.base import merge_additive, merge_file_metadata


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def start_run(root, spec):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    run_id = uuid.uuid4().hex
    directory = root / run_id
    directory.mkdir(mode=0o700)
    # run_id is a globally unique attempt, not the condition or repeat identity.
    record = {"schema_version": 2, "kind": "benchpark-container-execution-record",
        "run_id": run_id, "attempt_id": run_id, "condition_id": spec["condition_id"],
        "repeat_index": spec.get("repeat_index", "unknown"),
        "ramble_experiment": spec.get("ramble_experiment", "unknown"),
        "started_at": now(), "status": "RUNNING", "resolved": spec,
        "observed": {"host": {"hostname": socket.gethostname(), "os": platform.system(),
            "kernel": platform.release(), "machine": platform.machine()},
            "allocation": {k: os.environ[k] for k in
                ("SLURM_JOB_ID", "SLURM_JOB_NODELIST", "SLURM_NNODES", "CUDA_VISIBLE_DEVICES",
                 "ROCR_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES") if k in os.environ}},
        "result": {"benchmark_validity": "not-assessed", "quality": "not-assessed"},
        "privacy": {"environment": "explicit allowlist only", "credentials": "not-collected"}}
    atomic_json(directory / "started.json", record)
    return directory, record


def finish_run(directory, record, *, before_seal=None):
    import copy
    from ..util import ValidationError
    from .evidence import evidence_file_metadata, validate_files
    from .collectors.publication import require_open
    directory = Path(directory)
    if (directory / "cer.json").exists():
        raise FileExistsError(str(directory / "cer.json"))
    require_open(directory)
    record["finished_at"] = now()
    files = copy.deepcopy(record.get("files", {}))
    # A registered artifact changing is integrity failure, not an optional
    # collector failure. Keep started.json and raise instead of resealing it.
    _validate_before_seal(directory, record, files)
    # Follow file/directory links within the Attempt evidence boundary.
    # Hash the resolved content and preserve the logical reference path.
    paths = []
    directory_links = {}
    excluded = ("cer.json", "started.json", "evidence-integrity-failure.json")
    for path in directory.iterdir():
        if path.name not in excluded and (path.is_file() or
                                           (path.is_symlink() and not path.is_dir())):
            paths.append(path)
    root = directory.resolve(strict=True)
    disposable = "rootfs" in record.get("resolved", {}).get("runtime", {}).get("backend_options", {})
    for folder in ("outputs", "source-evidence"):
        subtree = directory / folder
        if not subtree.exists() and not subtree.is_symlink():
            continue
        stack = [(subtree, frozenset())]
        while stack:
            path, ancestors = stack.pop()
            try:
                target = path.resolve(strict=True)
            except (OSError, RuntimeError) as exc:
                raise ValidationError("Unresolvable evidence path: " + str(path)) from exc
            if not target.is_relative_to(root):
                raise ValidationError("Evidence path escapes attempt: " + str(path))
            relative = target.relative_to(root)
            if disposable and relative.parts and relative.parts[0] in {
                    ".runtime", ".runtime-control", ".owner-probe-scratch"}:
                raise ValidationError("Evidence references private runtime state: " + str(path))
            if path.is_dir():
                if target in ancestors:
                    raise ValidationError("Cyclic evidence directory symlink: " + str(path))
                if path.is_symlink():
                    name = path.relative_to(directory).as_posix()
                    directory_links[name] = {
                        "link_target": os.readlink(path),
                        "resolved_path": target.relative_to(root).as_posix(),
                    }
                following = ancestors | {target}
                for child in sorted(path.iterdir(), reverse=True):
                    stack.append((child, following))
            elif path.is_file() or path.is_symlink():
                paths.append(path)
    if directory_links:
        observed = record.setdefault("observed", {})
        previous = observed.get("evidence_directory_symlinks")
        if previous is not None and previous != directory_links:
            raise ValidationError("Evidence directory symlink observation collision")
        observed["evidence_directory_symlinks"] = dict(sorted(directory_links.items()))
    for path in sorted(paths):
        name = path.relative_to(directory).as_posix()
        meta = evidence_file_metadata(directory, name)
        if name.startswith("source-evidence/"):
            meta["executable"] = bool(path.stat().st_mode & 0o111)
        validate_files(directory, {name: meta})
        if name in files:
            # Preserve extra attribution metadata, but never a stale digest.
            if any(files[name].get(k) != v for k, v in meta.items()):
                raise ValueError("CER evidence content collision: " + name)
        else:
            files[name] = meta
    record["files"] = files
    try:
        collected = collect_v1(directory, record)
        observed = copy.deepcopy(record.get("observed", {}))
        new_files = copy.deepcopy(files)
        validate_files(directory, collected["files"])
        merge_additive(observed, collected["observed"])
        merge_file_metadata(new_files, collected["files"])
        record["observed"], record["files"] = observed, new_files
        record["collection"] = collected["collection"]
    except Exception as exc:
        record["collection"] = {"schema_version": 1, "status": "partial", "non_fatal": True,
            "capture_phase": "post-execution-finalization", "collectors": [],
            "finalization_errors": [type(exc).__name__ + ": " + str(exc)]}
    _validate_before_seal(directory, record, record["files"])
    if before_seal is not None:
        # Release only after the retained copy has passed verification. The
        # final record must still describe the bytes present after release.
        before_seal()
        _validate_before_seal(directory, record, record["files"])
    require_open(directory)
    record["record_sha256"] = identity(record)
    atomic_json(directory / "cer.json", record)


def _validate_before_seal(directory, record, files):
    """Never seal stale evidence. Preserve app verdict in a separate failure record.

    Keep existing strict behavior (raise, no final cer.json), but do not lose
    the already observed application result when integrity validation fails.
    """
    from .evidence import validate_files, validate_directory_symlinks, validate_references
    from .collectors.publication import FAILURE_RECORD
    try:
        validate_files(directory, files)
        validate_directory_symlinks(directory, record.get("observed", {}))
        validate_references(record.get("evidence_references", []), record.get("attempt_id"), files)
    except Exception as exc:
        failure = {"schema_version": 1, "kind": "benchpark-evidence-integrity-failure",
            "attempt_id": record["attempt_id"], "condition_id": record["condition_id"],
            "application_status": record.get("status"), "application_result": record.get("result", {}),
            "evidence_integrity": "FAILED", "cer_sealed": False,
            "detected_at": now(), "error_type": type(exc).__name__, "error": str(exc)}
        failure["record_sha256"] = identity(failure)
        path = Path(directory) / FAILURE_RECORD
        if not path.exists() and not path.is_symlink():
            atomic_json(path, failure)
        raise
