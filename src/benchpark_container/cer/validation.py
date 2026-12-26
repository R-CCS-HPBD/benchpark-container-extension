# SPDX-License-Identifier: Apache-2.0
"""Shared verification for the CER CLI and the staged analysis modifier."""
from pathlib import Path

from ..util import DuplicateJSONKey, ValidationError, identity, strict_json
from .outcome import validate_outcome


def decode_json(text):
    try:
        return strict_json(text)
    except DuplicateJSONKey as exc:
        raise ValidationError("Duplicate CER field") from exc
    except RecursionError as exc:
        raise ValidationError("CER JSON nesting limit exceeded") from exc


def validate_record(data):
    if not isinstance(data, dict) or type(data.get("schema_version")) is not int or data["schema_version"] != 2:
        raise ValidationError("Unknown CER schema")
    if data.get("schema") == "legacy":
        raise ValidationError("Conflicting CER schema labels")
    required = {"kind", "run_id", "attempt_id", "condition_id", "resolved", "observed", "result", "status"}
    if required - set(data) or data["kind"] != "benchpark-container-execution-record":
        raise ValidationError("Incomplete/unknown CER structure")
    if not all(isinstance(data[key], dict) for key in ("resolved", "observed", "result")):
        raise ValidationError("Invalid CER sections")
    if not all(isinstance(data[key], str) and data[key].strip()
               for key in ("run_id", "attempt_id", "condition_id")):
        raise ValidationError("Missing CER identity")
    if data["run_id"] != data["attempt_id"]:
        raise ValidationError("CER run and attempt identity mismatch")
    if data["status"] not in ("RUNNING", "COMPLETED", "FAILED", "TIMEOUT",
                              "INTERRUPTED", "EXECUTION_ERROR", "PREPARATION_FAILED"):
        raise ValidationError("Unknown CER status")
    resolved = data["resolved"]
    from ..planning import validate_plan_header
    validate_plan_header(resolved, archived=True)
    if not isinstance(resolved.get("base", {}), dict):
        raise ValidationError("Invalid CER base environment")
    # start_run copies these labels from the concrete plan. Earlier
    # records can omit optional resolved fields, but copies must agree.
    for label in ("condition_id", "ramble_experiment", "repeat_index"):
        if label in resolved and (type(resolved[label]) is not type(data.get(label))
                                  or resolved[label] != data.get(label)):
            raise ValidationError(f"Conflicting CER identity: {label}")
    reference = data["observed"].get("prepared_environment")
    if reference is not None and not isinstance(reference, dict):
        raise ValidationError("Invalid CER prepared environment")
    validate_outcome(data["status"], data["result"], data["observed"])
    if not isinstance(data.get("files", {}), dict):
        raise ValidationError("Invalid CER files")
    if "record_sha256" in data:
        body = dict(data); h = body.pop("record_sha256")
        if identity(body) != h:
            raise ValidationError("CER record checksum mismatch")
    elif data.get("status") not in ("RUNNING",):
        raise ValidationError("Unsealed final CER")
    from ..environment_snapshot import validate_environment_binding, validate_frozen_catalog
    validate_environment_binding(resolved.get("base", {}))
    validate_frozen_catalog(resolved)
    from ..setup_environment import verify_cer_prepared
    verify_cer_prepared(data)
    return data


def verify_recorded_files(record_path, data):
    """Verify bytes named by files[] inside a sealed schema-v2 CER attempt."""
    path=Path(record_path)
    if path.is_dir():
        path=path / ("cer.json" if (path / "cer.json").is_file() else "started.json")
    root=path.parent.resolve()
    # One validator for CER collection and verification: includes Symlink hops.
    from .evidence import validate_files, validate_directory_symlinks, validate_references
    files = data.get("files", {})
    validate_files(root, files)
    validate_directory_symlinks(root, data.get("observed", {}))
    validate_references(data.get("evidence_references", []), data.get("attempt_id"), files)
    if data.get("observed", {}).get("prepared_environment") is not None:
        from ..setup_environment import verify_retained_prepared
        verify_retained_prepared(root, data)
    return len(files)


def validate_final(path, record):
    """Do not treat an inspectable record as verified final evidence."""
    if record.get("schema") == "legacy":
        return None, None
    if record["status"] == "RUNNING":
        raise ValidationError("Incomplete attempt. Use cer show to inspect it.")
    if "files" not in record:
        raise ValidationError("Missing final CER evidence inventory")
    if record["status"] == "COMPLETED":
        if "exit_code" not in record["result"]:
            raise ValidationError("Missing successful process outcome")
        if not record["files"]:
            raise ValidationError("Completed CER has no recorded evidence")
    checked = verify_recorded_files(path, record)
    from ..profiler_interop import verify_report_permission
    target = Path(path).resolve()
    return checked, verify_report_permission(target if target.is_dir() else target.parent, record)
