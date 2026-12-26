# SPDX-License-Identifier: Apache-2.0
"""Explicit additive evidence registration. Trusted collectors cannot overwrite records."""
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
import copy
import os
import re
from ..util import ValidationError, json_bytes, sha256, strict_json
from .collectors.base import merge_additive, merge_file_metadata


@dataclass(frozen=True)
class EvidenceContribution:
    owner: str
    observed: dict = field(default_factory=dict)
    files: dict = field(default_factory=dict)
    scope: dict = field(default_factory=dict)
    captured_at: str = ""


def evidence_file_metadata(directory, name):
    """Return content digest and symlink provenance for an Attempt evidence path.

    External models/datasets are handled by Artifact Mapping, not arbitrary
    dereferencing by the CER inventory scanner.
    """
    root = Path(directory).resolve(strict=True)
    if not isinstance(name, str):
        raise ValidationError("Evidence path must be a string")
    rel = PurePosixPath(name)
    reserved = ("cer.json", "started.json", "scratch", ".cer-internal",
                "evidence-integrity-failure.json")
    if (rel.is_absolute() or not rel.parts
            or any(x in ("..", ".", "") for x in name.split("/"))
            or "\\" in name or "\x00" in name or rel.parts[0] in reserved):
        raise ValidationError("Unsafe/reserved evidence path: " + name)
    path = root.joinpath(*rel.parts)
    try:
        resolved = path.resolve(strict=True)
    except (OSError, RuntimeError) as exc:
        raise ValidationError("Unresolvable evidence reference: " + name) from exc
    if not resolved.is_relative_to(root):
        raise ValidationError("Evidence reference escapes attempt: " + name)
    resolved_rel = resolved.relative_to(root)
    if resolved_rel.parts and resolved_rel.parts[0] in reserved:
        raise ValidationError("Evidence points to reserved attempt data: " + name)
    if not resolved.is_file():
        raise ValidationError("Missing or nonregular evidence: " + name)
    hops = {}
    for n in range(1, len(rel.parts) + 1):
        prefix = root.joinpath(*rel.parts[:n])
        if prefix.is_symlink():
            hops[PurePosixPath(*rel.parts[:n]).as_posix()] = os.readlink(prefix)
    meta = {"sha256": sha256(resolved), "bytes": resolved.stat().st_size}
    if hops:
        meta.update(kind="symlink", symlink_hops=dict(sorted(hops.items())),
                    resolved_path=resolved_rel.as_posix())
    return meta



def validate_directory_symlinks(directory, observed):
    """Verify directory-link observations in a CER without dereferencing outside Attempt."""
    if not isinstance(observed, dict):
        raise ValidationError("Invalid CER observations")
    if "evidence_directory_symlinks" not in observed:
        return 0  # Old CERs do not have this optional observation.
    links = observed["evidence_directory_symlinks"]
    if not isinstance(links, dict):
        raise ValidationError("Invalid CER directory symlink records")
    root = Path(directory).resolve(strict=True)
    reserved = {"cer.json", "started.json", "scratch", ".cer-internal",
                "evidence-integrity-failure.json"}
    for name, meta in links.items():
        if not isinstance(name, str):
            raise ValidationError("Invalid CER directory symlink path")
        rel = PurePosixPath(name)
        if (rel.is_absolute() or not rel.parts
                or any(part in ("", ".", "..") for part in name.split("/"))
                or "\\" in name or "\x00" in name or rel.parts[0] in reserved):
            raise ValidationError("Unsafe CER directory symlink path: " + name)
        if (not isinstance(meta, dict)
                or set(meta) != {"link_target", "resolved_path"}
                or not all(isinstance(v, str) for v in meta.values())):
            raise ValidationError("Invalid CER directory symlink metadata: " + name)
        path = root.joinpath(*rel.parts)
        if not path.is_symlink():
            raise ValidationError("CER directory symlink missing: " + name)
        if os.readlink(path) != meta["link_target"]:
            raise ValidationError("CER directory symlink target mismatch: " + name)
        try:
            resolved = path.resolve(strict=True)
        except (OSError, RuntimeError) as exc:
            raise ValidationError("CER directory symlink unresolvable: " + name) from exc
        if not resolved.is_relative_to(root):
            raise ValidationError("CER directory symlink escapes attempt: " + name)
        rel_target = resolved.relative_to(root)
        if (not resolved.is_dir() or not rel_target.parts
                or rel_target.parts[0] in reserved
                or rel_target.as_posix() != meta["resolved_path"]):
            raise ValidationError("CER directory symlink resolved path mismatch: " + name)
    return len(links)

def validate_files(directory, files):
    if not isinstance(files, dict):
        raise ValidationError("Evidence files must be a mapping")
    for name, meta in files.items():
        expected = evidence_file_metadata(directory, name)
        if (not isinstance(meta, dict) or not re.fullmatch(r"[0-9a-f]{64}", str(meta.get("sha256", "")))
                or type(meta.get("bytes")) is not int or meta["bytes"] != expected["bytes"]
                or meta["sha256"] != expected["sha256"]):
            raise ValidationError("Evidence content mismatch: " + name)
        if "executable" in meta:
            actual = bool((Path(directory) / name).stat().st_mode & 0o111)
            if type(meta["executable"]) is not bool or meta["executable"] != actual:
                raise ValidationError("CER recorded executable mode mismatch: " + name)
        for key in ("kind", "symlink_hops", "resolved_path"):
            if (key in meta) != (key in expected) or meta.get(key) != expected.get(key):
                raise ValidationError("Evidence link mismatch: " + name)
    return files


def validate_references(references, attempt_id, files):
    """Every declared evidence contribution belongs to this attempt and inventory."""
    if not isinstance(references, list):
        raise ValidationError("Invalid CER evidence references")
    for ref in references:
        if (not isinstance(ref, dict) or not isinstance(ref.get("owner"), str)
                or not re.fullmatch(r"[A-Za-z0-9_.-]+", ref["owner"])
                or not isinstance(ref.get("scope"), dict)
                or ("attempt_id" in ref["scope"] and ref["scope"]["attempt_id"] != attempt_id)
                or not isinstance(ref.get("captured_at"), str)
                or not isinstance(ref.get("files"), list)
                or not all(isinstance(name, str) and name in files for name in ref["files"])
                or len(set(ref["files"])) != len(ref["files"])):
            raise ValidationError("Invalid CER evidence reference or attempt")


def register_evidence(directory, record, contribution):
    """Validate the entire contribution before committing anything to the CER.

    Call before finish_run. Final records are never reopened. Files must already
    exist below this attempt; references outside it belong in group Evidence.
    """
    from .collectors.publication import require_open
    require_open(directory)
    if (not isinstance(contribution, EvidenceContribution)
            or not isinstance(contribution.files, dict) or not isinstance(contribution.observed, dict)):
        raise ValidationError("Invalid evidence contribution")
    try:
        raw = json_bytes(vars(contribution))
        if strict_json(raw) != vars(contribution):
            raise ValueError("Lossy JSON conversion")
    except (TypeError, ValueError, RecursionError) as exc:
        raise ValidationError("Invalid evidence contribution JSON") from exc
    # Existing contributors may register SHA256/size without link annotations.
    # Preserve their expectations, but capture the link provenance before sealing.
    contributed_files = copy.deepcopy(contribution.files)
    for name, meta in contributed_files.items():
        expected = evidence_file_metadata(directory, name)
        if not isinstance(meta, dict):
            raise ValidationError("Evidence file metadata must be a mapping: " + name)
        for key in ("kind", "symlink_hops", "resolved_path"):
            if key in expected:
                meta.setdefault(key, expected[key])
    validate_files(directory, contributed_files)
    observed = copy.deepcopy(record.get("observed", {}))
    files = copy.deepcopy(record.get("files", {}))
    merge_additive(observed, contribution.observed)
    merge_file_metadata(files, contributed_files)
    reference = {"owner": contribution.owner, "scope": copy.deepcopy(contribution.scope),
                 "captured_at": contribution.captured_at, "files": sorted(contributed_files)}
    references = record.get("evidence_references", [])
    attempt_id = record.get("attempt_id")
    validate_references(references, attempt_id, record.get("files", {}))
    validate_references([reference], attempt_id, contributed_files)
    if not any(json_bytes(reference) == json_bytes(item) for item in references):
        references = [*references, reference]
    record.update(observed=observed, files=files, evidence_references=references)
