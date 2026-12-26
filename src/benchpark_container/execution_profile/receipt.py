# SPDX-License-Identifier: Apache-2.0
"""Verify a prepared profile in the worker without the command executor."""
from __future__ import annotations

import os
from pathlib import Path

from .common import absolute, check_digest, check_seal, identity, need, sha_file, strict
from .model import validate_profile
from . import model


def verify_fingerprints(entries: list[dict]) -> None:
    for item in entries:
        path = Path(item["path"])
        need(str(path.resolve()) == item["realpath"], "Dependency link target changed: " + item["id"])
        need(sha_file(path) == item["sha256"], "Prepared dependency changed: " + item["id"])
        need(type(item["bytes"]) is int and item["bytes"] == path.stat().st_size,
             "Dependency byte count changed: " + item["id"])
        need(not path.stat().st_mode & 0o022, "Prepared dependency became writable to others")
        if item["executable"]:
            need(os.access(path, os.X_OK), "Prepared executable not executable")


def verify_receipt(receipt: dict, profile: dict, policy: dict) -> dict:
    validate_profile(profile, policy)
    body = check_seal(receipt)
    strict(body, {"schema_version", "status", "profile_sha256", "policy_sha256", "host",
                  "inputs", "outputs", "preparation_logs", "observation_scope",
                  "mpi_compatibility", "provenance_strength"}, "preparation receipt")
    need(type(body["schema_version"]) is int and body["schema_version"] == 1 and
         body["status"] == "PREPARED", "Receipt is not prepared")
    need(body["mpi_compatibility"] == "NOT_TESTED" and
         body["provenance_strength"] == "unsigned-content-integrity" and
         body["observation_scope"] == "declared-files-only; not all runtime dlopen dependencies",
         "Unsupported preparation claims")
    # Private command logs need not be mounted on workers. Check their references only.
    logs = body["preparation_logs"]
    need(type(logs) is list and len(logs) == len(profile["preparation"]["commands"]),
         "Preparation log count differs")
    for log in logs:
        strict(log, {"path", "sha256", "exit_code"}, "preparation log")
        absolute(log["path"])
        check_digest(log["sha256"], "Preparation log")
        need(type(log["exit_code"]) is int and log["exit_code"] == 0, "Preparation log exit code")
    need(body.get("profile_sha256") == identity(profile), "Receipt profile mismatch")
    need(body.get("policy_sha256") == identity(policy), "Receipt site policy mismatch")
    need(body.get("host") == model.host_fingerprint(), "Receipt host changed")
    expected_inputs = profile["preparation"]["inputs"]
    expected_outputs = profile["preparation"]["outputs"]
    for key, expected in (("inputs", expected_inputs), ("outputs", expected_outputs)):
        entries = body.get(key)
        need(type(entries) is list and len(entries) == len(expected), "Receipt file set changed")
        for entry in entries:
            strict(entry, {"id", "path", "realpath", "sha256", "bytes", "executable"}, "dependency")
            need(type(entry["id"]) is str, "Receipt file ID must be a string")
        by_id = {e["id"]: e for e in entries}
        need(len(by_id) == len(entries) and set(by_id) == {e["id"] for e in expected}, "Receipt file IDs differ")
        for original in expected:
            e = by_id[original["id"]]
            need(e["path"] == original["path"] and e["executable"] is original["executable"], "Receipt file contract differs")
            if original["sha256"] is not None:
                need(e["sha256"] == original["sha256"], "Receipt changed pinned digest")
        verify_fingerprints(entries)
    return receipt
