# SPDX-License-Identifier: Apache-2.0
"""Read the fixed experiment input set. Never traverse runtime or cache trees."""
from pathlib import Path
import re
import stat

from benchpark_integration.api import API_VERSION, ExtensionError, digest
from .io import NAME, STATE_DIR, file_hash, present, read_object, relative_path


def _names(values, label):
    if (not isinstance(values, list) or not all(isinstance(v, str) for v in values)
            or len(values) != len(set(values))):
        raise ExtensionError("Invalid manifest " + label)
    return set(values)


def _file_index(entries):
    if not isinstance(entries, list):
        raise ExtensionError("Invalid manifest files")
    result = {}
    for item in entries:
        if (not isinstance(item, dict) or set(item) != {"path", "sha256"}
                or not isinstance(item["path"], str) or not isinstance(item["sha256"], str)
                or not re.fullmatch("[0-9a-f]{64}", item["sha256"])):
            raise ExtensionError("Invalid manifest file entry")
        name = item["path"]
        if str(relative_path(name)) != name or name == "manifest.json":
            raise ExtensionError("Expected canonical input path: " + name)
        if name in result:
            raise ExtensionError("Duplicate manifest input: " + name)
        result[name] = item["sha256"]
    return result


def _check_files(state, index):
    # Only enumerate ancestors named in the index. An extra directory is an
    # error in its own right, never a reason to inspect its contents.
    dirs = {state / parent for name in index for parent in Path(name).parents}
    declared = {state / name for name in index} | {state / "manifest.json"}
    for folder in sorted(dirs | {state}):
        if not stat.S_ISDIR(folder.lstat().st_mode):
            raise ExtensionError("Expected fixed input directory: " + str(folder))
        for entry in folder.iterdir():
            if entry not in dirs and entry not in declared:
                raise ExtensionError("Unlisted frozen input: " + str(entry))
    for name, expected in index.items():
        path = state / name
        if not stat.S_ISREG(path.lstat().st_mode) or file_hash(path) != expected:
            raise ExtensionError("Fixed input changed or missing: " + str(path))


def _check_bindings(state, data, index):
    owners = _names(data.get("owners"), "owners")
    payloads = data.get("payload_sha256")
    if (not owners or not all(NAME.fullmatch(n) for n in owners)
            or not isinstance(payloads, dict) or set(payloads) != owners):
        raise ExtensionError("Invalid manifest owner binding")
    if {n for n in index if n.startswith("plans/")} != {f"plans/{o}.json" for o in owners}:
        raise ExtensionError("Manifest plan set does not match owners")
    for owner in owners:
        plan = read_object(state / "plans" / (owner + ".json"), "plan")
        if digest(plan) != payloads[owner]:
            raise ExtensionError("Inconsistent plan payload: " + owner)
    if index.get("experiment-config/ramble.yaml") != data["config_sha256"]:
        raise ExtensionError("Frozen ramble.yaml differs from initialized configuration")
    system = _names(data.get("system_files"), "System files")
    if system != {n.split("/", 1)[1] for n in index if n.startswith("system-config/")}:
        raise ExtensionError("Inconsistent manifest System files")
    for key in ("modifier_repositories", "application_repositories"):
        for name in _names(data.get(key, []), "repository paths"):
            if (str(relative_path(name)) != name or
                    not any(n.startswith("resources/" + name + "/") for n in index)):
                raise ExtensionError("Unbound repository: " + name)


def verify_manifest(source):
    """Return None only for a native experiment. Older snapshots are read-only."""
    root = Path(source)
    state = root / STATE_DIR
    if not present(state):
        return None
    try:
        if not stat.S_ISDIR(state.lstat().st_mode):
            raise ExtensionError("Expected manifest directory: " + str(state))
        data = read_object(state / "manifest.json", "extension manifest")
        version = data.get("schema_version")
        if (type(version) is not int or version not in (1, 2, 3)
                or data.get("overwrite_policy") != "fail"):
            raise ExtensionError("Unknown extension manifest schema/policy")
        index = _file_index(data.get("files"))
        _check_files(state, index)
        config = root / "ramble.yaml"
        if not stat.S_ISREG(config.lstat().st_mode) or file_hash(config) != data.get("config_sha256"):
            raise ExtensionError("Initialized ramble.yaml changed; create a new experiment")
        if version == 3:
            if type(data.get("api_version")) is not int or data["api_version"] != API_VERSION:
                raise ExtensionError("Unknown extension manifest API")
            if "modifier_repositories" not in data:
                raise ExtensionError("Missing modifier repository list in manifest")
            _check_bindings(state, data, index)
        return data
    except OSError as exc:
        raise ExtensionError("Fixed input changed or missing in manifest: " + str(state)) from exc
