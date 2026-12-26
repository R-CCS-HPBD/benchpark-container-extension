# SPDX-License-Identifier: Apache-2.0
"""Plain-data snapshots and collision-safe file publication."""
import hashlib
import json
import os
from pathlib import Path
import re
import stat
import tempfile
from benchpark_integration.api import ExtensionError, digest, plain
STATE_DIR = ".benchpark-extensions"
SNAPSHOT = "system.extensions.json"
NAME = re.compile(r"^[A-Za-z][A-Za-z0-9_-]*$")

def file_hash(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

def relative_path(value):
    if not isinstance(value, (str, Path)):
        raise ExtensionError("Expected relative resource path")
    p = Path(value)
    if p.is_absolute() or not p.parts or any(x in ("..", ".") for x in p.parts):
        raise ExtensionError("Unsafe relative resource path: " + str(value))
    if any("\x00" in part for part in p.parts):
        raise ExtensionError("NUL in resource path")
    return p

def contained(root, relative):
    root = Path(root).resolve()
    path = root / relative_path(relative)
    if root not in path.resolve().parents:
        raise ExtensionError("Resource escapes its root: " + str(path))
    return path

def write_new_json(path, data):
    """Publish a complete new file, atomically and without replacing any file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp = tempfile.mkstemp(prefix=".write-", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(plain(data), f, sort_keys=True, indent=2, allow_nan=False)
            f.write("\n"); f.flush(); os.fsync(f.fileno())
        os.link(temp, path)  # Fails even when an existing symlink is dangling.
    finally:
        os.unlink(temp)

def present(path):
    """Missing means absent. Broken links and unreadable paths are not absent."""
    try:
        path.lstat()
    except FileNotFoundError:
        return False
    except OSError as exc:
        raise ExtensionError("Cannot inspect " + str(path)) from exc
    return True


def _unique(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Duplicate JSON field")
    return result


def read_object(path, label):
    try:
        if not stat.S_ISREG(path.lstat().st_mode):
            raise ValueError("expected a regular file")
        value = plain(json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_unique))
        if not isinstance(value, dict):
            raise ValueError("expected an object")
        return value
    except (ValueError, OSError, RecursionError) as exc:
        raise ExtensionError(f"Invalid {label} at {path}: {exc}") from exc


def _settings(data):
    if not isinstance(data, dict) or not all(NAME.fullmatch(n) for n in data):
        raise ExtensionError("System snapshot extension_settings must be a namespaced mapping")
    return data


def save_system_snapshot(settings, dest):
    if settings is None:
        return
    data = _settings(plain(settings))
    if not data:
        return
    body = {"schema_version": 1, "settings": data}
    write_new_json(Path(dest) / SNAPSHOT, dict(body, sha256=digest(body)))


def read_system_snapshot(dest):
    path = Path(dest) / SNAPSHOT
    if not present(path):
        return {}
    data = read_object(path, "System snapshot")
    checksum = data.pop("sha256", None)
    if (set(data) != {"schema_version", "settings"} or type(data["schema_version"]) is not int
            or data["schema_version"] != 1 or digest(data) != checksum):
        raise ExtensionError("System snapshot checksum/schema mismatch: " + str(path))
    return _settings(data["settings"])


def unique_yaml(text, label):
    """Read declarations once, without implicitly replacing earlier keys."""
    import yaml
    class UniqueLoader(yaml.SafeLoader):
        pass
    def mapping(loader, node, deep=False):
        out = {}
        for key_node, value_node in node.value:
            key = loader.construct_object(key_node, deep=deep)
            if not isinstance(key, str) or key in out:
                raise ExtensionError("Duplicate/non-string key in " + label)
            out[key] = loader.construct_object(value_node, deep=deep)
        return out
    UniqueLoader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, mapping)
    try:
        return yaml.load(text, Loader=UniqueLoader)
    except (yaml.YAMLError, UnicodeError, RecursionError) as exc:
        raise ExtensionError("Invalid YAML in " + label) from exc
