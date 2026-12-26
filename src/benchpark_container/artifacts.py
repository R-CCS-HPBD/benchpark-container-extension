# SPDX-License-Identifier: Apache-2.0
"""Materialize per-attempt mounts; do not download models implicitly."""
import hashlib
import itertools
import re
import os
from pathlib import Path
from .util import ValidationError, inside, sha256, identity, expand, strict_json
from .contracts import validate_targets


def _tree_paths(root, *, skip=()):
    """Enumerate without following directory links or ignoring unreadable subtrees."""
    root = Path(root)
    pending = [root]
    try:
        while pending:
            with os.scandir(pending.pop()) as entries:
                for entry in entries:
                    path = Path(entry.path)
                    if entry.is_dir(follow_symlinks=False) and not (path.parent == root and entry.name in skip):
                        pending.append(path)
                    yield path
    except OSError as error:
        raise ValidationError("Cannot scan artifact tree: " + str(root)) from error


def owned_tree_paths(root):
    """Check the whole private tree before changing any inode permissions."""
    if Path(root).is_symlink() or not Path(root).is_dir():
        raise ValidationError("Missing or linked private tree")
    paths = sorted(_tree_paths(root), reverse=True)
    shared = {}
    for path in paths:
        if path.is_symlink() or path.is_dir():
            continue
        if not path.is_file():
            raise ValidationError("Special file in private tree: " + str(path))
        st = path.lstat()
        if st.st_nlink > 1:
            key = (st.st_dev, st.st_ino)
            shared[key] = shared.get(key, st.st_nlink) - 1
    if any(shared.values()):
        raise ValidationError("External hard link in private tree")
    return paths


def verify_tree_links(source):
    source = source.resolve()
    for p in _tree_paths(source):
        if p.is_symlink():
            actual = p.resolve(strict=True)
            if actual != source and source not in actual.parents:
                raise ValidationError("Symlink outside mounted artifact: %s; mount the enclosing snapshot/cache instead" % p)



def _tree_rows(root, *, hash_file=None, paths=None):
    """Content identity including symlink targets; never silently follow outside links."""
    root = Path(root)
    hash_file = sha256 if hash_file is None else hash_file
    rows = []
    for p in sorted(_tree_paths(root) if paths is None else paths):
        name = str(p.relative_to(root))
        if p.is_symlink():
            rows.append({"path": name, "symlink": os.readlink(p)})
        elif p.is_file():
            rows.append({"path": name, "sha256": hash_file(p), "executable": bool(p.stat().st_mode & 0o111)})
        elif p.is_dir():
            rows.append({"path": name, "directory": True})
        else:
            raise ValidationError("Unrecordable special file in artifact: " + str(p))
    return rows


def _tree_identity_from_rows(rows):
    return {"files": sum("sha256" in row for row in rows), "entries": len(rows), "sha256": identity(rows)}


def tree_identity(root):
    return _tree_identity_from_rows(_tree_rows(root))


def tree_identity_with_inventory(root):
    """Retain existing content-scan evidence for per-entry comparison."""
    rows = _tree_rows(root)
    return _tree_identity_from_rows(rows), {
        row["path"]: {k: v for k, v in row.items() if k != "path"}
        for row in rows
    }


def content_identity(path):
    path = Path(path)
    if path.is_file():
        return {"kind": "file", "sha256": sha256(path)}
    if path.is_dir():
        verify_tree_links(path)
        return dict(tree_identity(path), kind="directory")
    raise ValidationError("Input must be a regular file or directory: " + str(path))


def pin_external_artifacts(artifacts, variants):
    """Pin source-visible candidates before init completes, without downloading.

    Missing Cartesian candidates may be invalid zip pairings. Each *actual*
    concrete path must still have an init-time identity or execution fails.
    """
    output = []
    for artifact in artifacts:
        a = dict(artifact)
        if a.get("location") == "external":
            names = sorted(set(re.findall(r"\{([A-Za-z_]\w*)\}", a["path"])))
            choices = []
            for name in names:
                if name not in variants:
                    raise ValidationError("No candidates for artifact variable: " + name)
                choices.append(variants[name])
            if any(len(values) == 0 for values in choices):
                raise ValidationError("Empty artifact candidates")
            count = 1
            for values in choices:
                count *= len(values)
            if count > 100000:
                raise ValidationError("Too many artifact candidates; use paired explicit paths")
            pins = {}
            for values in itertools.product(*choices):
                relative = expand(a["path"], dict(zip(names, values)))
                path = inside(a["host_root"], relative)
                if path.exists():
                    pins[relative] = content_identity(path)
            if not pins:
                raise ValidationError("No source-visible fixed artifact: " + a["name"])
            a["pinned_inputs"] = pins
        output.append(a)
    return output

def observe_regular_content(source):
    """Derive identity and file evidence from one content scan."""
    import stat
    source = Path(source)
    files = {}
    fingerprints = {}

    def signature(st):
        return (st.st_dev, st.st_ino, st.st_mode, st.st_size,
                st.st_mtime_ns, st.st_ctime_ns)

    def observed_hash(path):
        before = path.stat()
        if path.is_symlink() or not stat.S_ISREG(before.st_mode):
            raise ValidationError("Non-regular acquired input: " + str(path))
        digest = sha256(path)
        after = path.stat()
        if signature(before) != signature(after) or path.is_symlink():
            raise ValidationError("Input changed during verification: " + str(path))
        rel = path.relative_to(source).as_posix()
        files[rel] = {"size": before.st_size, "sha256": digest}
        fingerprints[rel] = list(signature(before))
        return digest

    if source.is_symlink():
        raise ValidationError("Symlink in acquired input: " + str(source))
    if source.is_file():
        digest = observed_hash(source)
        return {"kind": "file", "sha256": digest}, dict(files["."], kind="file"), fingerprints
    if source.is_dir():
        verify_tree_links(source)
        rows = _tree_rows(source, hash_file=observed_hash)
        if any("symlink" in row for row in rows):
            raise ValidationError("Symlink in acquired resource")
        actual = dict(_tree_identity_from_rows(rows), kind="directory")
        return actual, {"kind": "directory", "files": files}, fingerprints
    raise ValidationError("Invalid acquired input: " + str(source))


def _manifest_evidence(source, artifact, inventory):
    try:
        manifest = inside(source, artifact["manifest"], must_exist=True)
        path = manifest.resolve().relative_to(source.resolve()).as_posix()
        expected = inventory.get(path, {}).get("sha256")
        if not expected or artifact.get("manifest_sha256", expected) != expected:
            raise ValidationError("Pinned manifest changed")
        raw = manifest.read_bytes()
        if hashlib.sha256(raw).hexdigest() != expected:
            raise ValidationError("Artifact manifest changed during verification")
        data = strict_json(raw.decode("utf-8"))
        files = data.get("files") if isinstance(data, dict) else None
        if not isinstance(files, list) or not files:
            raise ValidationError("Artifact manifest needs a nonempty list of files")
        seen = set()
        for entry in files:
            path = inside(source, entry["path"], must_exist=True)
            relative = path.resolve().relative_to(source.resolve()).as_posix()
            actual = inventory.get(relative, {}).get("sha256")
            if not actual or actual != entry["sha256"] or relative in seen:
                raise ValidationError("Artifact manifest mismatch: " + str(path))
            seen.add(relative)
    except ValidationError:
        raise
    except (KeyError, TypeError, ValueError, OSError) as error:
        raise ValidationError("Invalid artifact manifest") from error
    return dict(observed_manifest_sha256=expected, verification="listed-files-sha256",
                unlisted_files="not-verified")


def _materialize_input(a, resources, observations):
    if a.get("readonly") is not True:
        raise ValidationError("Input must be read-only")
    inventory = None
    if a.get("location") == "resource":
        source = inside(resources, a["resource"], must_exist=True)
        if source.is_symlink() or not source.is_file() or not a.get("sha256"):
            raise ValidationError("Fixed resource must be a regular file with a checksum")
        actual = {"kind": "file", "sha256": sha256(source)}
    elif a.get("location") == "external":
        pins = a.get("pinned_inputs")
        expected = pins.get(a["path"]) if isinstance(pins, dict) else None
        if not isinstance(expected, dict):
            raise ValidationError("Fixed external input not pinned at init: " + a["name"])
        source = inside(a["host_root"], a["path"], must_exist=True)
        if a.get("acquire") and observations is not None:
            actual, content, fingerprints = observe_regular_content(source)
            inventory = content.get("files")
            observations[a["target"]] = {
                "name": a["name"], "identity": actual,
                "acquisition_sha256": identity(a["acquire"]),
                "content": content, "fingerprints": fingerprints}
        elif "manifest" in a and source.is_dir():
            verify_tree_links(source)
            tree, inventory = tree_identity_with_inventory(source)
            actual = dict(tree, kind="directory")
        else:
            actual = content_identity(source)
        if identity(expected) != identity(actual):
            raise ValidationError("Fixed external input changed/not pinned at init: " + a["name"])
    else:
        raise ValidationError("Unknown or unresolved artifact location")
    if a.get("sha256", actual["sha256"]) != actual["sha256"]:
        raise ValidationError("Input checksum mismatch: " + a["name"])
    if "manifest_sha256" in a and "manifest" not in a:
        raise ValidationError("Missing artifact manifest")
    if actual["kind"] == "file":
        if "manifest" in a:
            raise ValidationError("Artifact manifest requires a directory")
        return source, dict(observed_sha256=actual["sha256"], verification="sha256")
    observed = {k: v for k, v in actual.items() if k != "kind"}
    record = dict(observed_tree=observed, content_verified=True,
                  verification="tree-sha256", declared_revision_verified=False)
    if "manifest" in a:
        record.update(_manifest_evidence(source, a, inventory))
    return source, record


def materialize(artifacts, resources, attempt, shared_root=None, shared_names=(), verified_inputs=None):
    validate_targets(artifacts, concrete=True)
    if verified_inputs is not None and (
            not isinstance(verified_inputs, dict) or verified_inputs):
        raise ValidationError("Verification output must be an empty mapping")
    observations = {}
    mounts = []
    for a in artifacts:
        record = dict(a)
        if a.get("location") == "attempt":
            if a.get("readonly") is not False or a.get("kind") not in ("result", "log", "temporary", "cache"):
                raise ValidationError("Writable artifact requires an output declaration")
            shared = a['name'] in shared_names
            if shared and shared_root is None:
                raise ValidationError('Shared output requires an execution group')
            source = inside(shared_root if shared else attempt / "outputs", a["name"])
            source.mkdir(parents=True, exist_ok=shared)
            if source.is_symlink(): raise ValidationError('Writable output must not be a symlink')
            if shared:
                record['sharing_scope'] = 'group'
            record["verification"] = "writable-output"
        else:
            source, observed = _materialize_input(a, resources, observations if verified_inputs is not None else None)
            record.update(observed)
        if any(x in str(source) for x in ":,\n\r\x00"):
            raise ValidationError("Apptainer bind cannot encode this host path: " + str(source))
        record["resolved_source"] = str(source.resolve())
        mounts.append(record)
    if verified_inputs is not None:
        verified_inputs.update(observations)
    return mounts
