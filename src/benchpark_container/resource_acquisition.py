# SPDX-License-Identifier: Apache-2.0
"""Setup-only acquisition of declared immutable input files.

The portable runtime verifies these bytes; it never downloads them. No dataset
names, ML libraries, credentials, archive extractors or site paths live here.
"""
import contextlib
import fcntl
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import stat
import tempfile
import time
import urllib.parse
import urllib.error
from http.client import HTTPException
import urllib.request

from .artifacts import content_identity
from .util import ValidationError, atomic_json, check_no_secrets, identity, inside, sha256, strict, validate_https

SHA = re.compile(r"[0-9a-f]{64}\Z")
COMMIT = re.compile(r"(?:[0-9a-f]{40}|[0-9a-f]{64})\Z")


def valid_hash(value):
    if not isinstance(value, str) or not SHA.fullmatch(value):
        raise ValidationError("Resource sha256 must be 64 lowercase hex characters")
    return value


def _relative(value):
    if (not isinstance(value, str) or not value or value in (".", "..")
            or PurePosixPath(value).is_absolute() or ".." in PurePosixPath(value).parts
            or "\\" in value or any(c in value for c in "\x00\r\n")
            or str(PurePosixPath(value)) != value):
        raise ValidationError("Unsafe resource filename: " + repr(value))
    return value


def validate_source(source):
    """Pure declaration validation. A HF snapshot has an explicit file closure.

    The files list deliberately excludes arbitrary snapshot discovery and remote
    code execution. Its SHA256s verify the bytes, not merely a claimed revision.
    """
    if not isinstance(source, dict):
        raise ValidationError("acquire must be an object")
    check_no_secrets(source)
    kind = source.get("type")
    if kind == "https":
        strict(source, ("type", "url", "sha256"), "HTTPS resource", ("type", "url", "sha256"))
        validate_https(source["url"]); valid_hash(source["sha256"])
    elif kind == "huggingface":
        strict(source, ("type", "repository", "revision", "files", "authentication"), "HF resource",
               ("type", "repository", "revision", "files"))
        # This is a non-secret policy selector. Credential bytes are only read
        # from the host's process environment during Setup; never from a plan.
        if source.get("authentication", "none") not in ("none", "hf-token-env"):
            raise ValidationError("Unknown Hugging Face authentication policy")
        repo, rev, files = source["repository"], source["revision"], source["files"]
        if (not isinstance(repo, str) or not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", repo)
                or set(repo.split("/")) & {".", ".."}):
            raise ValidationError("HF repository must be owner/name")
        if not isinstance(rev, str) or not COMMIT.fullmatch(rev):
            raise ValidationError("HF revision must be a full immutable commit")
        if not isinstance(files, dict) or not files:
            raise ValidationError("HF acquisition requires the explicit filename -> SHA256 closure")
        for name, checksum in files.items():
            _relative(name)
            valid_hash(checksum)
            if any(parent.as_posix() in files for parent in PurePosixPath(name).parents):
                raise ValidationError("Resource filename conflicts with a directory")
    else:
        raise ValidationError("Unsupported acquisition source type: " + str(kind))
    return source


def _validate_timeout(timeout):
    if type(timeout) not in (int, float) or not 0 < timeout <= 7 * 86400:
        raise ValidationError("Invalid acquisition policy timeout")


@contextlib.contextmanager
def resource_lock(path, timeout):
    _validate_timeout(timeout)
    path = Path(path)
    if path.parent.is_symlink() or path.is_symlink():
        raise ValidationError("Lock must not be a symlink")
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and not path.is_file():
        raise ValidationError("Lock must be a regular file")
    fd = os.open(path, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW | os.O_NONBLOCK, 0o600)
    with os.fdopen(fd, "r+b") as f:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise ValidationError("Lock must be a regular file")
        deadline = time.monotonic() + timeout
        while True:
            try:
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if time.monotonic() >= deadline:
                    raise ValidationError("Timed out waiting for resource lock: " + str(path))
                time.sleep(0.05)
        try:
            yield
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)


class _HTTPSRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        # A signed CDN URL is transient. It never becomes a cache key or a
        # diagnostic, and may include an expiring signature or security token.
        after = validate_https(newurl, transient=True)
        # HF serves gated snapshots through a signed CDN redirect. urllib's
        # default handler forwards caller-supplied Authorization to the CDN.
        # Keep the token ONLY on the original Hugging Face HTTPS origin.
        before = urllib.parse.urlsplit(req.full_url)
        redirected = super().redirect_request(req, fp, code, msg, headers, newurl)
        if redirected is None:
            return None
        if (before.scheme, before.hostname, before.port or 443) != (after.scheme, after.hostname, after.port or 443):
            for name, _ in redirected.header_items():
                if name.lower() in ("authorization", "proxy-authorization", "cookie"):
                    redirected.remove_header(name)
        return redirected


def download(url, destination, expected, timeout, *, auth_token=None):
    """Stream to a private temporary file; auth never reaches a cross-origin CDN."""
    origin = validate_https(url)
    valid_hash(expected)
    _validate_timeout(timeout)
    headers = {"User-Agent": "benchpark-resource/1"}
    if auth_token is not None:
        if origin.hostname != "huggingface.co" or origin.port not in (None, 443):
            raise ValidationError("HF bearer auth only permitted for huggingface.co")
        if (not isinstance(auth_token, str) or not auth_token or
                any(c.isspace() or ord(c) < 33 or ord(c) > 126 for c in auth_token)):
            raise ValidationError("Invalid HF_TOKEN environment value")
        headers["Authorization"] = "Bearer " + auth_token
    request = urllib.request.Request(url, headers=headers)
    deadline = time.monotonic() + timeout
    opener = urllib.request.build_opener(_HTTPSRedirect())
    try:
        response = opener.open(request, timeout=min(timeout, 60))
    except urllib.error.HTTPError as exc:
        raise ValidationError("Resource transport failed: HTTP " + str(exc.code)) from None
    except (OSError, HTTPException, ValueError):
        raise ValidationError("Resource transport failed") from None
    with response, Path(destination).open("xb") as out:
        while True:
            if time.monotonic() > deadline:
                raise ValidationError("Resource download timed out")
            try:
                block = response.read(1024 * 1024)
            except (OSError, HTTPException):
                raise ValidationError("Resource transport interrupted") from None
            if not block:
                break
            out.write(block)
        out.flush(); os.fsync(out.fileno())
    if sha256(destination) != expected:
        raise ValidationError("Downloaded resource checksum mismatch: " + url)


def _expected_files(source):
    if source["type"] == "https":
        return {"payload": source["sha256"]}
    return source["files"]


def _verify(directory, source, *, return_identity=False):
    directory = Path(directory)
    if directory.is_symlink() or not directory.is_dir():
        raise ValidationError("Resource cache is not a regular directory")
    expected = _expected_files(source)
    from .artifacts import _tree_paths, _tree_rows, _tree_identity_from_rows
    directories = {str(p) for name in expected for p in PurePosixPath(name).parents if str(p) != "."}
    files = set()
    paths = []
    for path in _tree_paths(directory):
        name = path.relative_to(directory).as_posix()
        if path.is_symlink():
            raise ValidationError("Symlink in downloaded resource")
        if path.is_dir():
            if name not in directories:
                raise ValidationError("Downloaded resource directory closure differs from declaration")
        elif not path.is_file() or name not in expected:
            raise ValidationError("Downloaded resource file closure differs from declaration")
        else:
            files.add(name)
        paths.append(path)
    if files != set(expected):
        raise ValidationError("Downloaded resource file closure differs from declaration")

    def checked_hash(path):
        name = path.relative_to(directory).as_posix()
        p = inside(directory, name, must_exist=True)
        digest = sha256(p)
        if expected.get(name) != digest:
            raise ValidationError("Resource cache integrity failure: " + name)
        return digest

    rows = _tree_rows(directory, hash_file=checked_hash, paths=paths)
    if (any("symlink" in row for row in rows)
            or {r["path"] for r in rows if "sha256" in r} != files):
        raise ValidationError("Downloaded resource closure changed during verification")
    if source["type"] == "huggingface":
        if return_identity:
            return directory, dict(_tree_identity_from_rows(rows), kind="directory")
        return directory
    result = directory / "payload"
    if return_identity:
        return result, {"kind": "file", "sha256": expected["payload"]}
    return result


def acquire(source, store, *, offline=False, timeout=3600, return_identity=False):
    """Create-or-verify cache, explicit offline behavior, no silent repair."""
    validate_source(source)
    _validate_timeout(timeout)
    if type(offline) is not bool or type(return_identity) is not bool:
        raise ValidationError("Invalid acquisition policy")
    store = Path(store)
    if store.is_symlink() or (store / "objects").is_symlink():
        raise ValidationError("Resource cache must not be a symlink")
    key = identity(source)
    final = store / "objects" / key
    with resource_lock(store / "locks" / (key + ".lock"), timeout):
        if final.exists() or final.is_symlink():
            return _verify(final, source, return_identity=return_identity)
        if offline:
            raise ValidationError("OFFLINE_RESOURCE_MISSING: " + key)
        final.parent.mkdir(parents=True, exist_ok=True)
        # The auth selector, not the token, is part of the immutable cache key.
        # A cache hit above needs only content verification, not credentials.
        auth_token = None
        if source["type"] == "huggingface" and source.get("authentication") == "hf-token-env":
            auth_token = os.environ.get("HF_TOKEN")
            if not auth_token:
                raise ValidationError("HF_AUTH_REQUIRED: export HF_TOKEN for gated model acquisition")
        temp = Path(tempfile.mkdtemp(prefix=".fetch-", dir=final.parent))
        try:
            for name, digest in _expected_files(source).items():
                dest = inside(temp, name)
                dest.parent.mkdir(parents=True, exist_ok=True)
                if source["type"] == "https":
                    url = source["url"]
                else:
                    url = ("https://huggingface.co/" + source["repository"] + "/resolve/"
                           + source["revision"] + "/" + urllib.parse.quote(name, safe="/"))
                if auth_token is None:
                    download(url, dest, digest, timeout)
                else:
                    download(url, dest, digest, timeout, auth_token=auth_token)
            _verify(temp, source)
            for path in sorted(temp.rglob("*"), reverse=True):
                path.chmod(0o555 if path.is_dir() else 0o444)
            temp.chmod(0o555)
            os.rename(temp, final)
        except BaseException:
            # Keep failed source bytes out of the published namespace. The
            # enclosing setup record retains the error, not secret credentials.
            if temp.exists():
                for path in [temp, *temp.rglob("*")]:
                    if not path.is_symlink():
                        path.chmod(0o700 if path.is_dir() else 0o600)
                shutil.rmtree(temp)
            raise
    return _verify(final, source, return_identity=return_identity)


def _download_binding(source, store):
    """Reconstruct exactly what acquisition may add, without touching the cache."""
    from .artifacts import _tree_identity_from_rows
    validate_source(source)
    target = Path(store) / "objects" / identity(source)
    if source["type"] == "https":
        target /= "payload"
        pin = {"kind": "file", "sha256": source["sha256"]}
    else:
        # Downloaded snapshots have regular non-executable files and only
        # their parent directories. Preserve the canonical Path sort order.
        files = source["files"]
        paths = {PurePosixPath(name) for name in files}
        parents = {p for path in paths for p in path.parents if p != PurePosixPath(".")}
        rows = []
        for path in sorted(paths | parents):
            name = str(path)
            if path in parents:
                rows.append({"path": name, "directory": True})
            else:
                rows.append({"path": name, "sha256": files[name], "executable": False})
        pin = dict(_tree_identity_from_rows(rows), kind="directory")
    return {"location": "external", "host_root": str(target.parent), "path": target.name,
            "pinned_inputs": {target.name: pin}}


def validate_prepared_artifacts(declared, prepared, store):
    """Match decisions to the concrete plan, even for a self-consistent lock."""
    if not isinstance(prepared, list) or len(declared) != len(prepared):
        raise ValidationError("Prepared artifact count mismatch")
    for before, after in zip(declared, prepared):
        if not isinstance(after, dict):
            raise ValidationError("Prepared artifact must be an object")
        expected = dict(before)
        if before["location"] == "download":
            expected.update(_download_binding(before["acquire"], store))
        elif before["location"] == "external" and before.get("verify_at_setup"):
            path = before["path"]
            pins = after.get("pinned_inputs")
            pin = pins.get(path) if isinstance(pins, dict) else None
            if not isinstance(pin, dict) or pin.get("sha256") != before["sha256"]:
                raise ValidationError("Prepared artifact content mismatch")
            # For a late path only its digest is known at Init. Materialization
            # verifies kind, exact counts and bytes against this declaration.
            expected["pinned_inputs"] = {path: pin}
        if identity(expected) != identity(after):
            raise ValidationError("Prepared artifact declaration mismatch")


def prepare_artifacts(artifacts, store, *, offline=False, timeout=3600):
    """Resolve downloaded and declared private inputs, leaving outputs per-attempt."""
    prepared = []
    for item in artifacts:
        a = dict(item)
        if a.get("location") == "download":
            source, actual = acquire(a["acquire"], store, offline=offline, timeout=timeout, return_identity=True)
            a.update(location="external", host_root=str(source.parent), path=source.name,
                     pinned_inputs={source.name: actual})
        elif a.get("location") == "external" and a.get("verify_at_setup"):
            path = inside(a["host_root"], a["path"], must_exist=True)
            actual = content_identity(path)
            if a.get("sha256") != actual["sha256"]:
                raise ValidationError("Provided resource checksum mismatch: " + a["name"])
            a["pinned_inputs"] = {a["path"]: actual}
        prepared.append(a)
    return prepared
