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
import tempfile
import time
import urllib.parse
import urllib.request

from .artifacts import content_identity
from .util import ValidationError, atomic_json, check_no_secrets, identity, inside, sha256, strict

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


def _https(value):
    if not isinstance(value, str):
        raise ValidationError("Public resource URL must be a string")
    check_no_secrets(value)
    u = urllib.parse.urlsplit(value)
    if u.scheme != "https" or not u.hostname or u.username or u.password or u.fragment:
        raise ValidationError("Public resource requires an HTTPS URL without credentials/fragment")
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
        _https(source["url"]); valid_hash(source["sha256"])
    elif kind == "huggingface":
        strict(source, ("type", "repository", "revision", "files", "authentication"), "HF resource",
               ("type", "repository", "revision", "files"))
        # This is a non-secret policy selector. Credential bytes are only read
        # from the host's process environment during Setup; never from a plan.
        if source.get("authentication", "none") not in ("none", "hf-token-env"):
            raise ValidationError("Unknown Hugging Face authentication policy")
        repo, rev, files = source["repository"], source["revision"], source["files"]
        if not isinstance(repo, str) or not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", repo):
            raise ValidationError("HF repository must be owner/name")
        if not isinstance(rev, str) or not COMMIT.fullmatch(rev):
            raise ValidationError("HF revision must be a full immutable commit")
        if not isinstance(files, dict) or not files:
            raise ValidationError("HF acquisition requires the explicit filename -> SHA256 closure")
        names = sorted(files)
        for name in names:
            _relative(name); valid_hash(files[name])
            if any(other != name and other.startswith(name + "/") for other in names):
                raise ValidationError("Resource filename conflicts with a directory")
    else:
        raise ValidationError("Unsupported acquisition source type: " + str(kind))
    return source


@contextlib.contextmanager
def resource_lock(path, timeout):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_symlink():
        raise ValidationError("Lock must not be a symlink")
    with path.open("a+b") as f:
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
        _https(newurl)
        # HF serves gated snapshots through a signed CDN redirect. urllib's
        # default handler forwards caller-supplied Authorization to the CDN.
        # Keep the token ONLY on the original Hugging Face HTTPS origin.
        before, after = urllib.parse.urlsplit(req.full_url), urllib.parse.urlsplit(newurl)
        redirected = super().redirect_request(req, fp, code, msg, headers, newurl)
        if redirected is None:
            return None
        if (before.scheme, before.hostname, before.port) != (after.scheme, after.hostname, after.port):
            for name in ("Authorization", "Proxy-Authorization", "Cookie"):
                redirected.remove_header(name)
                redirected.unredirected_hdrs.pop(name, None)
        return redirected


def download(url, destination, expected, timeout, *, auth_token=None):
    """Stream to a private temporary file; auth never reaches a cross-origin CDN."""
    _https(url); valid_hash(expected)
    headers = {"User-Agent": "benchpark-resource/1"}
    if auth_token is not None:
        if urllib.parse.urlsplit(url).hostname != "huggingface.co":
            raise ValidationError("HF bearer auth only permitted for huggingface.co")
        if (not isinstance(auth_token, str) or not auth_token or
                any(c.isspace() or ord(c) < 33 or ord(c) > 126 for c in auth_token)):
            raise ValidationError("Invalid HF_TOKEN environment value")
        headers["Authorization"] = "Bearer " + auth_token
    request = urllib.request.Request(url, headers=headers)
    deadline = time.monotonic() + timeout
    opener = urllib.request.build_opener(_HTTPSRedirect())
    with opener.open(request, timeout=min(timeout, 60)) as response, Path(destination).open("xb") as out:
        while True:
            if time.monotonic() > deadline:
                raise ValidationError("Resource download timed out")
            block = response.read(1024 * 1024)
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
    if any(p.is_symlink() for p in directory.rglob("*")):
        raise ValidationError("Symlink in downloaded resource")
    actual = {p.relative_to(directory).as_posix() for p in directory.rglob("*") if p.is_file()}
    if actual != set(expected):
        raise ValidationError("Downloaded resource file closure differs from declaration")
    if return_identity and source["type"] == "huggingface":
        from .artifacts import _tree_rows, _tree_identity_from_rows

        def checked_hash(path):
            name = path.relative_to(directory).as_posix()
            p = inside(directory, name, must_exist=True)
            h = sha256(p)
            if expected.get(name) != h:
                raise ValidationError("Resource cache integrity failure: " + name)
            return h

        rows = _tree_rows(directory, hash_file=checked_hash)
        if any("symlink" in row for row in rows):
            raise ValidationError("Symlink in downloaded resource")
        if {x["path"] for x in rows if "sha256" in x} != set(expected):
            raise ValidationError("Downloaded resource file closure differs from declaration")
        return directory, dict(_tree_identity_from_rows(rows), kind="directory")
    for name, digest in expected.items():
        path = inside(directory, name, must_exist=True)
        if not path.is_file() or sha256(path) != digest:
            raise ValidationError("Resource cache integrity failure: " + name)
    result = directory / "payload" if source["type"] == "https" else directory
    if return_identity:
        return result, {"kind": "file", "sha256": expected["payload"]}
    return result


def acquire(source, store, *, offline=False, timeout=3600, return_identity=False):
    """Create-or-verify cache, explicit offline behavior, no silent repair."""
    validate_source(source)
    if type(offline) is not bool or not 0 < timeout <= 7 * 86400:
        raise ValidationError("Invalid acquisition policy")
    store = Path(store)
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
