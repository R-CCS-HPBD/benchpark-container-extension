# SPDX-License-Identifier: Apache-2.0
"""Portable, stdlib-only validation and persistence used on execution nodes."""
import hashlib
import json
import math
import os
from pathlib import Path
import re
import tempfile
import urllib.parse


class ValidationError(ValueError):
    pass


_MODEL_AUTH = frozenset({
    "HF_TOKEN", "HF_TOKEN_PATH", "HUGGING_FACE_HUB_TOKEN", "HUGGINGFACE_HUB_TOKEN",
    "W4_HF_TOKEN_FILE", "HF_TOKEN_FILE", "HF_API_TOKEN",
})


def execution_environment():
    """Keep site and scheduler inputs, without setup-only model credentials."""
    return {key: os.environ[key] for key in os.environ if key not in _MODEL_AUTH}


def direct_oci_reference(value):
    """One direct-image rule at Init and on execution nodes. Never resolve a tag."""
    uri = value.get("uri")
    ref = uri.removeprefix("docker://") if isinstance(uri, str) else ""
    repo, _, digest = ref.partition("@sha256:")
    # Preserve shorthand Docker Hub names, ports and non-latest tags with
    # exact digests. A URL scheme or a relative path is not a repository.
    part = r"[A-Za-z0-9]+(?:(?:[._]|__|-+)[A-Za-z0-9]+)*"
    registry = r"[A-Za-z0-9](?:[A-Za-z0-9.-]*[A-Za-z0-9])?(?::[0-9]+)?"
    pattern = rf"(?:(?:{registry})/)?{part}(?:/{part})*(?::[A-Za-z0-9_][A-Za-z0-9_.-]{{0,127}})?"
    if not re.fullmatch(pattern, repo) or not re.fullmatch(r"[0-9a-f]{64}", digest):
        raise ValidationError("Use immutable repo reference repository@sha256:<64 lowercase hex> "
                              "or file:///absolute.sif; mutable tags/ranges are rejected")
    if repo.endswith(":latest"):
        raise ValidationError("latest is not permitted; use the digest reference without a latest tag")
    if len(set(digest)) == 1:
        raise ValidationError("Placeholder image digest is not executable")
    if (value.get("kind", "oci") != "oci" or value.get("sha256", digest) != digest
            or value.get("digest", "sha256:" + digest) != "sha256:" + digest):
        raise ValidationError("OCI image identity does not match declared kind or digest")
    return ref


def native_image_platform(machine):
    """Canonical image CPU for an actual machine name, never an emulation fallback."""
    return {"x86_64": "linux/amd64", "aarch64": "linux/arm64", "arm64": "linux/arm64"}.get(machine)


class DuplicateJSONKey(ValidationError):
    """A JSON object contains more than one value for the same key."""


def unique_object(pairs):
    out = {}
    for key, value in pairs:
        if key in out:
            raise DuplicateJSONKey('Duplicate JSON key: ' + key)
        out[key] = value
    return out


def strict_json(data):
    def reject_constant(_value):
        raise ValidationError("Nonfinite JSON number")
    def finite_float(value):
        result = float(value)
        if not math.isfinite(result):
            reject_constant(value)
        return result
    return json.loads(data, object_pairs_hook=unique_object, parse_constant=reject_constant,
                      parse_float=finite_float)


def json_bytes(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False, allow_nan=False).encode("utf-8")


def identity(value):
    return hashlib.sha256(json_bytes(value)).hexdigest()


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for part in iter(lambda: f.read(1024 * 1024), b""):
            h.update(part)
    return h.hexdigest()


def atomic_json(path, data, replace=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp = tempfile.mkstemp(prefix=".atomic-", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(json_bytes(data) + b"\n"); f.flush(); os.fsync(f.fileno())
        if replace:
            os.replace(temp, path)
        else:
            os.link(temp, path)
    finally:
        if os.path.exists(temp):
            os.unlink(temp)


def atomic_json_verified(path, data):
    """Publish immutable JSON; concurrent identical publishers are accepted.

    This is for content-addressed/shared immutable files only. Mutable attempt
    evidence must keep using ``atomic_json`` so accidental reuse remains an
    error instead of being hidden.
    """
    path = Path(path)
    try:
        atomic_json(path, data)
        return 'created'
    except FileExistsError:
        try:
            if path.is_symlink() or not path.is_file():
                raise OSError("not a regular file")
            existing = path.read_bytes()
        except (OSError, ValueError) as error:
            raise ValidationError('Immutable JSON is unreadable: ' + str(path)) from error
        if existing != json_bytes(data) + b"\n":
            raise ValidationError('Immutable JSON content changed: ' + str(path))
        return 'existing-identical'


def inside(root, relative, must_exist=False):
    root = Path(root).resolve()
    rel = Path(relative)
    if rel.is_absolute() or ".." in rel.parts or not rel.parts or "\x00" in str(rel):
        raise ValidationError("Unsafe relative artifact path: " + str(relative))
    p = root / rel
    actual = p.resolve(strict=must_exist)
    if root != actual and root not in actual.parents:
        raise ValidationError("Artifact symlink/path escapes root: " + str(p))
    return p


def strict(mapping, keys, label, required=()):
    if not isinstance(mapping, dict):
        raise ValidationError(label + " must be an object")
    if set(mapping) - set(keys):
        raise ValidationError("Unknown %s fields: %s" % (label, sorted(set(mapping)-set(keys))))
    if set(required) - set(mapping):
        raise ValidationError("Missing %s fields: %s" % (label, sorted(set(required)-set(mapping))))


def safe_name(value, label="name"):
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", value):
        raise ValidationError("Invalid " + label + ": " + repr(value))
    return value


SECRET = re.compile(r"(?:^|_)(?:TOKEN|SECRET|PASSWORD|PASSWD|CREDENTIAL|API_KEY|PRIVATE_KEY)(?:_|$)", re.I)


def check_no_secrets(value):
    """Reject credential-looking declarations; runtime does not dump os.environ."""
    if isinstance(value, dict):
        for k, v in value.items():
            if not isinstance(k, str):
                raise ValidationError("Configuration object keys must be strings")
            if SECRET.search(k):
                raise ValidationError("Secret-bearing configuration is not permitted: " + k)
            check_no_secrets(v)
    elif isinstance(value, list):
        for v in value:
            check_no_secrets(v)
    elif isinstance(value, str):
        # An exact version in the embedded recipe is not a token assignment.
        # Keep scanning comments, options, and the rest of the declaration.
        if "token==" in value.lower():
            value = re.sub(r"(?im)^[ \t]*[A-Za-z0-9][A-Za-z0-9._-]*token(?===v?[0-9])", "pkg", value)
        if re.search(r"(?i)https?://[^/\s]+@", value) or re.search(r"(?i)(token|api_key|password)=", value):
            raise ValidationError("Credential-bearing URI/argument must not be persisted")


def validate_https(value, *, transient=False):
    if not isinstance(value, str):
        raise ValidationError("Public resource URL must be a string")
    message = "Public resource requires an HTTPS URL without credentials/fragment"
    try:
        u = urllib.parse.urlsplit(value)
        port = u.port
    except ValueError:
        raise ValidationError(message) from None
    if (u.scheme != "https" or not u.hostname or u.username is not None or u.password is not None
            or "#" in value or "\\" in value or u.netloc.endswith(":") or port == 0
            or any(c.isspace() or ord(c) < 32 or ord(c) == 127 for c in value)):
        raise ValidationError(message)
    if not transient:
        check_no_secrets(value)
        for key, _ in urllib.parse.parse_qsl(u.query, keep_blank_values=True):
            if re.search(r"(?:^|[_-])(?:token|passwd|password|credential|api[_-]?key|access[_-]?key|secret|signature|sig)(?:[_-]|$)", key, re.I):
                raise ValidationError("Credential-bearing resource URL must not be persisted")
    return u


def expand(value, variables):
    """Only {identifier} placeholders. Not eval, no attribute or index traversal."""
    if isinstance(value, dict):
        return {k: expand(v, variables) for k, v in value.items()}
    if isinstance(value, list):
        return [expand(v, variables) for v in value]
    if not isinstance(value, str):
        return value
    pat = re.compile(r"\{([A-Za-z_][A-Za-z0-9_]*)\}")
    def sub(match):
        key = match.group(1)
        if key not in variables or isinstance(variables[key], (dict, list)):
            raise ValidationError("Unresolved concrete variable: " + key)
        return str(variables[key])
    result = pat.sub(sub, value)
    if pat.search(result):
        raise ValidationError("Nested/unresolved placeholder: " + result)
    return result


def publish_validated_directory(candidate, final, failures, marker=None, *, verify=None):
    """Caller holds the object lock and has validated the sealed candidate."""
    import uuid
    if os.path.lexists(final):
        raise ValidationError("Publication destination already exists")
    owned = candidate.stat()
    if (marker is None) == (verify is None):
        raise ValidationError("Specify one publication marker or object verifier")
    digest = sha256(candidate / marker) if marker is not None else None
    try:
        os.rename(candidate, final)
        if not os.path.samestat(owned, final.lstat()):
            raise ValidationError("Published directory or reference changed")
        if verify is not None:
            verify(final)
        elif (final / marker).is_symlink() or sha256(final / marker) != digest:
            raise ValidationError("Published directory or reference changed")
    except BaseException:
        if not candidate.exists() and final.exists() and os.path.samestat(owned, final.lstat()):
            os.rename(final, failures / ("failed-publication-" + uuid.uuid4().hex))
        raise
