# SPDX-License-Identifier: Apache-2.0
"""Read-only integrity checks for managed container content (stdlib-only worker).

A digest proves bytes, not availability, licensing, signature trust or GPU support.
Setup verifies the immutable entry at the supplied catalog root. Runtime
checks use the frozen locator and never discover a catalog or contact a registry.
"""
import hashlib
from pathlib import Path
import re
import stat

from .util import ValidationError, check_no_secrets, identity, safe_name, sha256, strict_json, strict

DIGEST = re.compile(r'sha256:[0-9a-f]{64}\Z')
INDEX_TYPES = {'application/vnd.oci.image.index.v1+json',
               'application/vnd.docker.distribution.manifest.list.v2+json'}
MANIFEST_TYPES = {'application/vnd.oci.image.manifest.v1+json',
                  'application/vnd.docker.distribution.manifest.v2+json'}
MAX_METADATA = 16 * 1024 * 1024


def digest_value(value):
    if not isinstance(value, str) or not DIGEST.fullmatch(value):
        raise ValidationError('Expected a full lowercase sha256 digest')
    return value


def regular_path(root, relative):
    root = Path(root).resolve(strict=True)
    rel = Path(relative)
    if rel.is_absolute() or '..' in rel.parts or not rel.parts:
        raise ValidationError('Unsafe managed artifact path')
    p = root
    for part in rel.parts:
        p = p / part
        if p.is_symlink():
            raise ValidationError('Managed artifact may not contain a symlink: ' + str(p))
    if not stat.S_ISREG(p.stat().st_mode):
        raise ValidationError('Managed artifact is not a regular file: ' + str(p))
    return p


def read_json(path, *, descriptor=None):
    path = Path(path)
    if path.is_symlink() or not path.is_file():
        raise ValidationError("Invalid container metadata file")
    with path.open("rb") as stream:
        raw = stream.read(MAX_METADATA + 1)
    if len(raw) > MAX_METADATA:
        raise ValidationError('Container metadata exceeds size limit')
    if descriptor is not None:
        digest = descriptor["digest"]
        if len(raw) != descriptor["size"] or hashlib.sha256(raw).hexdigest() != digest[7:]:
            raise ValidationError("OCI blob digest/size mismatch: " + digest)
    try:
        return strict_json(raw.decode("utf-8"))
    except (ValueError, UnicodeError, RecursionError) as error:
        raise ValidationError('Invalid container JSON: ' + str(path)) from error


def image_document(doc):
    """Only runnable schema-2 documents are image graphs."""
    if (not isinstance(doc, dict) or type(doc.get("schemaVersion")) is not int
            or doc["schemaVersion"] != 2 or "subject" in doc or "artifactType" in doc):
        raise ValidationError("Only runnable OCI/Docker schema-2 image graphs are supported")
    return doc


def validate_image_binding(item, seen):
    """Use the same alternatives at registration and when reading a stored entry."""
    from .contracts import container_tools
    if item['kind'] not in ('sif', 'oci'):
        raise ValidationError('Unknown container artifact kind')
    if item['platform'] not in ('linux/amd64', 'linux/arm64'):
        raise ValidationError('Use a supported canonical platform: linux/amd64 or linux/arm64')
    if item['accelerator'] not in ('none', 'nvidia', 'amd'):
        raise ValidationError('Unknown image accelerator family')
    container_tools(item['tools'])
    runtimes = item.get('runtimes', [])
    if not isinstance(runtimes, list) or not all(isinstance(x, str) for x in runtimes) or len(set(runtimes)) != len(runtimes):
        raise ValidationError('Runtime binding must be a unique list')
    for runtime in runtimes:
        safe_name(runtime, 'runtime name')  # Not a hardcoded list; supports future backends.
    key = (item['kind'], item['platform'], item['accelerator'])
    if key in seen and (not seen[key] or not runtimes or seen[key].intersection(runtimes)):
        raise ValidationError('Duplicate image binding for a runtime')
    seen.setdefault(key, set()).update(runtimes)


def stored_artifact(item):
    keys = ("kind", "platform", "accelerator", "tools", "runtimes", "content")
    strict(item, keys, "stored image binding", keys)
    content = item["content"]
    if (not isinstance(content, dict) or content.get("kind") != item["kind"]
            or not isinstance(content.get("origin"), str) or not content["origin"]):
        raise ValidationError("Invalid stored image content")
    if item["kind"] == "sif":
        sha = content.get("sif_sha256")
        digest = "sha256:" + sha if isinstance(sha, str) else ""
        relative = "store/objects/sif/" + digest[7:] + "/image.sif"
    elif item["kind"] == "oci":
        digest = content.get("stored_digest")
        for key in ("source_digest", "stored_digest", "manifest_digest", "config_digest"):
            digest_value(content.get(key))
        relative = "store/objects/oci/" + digest[7:] + "/layout"
    else:
        raise ValidationError("Unknown stored image kind")
    if (not DIGEST.fullmatch(digest) or content.get("identity") != digest
            or content.get("relative_path") != relative):
        raise ValidationError("Invalid stored image identity or locator")
    return content


def read_catalog_entry(root, name, release, catalog_id):
    """Shared metadata check for registration and setup, never for benchmark launch."""
    path = regular_path(root, f"entries/{safe_name(name)}/{safe_name(release)}.json")
    return validate_entry_snapshot(read_json(path), name, release, catalog_id)


def validate_entry_snapshot(entry, name, release, catalog_id):
    """Same entry identity at import, plan validation and offline replay."""
    version = entry.get("schema_version") if isinstance(entry, dict) else None
    if (type(version) is not int or version not in (1, 2) or entry.get("name") != name
            or entry.get("release") != release or entry.get("catalog_id") != catalog_id):
        raise ValidationError("Catalog entry identity/schema mismatch")
    items = entry.get("artifacts" if version == 1 else "environments")
    if not isinstance(items, list) or not items:
        raise ValidationError("Catalog entry identity/schema mismatch")
    body = dict(entry)
    expected = body.pop("entry_sha256", None)
    if identity(body) != expected:
        raise ValidationError("Immutable catalog entry checksum mismatch")
    check_no_secrets(entry)
    registration = entry.get("registration_sha256")
    if not isinstance(registration, str) or not re.fullmatch("[0-9a-f]{64}", registration):
        raise ValidationError("Invalid release registration digest")
    if version == 1:
        seen = {}
        for item in items:
            stored_artifact(item)
            validate_image_binding(item, seen)
    return entry


def filesystem_sif(root, artifact):
    """Project the immutable SIF entry into the runtime locator."""
    content = artifact["content"]
    path = Path(root) / content["relative_path"]
    return {"kind": "sif", "platform": artifact["platform"], "tools": artifact["tools"],
            "managed": {"store_kind": "filesystem", "root": str(root),
                        "relative_path": content["relative_path"]},
            "origin": content["origin"], "uri": path.as_uri(), "source": str(path),
            "sif_sha256": content["sif_sha256"]}


def filesystem_image(root, artifact):
    """Project a stored image without accessing local files or a registry."""
    stored_artifact(artifact)
    if artifact['kind'] == 'sif':
        return filesystem_sif(root, artifact)
    content = artifact['content']
    managed = {'store_kind': 'filesystem', 'root': str(root),
               'relative_path': content['relative_path']}
    result = {'kind': artifact['kind'], 'platform': artifact['platform'], 'tools': artifact['tools'],
              'managed': managed, 'origin': content['origin']}
    if artifact['kind'] == 'oci':
        managed.update({key: content[key] for key in ('stored_digest', 'manifest_digest', 'config_digest')})
        result.update(uri='managed-oci:' + content['stored_digest'], digest=content['stored_digest'],
                      source_digest=content['source_digest'])
    else:
        raise ValidationError('Unsupported stored artifact kind')
    return result


def checked_blob(root, descriptor, *, metadata=False):
    if not isinstance(descriptor, dict):
        raise ValidationError('Invalid OCI descriptor')
    digest = digest_value(descriptor.get('digest'))
    size = descriptor.get('size')
    if not isinstance(size, int) or isinstance(size, bool) or size < 0:
        raise ValidationError('OCI descriptor requires a nonnegative byte size')
    p = regular_path(root, 'blobs/sha256/' + digest[7:])
    if metadata:
        return read_json(p, descriptor=descriptor)
    if p.stat().st_size != size or sha256(p) != digest[7:]:
        raise ValidationError('OCI blob digest/size mismatch: ' + digest)
    return p


def platform_name(config):
    if not isinstance(config, dict):
        raise ValidationError("OCI config lacks OS/architecture")
    fields = [config.get("os"), config.get("architecture")]
    if "variant" in config:
        fields.append(config["variant"])
    if not all(isinstance(s, str) and re.fullmatch(r"[A-Za-z0-9_.-]+", s) for s in fields):
        raise ValidationError("OCI config lacks OS/architecture")
    return "/".join(fields)


def matching_platform(actual, declared):
    return actual == declared or (declared.count('/') == 1 and actual.startswith(declared + '/'))


def verify_layout(root, expected_digest=None):
    """Verify every reachable manifest/config/layer, including all index members.

    Missing foreign blobs are rejected even when descriptor.urls is present.
    Blobs are never unpacked. All layers must already be retained locally.
    """
    root = Path(root)
    layout = read_json(regular_path(root, 'oci-layout'))
    if layout != {'imageLayoutVersion': '1.0.0'}:
        raise ValidationError('Unsupported OCI layout version')
    index = read_json(regular_path(root, 'index.json'))
    if (not isinstance(index, dict) or type(index.get('schemaVersion')) is not int
            or index['schemaVersion'] != 2 or not isinstance(index.get('manifests'), list)
            or len(index['manifests']) != 1 or not isinstance(index['manifests'][0], dict)):
        raise ValidationError('Managed OCI layout requires exactly one root descriptor')
    top = index['manifests'][0]
    if expected_digest is not None and top.get('digest') != digest_value(expected_digest):
        raise ValidationError('Managed OCI root digest changed')
    manifests, visited, active = [], {}, set()

    def check_edge(desc, media, platform):
        if desc.get("mediaType", media) != media:
            raise ValidationError("OCI descriptor/media type mismatch")
        if platform and "platform" in desc and not matching_platform(platform, platform_name(desc["platform"])):
            raise ValidationError("OCI index platform differs from its config")

    def walk(desc, depth=0):
        if depth > 32:
            raise ValidationError('OCI descriptor nesting exceeds limit')
        doc = image_document(checked_blob(root, desc, metadata=True))
        digest = desc["digest"]
        if digest in active:
            raise ValidationError('Cyclic OCI descriptor graph')
        if digest in visited:
            # A shared object can have multiple independently wrong references.
            check_edge(desc, *visited[digest])
            return
        active.add(digest)
        media = doc.get("mediaType", desc.get("mediaType"))
        if not isinstance(media, str):
            raise ValidationError("OCI descriptor/media type mismatch")
        platform = None
        check_edge(desc, media, None)
        if media in INDEX_TYPES:
            if not isinstance(doc.get('manifests'), list) or not doc['manifests']:
                raise ValidationError('Empty OCI image index')
            for child in doc['manifests']:
                walk(child, depth + 1)
        elif media in MANIFEST_TYPES:
            config = checked_blob(root, doc.get('config'), metadata=True)
            layers = doc.get('layers')
            if not isinstance(layers, list):
                raise ValidationError('OCI manifest requires layers')
            for layer in layers:
                checked_blob(root, layer)
            rootfs = config.get("rootfs") if isinstance(config, dict) else None
            if not isinstance(rootfs, dict):
                raise ValidationError("OCI config rootfs must describe image layers")
            diff_ids = rootfs.get('diff_ids')
            if (rootfs.get('type') != 'layers' or not isinstance(diff_ids, list)
                    or len(diff_ids) != len(layers)):
                raise ValidationError('OCI config rootfs does not match layer count')
            for value in diff_ids:
                digest_value(value)
            platform = platform_name(config)
            check_edge(desc, media, platform)
            manifests.append({'manifest_digest': digest, 'config_digest': doc['config']['digest'],
                              'manifest_type': media,
                              'platform': platform, 'config': config, 'layers': layers})
        else:
            raise ValidationError('Unsupported OCI manifest media type: ' + str(media))
        active.remove(digest)
        visited[digest] = (media, platform)

    walk(top)
    if not manifests:
        raise ValidationError('OCI layout contains no runnable manifest')
    return {'root_digest': top['digest'], 'manifests': manifests}


def select_manifest(verified, platform):
    matches = [m for m in verified['manifests'] if matching_platform(m['platform'], platform)]
    if len(matches) != 1:
        raise ValidationError('OCI platform must select exactly one manifest: ' + platform)
    return matches[0]


def verify_managed(base):
    """Verify the frozen store locator; never consult a mutable catalog again."""
    from .environment_snapshot import validate_environment_binding, verify_overlay
    validate_environment_binding(base)
    overlay = verify_overlay(base['overlay']) if 'overlay' in base else None
    managed = base.get('managed')
    if not isinstance(managed, dict) or managed.get('store_kind') != 'filesystem':
        raise ValidationError('Unsupported managed image store')
    if not isinstance(managed.get("root"), str) or not isinstance(managed.get("relative_path"), str):
        raise ValidationError("Invalid managed image locator")
    root = Path(managed['root'])
    if not root.is_absolute() or root.resolve(strict=True) != root:
        raise ValidationError("Non-canonical managed image locator")
    if base.get('kind') == 'sif':
        sha = base.get("sif_sha256")
        if (not isinstance(sha, str) or not re.fullmatch("[0-9a-f]{64}", sha)
                or managed["relative_path"] != "store/objects/sif/" + sha + "/image.sif"
                or base.get("uri") != (root / managed["relative_path"]).as_uri()
                or base.get("sha256", sha) != sha):
            raise ValidationError("Inconsistent managed SIF locator")
        p = regular_path(root, managed['relative_path'])
        if sha256(p) != base['sif_sha256'] or str(p) != base['source']:
            raise ValidationError('Managed SIF content or path changed')
        result = {'kind': 'sif', 'source': str(p)}
        if overlay is not None:
            result['overlay'] = overlay
        return result
    if base.get('kind') == 'oci':
        digest = digest_value(managed.get("stored_digest"))
        if (base.get("digest") != digest or base.get("uri") != "managed-oci:" + digest
                or managed["relative_path"] != "store/objects/oci/" + digest[7:] + "/layout"):
            raise ValidationError("Inconsistent managed OCI locator")
        rel = Path(managed['relative_path'])
        # Include parents in the no-symlink check.
        p = regular_path(root, str(rel / 'index.json')).parent
        data = verify_layout(p, managed['stored_digest'])
        chosen = select_manifest(data, base['platform'])
        if (chosen['config_digest'] != managed['config_digest']
                or chosen['manifest_digest'] != managed['manifest_digest']):
            raise ValidationError('Managed selected manifest/config identity changed')
        return dict(chosen, root_digest=data['root_digest'], layout=str(p))
    raise ValidationError('Unknown managed image kind')


def selected_layout(verified, destination):
    """Build a transient, single-manifest view of retained OCI blobs.

    External tools may choose the host platform by default; supplying exactly
    the frozen selected manifest prevents a different implicit image selection.
    No source-registry fetch and no changes to the saved store occur here.
    """
    import os
    import shutil
    from .util import atomic_json
    destination = Path(destination)
    (destination / 'blobs/sha256').mkdir(parents=True, exist_ok=False)
    root = Path(verified['layout'])
    mp = regular_path(root, 'blobs/sha256/' + verified['manifest_digest'][7:])
    digests = {verified['manifest_digest'], verified['config_digest']}
    digests.update(x['digest'] for x in verified['layers'])
    for digest in digests:
        source = regular_path(root, 'blobs/sha256/' + digest[7:])
        target = destination / 'blobs/sha256' / digest[7:]
        try:
            os.link(source, target)
        except OSError:
            shutil.copyfile(source, target)
    atomic_json(destination / 'oci-layout', {'imageLayoutVersion': '1.0.0'})
    atomic_json(destination / 'index.json', {'schemaVersion': 2, 'manifests': [{
        'mediaType': verified['manifest_type'], 'digest': verified['manifest_digest'],
        'size': mp.stat().st_size}]})
    verify_layout(destination, verified['manifest_digest'])
    return destination
