# SPDX-License-Identifier: Apache-2.0
"""Frozen composite-environment validation; stdlib only, no Catalog or network.

A content hash is an integrity check, not a signature or proof of compatibility.
Build declarations are carried into CER so interpretation never needs a Catalog.
"""
import hashlib
import re
import stat
import struct
from pathlib import Path
from urllib.parse import urlparse

from .contracts import container_tools
from .image_store import (stored_artifact, validate_image_binding, validate_entry_snapshot,
                          digest_value, regular_path, filesystem_image, MAX_METADATA)
from .util import ValidationError, identity, safe_name, strict, check_no_secrets, sha256, json_bytes


def hex_hash(value):
    if not isinstance(value, str):
        raise ValidationError('Expected a SHA256 string')
    digest_value('sha256:' + value)
    return value


def relative_file(value):
    if (not isinstance(value, str) or not value or value.startswith('-')
            or '\\' in value or any(ord(c) < 32 or ord(c) == 127 for c in value)
            or any(c.lower() in ('', '..', '.', '.git') for c in value.split('/'))):
        raise ValidationError('Expected a normalized recipe-relative file path')
    return value


def text_file(data):
    strict(data, ('path', 'sha256', 'content', 'executable'), 'recipe file',
           ('path', 'sha256', 'content', 'executable'))
    relative_file(data['path']); hex_hash(data['sha256'])
    if not isinstance(data['content'], str) or type(data['executable']) is not bool:
        raise ValidationError('Recipe/lock must be UTF-8 text with an executable boolean')
    raw = data['content'].encode('utf-8')
    if len(raw) > 2 * 1024 * 1024 or '\x00' in data['content']:
        raise ValidationError('Recipe text is oversized or binary')
    if hashlib.sha256(raw).hexdigest() != data['sha256']:
        raise ValidationError('Recipe/lock content hash mismatch')
    return data


def validate_build_record(record, base_sha, overlay_sha):
    keys = ('schema_version', 'base_sha256', 'overlay_sha256', 'recipe', 'lock', 'builder', 'software')
    strict(record, keys, 'build record', keys)
    if type(record['schema_version']) is not int or record['schema_version'] != 1:
        raise ValidationError('Unsupported build record schema')
    if (hex_hash(record['base_sha256']) != base_sha or
            hex_hash(record['overlay_sha256']) != overlay_sha):
        raise ValidationError('Build record Base/Overlay does not match execution composition')
    recipe = record['recipe']
    strict(recipe, ('repository', 'commit', 'entrypoint', 'files'), 'recipe',
           ('repository', 'commit', 'entrypoint', 'files'))
    source = recipe['repository']
    try:
        url = urlparse(source if isinstance(source, str) else '')
        port = url.port
    except ValueError as exc:
        raise ValidationError("Invalid recipe Git URL") from exc
    if (url.scheme not in ('https', 'ssh') or not url.hostname or not url.path.strip('/')
            or url.password is not None or url.username == '' or port == 0
            or url.netloc.endswith(':') or any(c in source for c in '?#\\')
            or any(c.isspace() or ord(c) < 32 or ord(c) == 127 for c in source)
            or (url.scheme == 'https' and url.username is not None)):
        raise ValidationError('Recipe requires an HTTPS or SSH Git URL without credentials/query')
    if not isinstance(recipe['commit'], str) or not re.fullmatch('[0-9a-f]{40}', recipe['commit']):
        raise ValidationError('Recipe requires a full fixed Git commit')
    relative_file(recipe['entrypoint'])
    files = recipe['files']
    if not isinstance(files, list) or not files or len(files) > 128:
        raise ValidationError('Recipe requires a bounded list of source files')
    inventory = {}
    for f in files:
        text_file(f)
        if f['path'] in inventory:
            raise ValidationError('Duplicate recipe file')
        if any(old.startswith(f['path'] + '/') or f['path'].startswith(old + '/') for old in inventory):
            raise ValidationError('Recipe file paths overlap as file/directory')
        inventory[f['path']] = f
    if recipe['entrypoint'] not in inventory:
        raise ValidationError('Recipe entrypoint bytes must be retained')
    lock = text_file(record['lock'])
    if inventory.get(lock['path']) != lock:
        raise ValidationError('Lock must be retained in the same declared Git source closure')
    builder = record['builder']
    strict(builder, ('name', 'version', 'argv', 'parameters'), 'builder',
           ('name', 'version', 'argv', 'parameters'))
    if (any(not isinstance(builder[k], str) or not builder[k].strip() or '\x00' in builder[k] for k in ('name', 'version'))
            or not isinstance(builder['argv'], list) or not builder['argv']
            or any(not isinstance(v, str) or '\x00' in v for v in builder['argv'])
            or not builder['argv'][0].strip() or not isinstance(builder['parameters'], dict)):
        raise ValidationError('Builder identity, argv and parameter mapping are required')
    software = record['software']
    strict(software, ('status', 'packages'), 'software inventory', ('status', 'packages'))
    if software['status'] not in ('recorded', 'not_collected') or not isinstance(software['packages'], list):
        raise ValidationError('Invalid software inventory status')
    if software['status'] == 'not_collected' and software['packages']:
        raise ValidationError('Uncollected inventory cannot contain packages')
    names = set()
    for package in software['packages']:
        strict(package, ('name', 'version'), 'software package', ('name', 'version'))
        if any(not isinstance(package[k], str) or not package[k] for k in ('name', 'version')):
            raise ValidationError('Invalid software package identity')
        if package['name'] in names:
            raise ValidationError('Duplicate software package')
        names.add(package['name'])
    if len(json_bytes(record)) > MAX_METADATA // 2:
        raise ValidationError('Build record exceeds metadata size limit')
    check_no_secrets(record)
    return record


def validate_validations(records, base_sha, overlay_sha, runtimes=None):
    if not isinstance(records, list) or len(records) > 32:
        raise ValidationError('Validation records must be a bounded list')
    for rec in records:
        keys = ('base_sha256', 'overlay_sha256', 'runtime', 'scope', 'status', 'exit_code', 'summary')
        strict(rec, keys, 'validation record', keys)
        if rec['base_sha256'] != base_sha or rec['overlay_sha256'] != overlay_sha:
            raise ValidationError('Validation is for a different Base/Overlay pair')
        strict(rec['runtime'], ('name', 'version'), 'validation runtime', ('name', 'version'))
        if any(not isinstance(rec['runtime'][k], str) or not rec['runtime'][k] for k in ('name', 'version')):
            raise ValidationError('Validation runtime identity required')
        if runtimes is not None and rec['runtime']['name'] not in runtimes:
            raise ValidationError('Validation runtime is not in this binding')
        if rec['scope'] not in ('mount', 'software-smoke', 'distributed-smoke', 'performance'):
            raise ValidationError('Unknown validation scope')
        if rec['status'] not in ('passed', 'failed') or type(rec['exit_code']) is not int:
            raise ValidationError('Validation requires an explicit verdict and exit code')
        if (rec['exit_code'] == 0) != (rec['status'] == 'passed'):
            raise ValidationError('Validation exit code contradicts verdict')
        if not isinstance(rec['summary'], dict):
            raise ValidationError('Validation summary must be a mapping')
    check_no_secrets(records)
    return records


def composition(base, overlay, tools, platform, accelerator):
    """No host paths or validation dates in the executable environment identity."""
    return {'base': base, 'overlay': overlay, 'tools': tools,
            'platform': platform, 'accelerator': accelerator}


def make_snapshot(comp, build_record=None, validations=None):
    value = {'schema_version': 1, 'composition': comp,
             'environment_sha256': identity(comp),
             'build_record': build_record,
             'build_record_sha256': identity(build_record) if build_record is not None else None,
             'validations': [] if validations is None else validations,
             'provenance_verification': 'declarative-integrity-only'}
    value['snapshot_sha256'] = identity(value)
    validate_snapshot(value)
    return value


def validate_snapshot(value):
    keys = ('schema_version', 'composition', 'environment_sha256', 'build_record',
            'build_record_sha256', 'validations', 'provenance_verification', 'snapshot_sha256')
    strict(value, keys, 'environment snapshot', keys)
    if type(value['schema_version']) is not int or value['schema_version'] != 1:
        raise ValidationError('Unsupported environment snapshot schema')
    if value['provenance_verification'] != 'declarative-integrity-only':
        raise ValidationError('Unsupported provenance trust claim')
    body = dict(value); recorded = body.pop('snapshot_sha256')
    if identity(body) != recorded:
        raise ValidationError('Environment snapshot hash mismatch')
    comp = value['composition']
    strict(comp, ('base', 'overlay', 'tools', 'platform', 'accelerator'), 'composition',
           ('base', 'overlay', 'tools', 'platform', 'accelerator'))
    if comp['platform'] not in ('linux/arm64', 'linux/amd64') or comp['accelerator'] not in ('none', 'nvidia', 'amd'):
        raise ValidationError('Unsupported composition platform/accelerator')
    container_tools(comp['tools'])
    strict(comp['base'], ('kind', 'digest'), 'base identity', ('kind', 'digest'))
    if comp['base']['kind'] not in ('sif', 'oci'):
        raise ValidationError('Invalid base kind')
    digest_value(comp['base']['digest'])
    if identity(comp) != value['environment_sha256']:
        raise ValidationError('Environment composition identity mismatch')
    overlay = comp['overlay']
    if not isinstance(value['validations'], list):
        raise ValidationError("Validation records must be a list")
    if overlay is not None:
        strict(overlay, ('format', 'sha256', 'readonly'), 'overlay identity', ('format', 'sha256', 'readonly'))
        if comp['base']['kind'] != 'sif' or overlay['format'] != 'squashfs' or overlay['readonly'] is not True:
            raise ValidationError('Only one immutable read-only squashfs Overlay over SIF is supported')
        hex_hash(overlay['sha256'])
        validate_build_record(value['build_record'], comp['base']['digest'][7:], overlay['sha256'])
        if value['build_record_sha256'] != identity(value['build_record']):
            raise ValidationError('Build record hash mismatch')
        validate_validations(value['validations'], comp['base']['digest'][7:], overlay['sha256'])
    elif value['build_record'] is not None or value['build_record_sha256'] is not None or value['validations']:
        raise ValidationError('This version records build/validation metadata for Overlay bindings only')
    check_no_secrets(value)
    return value


def validate_environment_binding(base):
    """Validate saved plan data without reopening any external metadata or bytes."""
    snapshot = base.get('environment_snapshot')
    if snapshot is None:
        if 'overlay' in base:
            raise ValidationError('Overlay requires a complete environment snapshot')
        return None
    validate_snapshot(snapshot)
    comp = snapshot['composition']
    expected = ('sha256:' + hex_hash(base.get('sif_sha256'))) if base.get('kind') == 'sif' else base.get('digest')
    if (comp['base'] != {'kind': base.get('kind'), 'digest': expected}
            or comp['platform'] != base.get('platform') or comp['tools'] != base.get('tools')
            or comp['accelerator'] != base.get('accelerator')):
        raise ValidationError('Plan base differs from frozen environment composition')
    overlay = base.get('overlay')
    if comp['overlay'] is None:
        if 'overlay' in base:
            raise ValidationError('Unexpected Overlay locator')
    else:
        if not isinstance(overlay, dict):
            raise ValidationError('Missing Overlay locator')
        strict(overlay, ('format', 'sha256', 'readonly', 'source', 'managed'), 'overlay locator',
               ('format', 'sha256', 'readonly', 'source', 'managed'))
        if (overlay['readonly'] is not True
                or {k: overlay[k] for k in ('format', 'sha256', 'readonly')} != comp['overlay']):
            raise ValidationError('Overlay locator differs from frozen composition')
        strict(overlay['managed'], ('store_kind', 'root', 'relative_path'), 'overlay store',
               ('store_kind', 'root', 'relative_path'))
        managed = overlay['managed']
        root = managed['root']
        expected_path = 'store/objects/overlay-squashfs/' + overlay['sha256'] + '/overlay.squashfs'
        if (managed['store_kind'] != 'filesystem' or not isinstance(root, str)
                or not Path(root).is_absolute() or '..' in Path(root).parts
                or not isinstance(base.get('managed'), dict)
                or base['managed'].get('store_kind') != 'filesystem'
                or root != base['managed'].get('root') or managed['relative_path'] != expected_path
                or overlay['source'] != str(Path(root) / expected_path)):
            raise ValidationError('Non-canonical Overlay locator for the frozen Base')
    return snapshot


def check_squashfs(path):
    """Conservative SquashFS v4 header/size check, not an image safety audit.

    The final read-only distribution artifact must be a real SquashFS header,
    not an ext3 image renamed to .squashfs. Read only; never mount or repair.
    """
    p = Path(path)
    if p.is_symlink() or not stat.S_ISREG(p.stat().st_mode):
        raise ValidationError('SquashFS Overlay must be a regular file')
    size = p.stat().st_size
    if size < 96:
        raise ValidationError('SquashFS Overlay is too small')
    with p.open('rb') as stream:
        header = stream.read(96)
    if header[:4] != b'hsqs':
        raise ValidationError('Overlay is not a SquashFS image')
    inodes = struct.unpack_from('<I', header, 4)[0]
    block_size = struct.unpack_from('<I', header, 12)[0]
    compression = struct.unpack_from('<H', header, 20)[0]
    block_log = struct.unpack_from('<H', header, 22)[0]
    ids = struct.unpack_from('<H', header, 26)[0]
    major, minor = struct.unpack_from('<HH', header, 28)
    used = struct.unpack_from('<Q', header, 40)[0]
    if (major != 4 or minor != 0 or not inodes or not ids
            or block_size < 4096 or block_size > 1048576
            or block_size & (block_size - 1)
            or block_log != block_size.bit_length() - 1
            or compression not in range(1, 7)
            or used < 96 or used > size):
        raise ValidationError('SquashFS Overlay has invalid v4 superblock fields')
    return {'format': 'squashfs', 'header': 'checked-not-fully-parsed', 'bytes': size}

def verify_overlay(overlay):
    m = overlay['managed']
    p = regular_path(m['root'], m['relative_path'])
    if str(p) != overlay['source'] or sha256(p) != overlay['sha256']:
        raise ValidationError('Managed Overlay content or path changed')
    if overlay['readonly'] is not True or overlay['format'] != 'squashfs':
        raise ValidationError('Only read-only squashfs Overlay is permitted')
    check_squashfs(p)
    return {'source': str(p), 'sha256': overlay['sha256'], 'format': 'squashfs', 'readonly': True}


def verify_environment_files(base):
    snapshot = validate_environment_binding(base)
    if snapshot is None:
        return None
    # Deferred import avoids an image_store/environment import cycle.
    from .image_store import verify_managed
    overlay = verify_managed(base).get('overlay')
    return {'status': 'verified', 'environment_sha256': snapshot['environment_sha256'],
            'snapshot_sha256': snapshot['snapshot_sha256'],
            'base': snapshot['composition']['base'], 'overlay': overlay}


def project_environment(root, item, runtime_image):
    """Flatten only at the runtime boundary; keep full composition in snapshot."""
    keys = ('id', 'platform', 'accelerator', 'runtimes', 'tools', 'base', 'overlay', 'build_record', 'validations')
    strict(item, keys, 'stored environment', ('id', 'platform', 'accelerator', 'runtimes', 'tools', 'base'))
    artifact = item['base']
    stored_artifact(artifact)
    validate_image_binding(artifact, {})
    if not isinstance(item.get('validations', []), list):
        raise ValidationError("Validation records must be a list")
    if 'overlay' in item and item['overlay'] is None:
        raise ValidationError("Unexpected null Overlay")
    if any(artifact[k] != item[k] for k in ('platform', 'accelerator', 'tools', 'runtimes')):
        raise ValidationError('Stored base metadata differs from environment binding')
    image = runtime_image(artifact)
    image['accelerator'] = item['accelerator']
    base_id = {'kind': image['kind'], 'digest': 'sha256:' + image['sif_sha256'] if image['kind'] == 'sif' else image['digest']}
    overlay = item.get('overlay')
    overlay_id, record = None, None
    if overlay is not None:
        strict(overlay, ('format', 'sha256', 'readonly', 'content'), 'stored overlay',
               ('format', 'sha256', 'readonly', 'content'))
        strict(overlay['content'], ('relative_path', 'origin', 'retention'), 'overlay content',
               ('relative_path', 'origin', 'retention'))
        overlay_id = {k: overlay[k] for k in ('format', 'sha256', 'readonly')}
        hex_hash(overlay['sha256'])
        if (not isinstance(overlay['content']['origin'], str) or not overlay['content']['origin']
                or overlay['content']['retention'] != 'managed-no-automatic-deletion'):
            raise ValidationError("Invalid Overlay retention metadata")
        relative = overlay['content']['relative_path']
        if relative != 'store/objects/overlay-squashfs/' + overlay['sha256'] + '/overlay.squashfs':
            raise ValidationError('Non-canonical Overlay object locator')
        image['overlay'] = dict(overlay_id, source=str(root / relative), managed={
            'store_kind': 'filesystem', 'root': str(root), 'relative_path': relative})
        saved = item.get('build_record')
        strict(saved, ('sha256', 'relative_path', 'record'), 'stored build record',
               ('sha256', 'relative_path', 'record'))
        record = saved['record']
        if saved['sha256'] != identity(record) or saved['relative_path'] != 'store/objects/build-record/' + saved['sha256'] + '/record.json':
            raise ValidationError('Build Record identity/path mismatch')
        validate_validations(item.get('validations', []), base_id['digest'][7:], overlay['sha256'], item['runtimes'])
    elif 'build_record' in item or item.get('validations'):
        raise ValidationError('Unexpected Build Record for standalone image')
    comp = composition(base_id, overlay_id, item['tools'], item['platform'], item['accelerator'])
    image['environment_snapshot'] = make_snapshot(comp, record, item.get('validations', []))
    validate_environment_binding(image)
    return image


def project_environments(root, entry, runtime_image):
    envs = entry.get('environments')
    if not isinstance(envs, list) or not envs or len(envs) > 32:
        raise ValidationError('Stored environment release is empty or oversized')
    ids, selections, images = set(), set(), []
    for item in envs:
        images.append(project_environment(root, item, runtime_image))
        safe_name(item['id'])
        if item['id'] in ids or not isinstance(item['runtimes'], list) or not item['runtimes']:
            raise ValidationError('Invalid stored environment ID/runtimes')
        ids.add(item['id'])
        for rt in item['runtimes']:
            safe_name(rt)
            key = (item['platform'], item['accelerator'], rt)
            if key in selections:
                raise ValidationError('Ambiguous stored environment')
            selections.add(key)
    return images


def validate_frozen_catalog(plan):
    """Bind the selected runtime locator to one retained entry, entirely offline.

    Bare early plans had no selection section or catalog logical name. Direct
    images have no managed object. They carry no claim of catalog retention.
    """
    base, selection = plan.get("base", {}), plan.get("image_selection", {})
    if not isinstance(base, dict) or not isinstance(selection, dict):
        raise ValidationError("Invalid frozen Catalog selection")
    if ("entry_snapshot" not in selection and selection.get("source") != "catalog"
            and not selection.get("managed")
            and not (isinstance(base.get("managed"), dict) and "logical_name" in base)):
        return

    root = selection.get("catalog_root")
    runtime = plan.get("runtime")
    entry = selection.get("entry_snapshot")
    if (selection.get("managed") is not True or selection.get("source") != "catalog"
            or not isinstance(root, str) or not Path(root).is_absolute() or ".." in Path(root).parts
            or str(Path(root)) != root or not isinstance(runtime, dict)
            or not isinstance(entry, dict) or entry.get("entry_sha256") != selection.get("entry_sha256")):
        raise ValidationError("Incomplete or inconsistent frozen Catalog selection")
    name = safe_name(selection.get("name"), "frozen Catalog name")
    release = safe_name(selection.get("release"), "frozen Catalog release")
    catalog_id = safe_name(selection.get("catalog_id"), "frozen Catalog ID")
    validate_entry_snapshot(entry, name, release, catalog_id)

    def project(item):
        return filesystem_image(Path(root), item)

    if entry["schema_version"] == 2:
        items = entry["environments"]
        images = project_environments(Path(root), entry, project)
    else:
        items = entry["artifacts"]
        images = map(project, items)
    gpu = runtime.get("gpu", "none")
    backend = safe_name(runtime.get("runtime"), "frozen Catalog backend")
    actual = identity(base)
    matches = 0
    for item, predicted in zip(items, images):
        if (item["accelerator"] != selection.get("accelerator")
                or gpu not in ("none", item["accelerator"])
                or (item["runtimes"] and backend not in item["runtimes"])):
            continue
        predicted.update(logical_name=name, release=release)
        if predicted["kind"] == "oci":
            # The client is local configuration, not part of the image graph.
            from .contracts import executable_value
            managed = base.get("managed")
            if isinstance(managed, dict) and "skopeo" in managed:
                predicted["managed"]["skopeo"] = executable_value(managed["skopeo"], "skopeo")
        if identity(predicted) == actual:
            matches += 1
    if matches != 1:
        raise ValidationError("Plan image differs from the frozen Catalog binding")
