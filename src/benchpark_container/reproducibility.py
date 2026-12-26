# SPDX-License-Identifier: Apache-2.0
"""Public, side-effect-free declaration validator used by init and CI/manual.

Static validation reads declared files but neither downloads nor installs. It
never claims that the target Base environment was actually built or executed.
"""
import argparse
import json
from pathlib import Path
import sys
from urllib.parse import urlparse, unquote

from .requirements import scan_requirements
from .reproducibility_rules import (RULESET_VERSION, ReproducibilityError,
    fixed_hash, validate_model_artifacts, validate_additions)
from .util import ValidationError, check_no_secrets, direct_oci_reference, sha256, inside, strict_json


def pin_image(value):
    """Validate a concrete System selection, preserving a local SIF's identity."""
    if not isinstance(value, dict) or not isinstance(value.get('uri'), str):
        raise ValidationError('image requires a URI string')
    check_no_secrets(value)
    if isinstance(value.get('managed'), dict):
        from .image_store import verify_managed
        verify_managed(value)
        return dict(value)
    uri = value['uri']
    result = {'uri': uri, 'platform': value.get('platform', 'unverified')}
    if 'accelerator' in value:
        result['accelerator'] = value['accelerator']
    if uri.startswith('file://'):
        parsed = urlparse(uri)
        if parsed.netloc or '?' in uri or '#' in uri or any(c in uri for c in '\r\n\t'):
            raise ValidationError('Local SIF must be file:///absolute.sif without host/query/fragment')
        path = Path(unquote(parsed.path))
        if not path.is_absolute() or not path.is_file():
            raise ValidationError('Local SIF must be an existing absolute file')
        value_hash = value.get('sha256', value.get('sif_sha256'))
        if value_hash is not None:
            fixed_hash(value_hash, 'image.sha256')
        actual = sha256(path)
        source = str(path.resolve())
        if (value.get("kind", "sif") != "sif" or value.get("source", source) != source
                or value.get("sha256", actual) != actual or value.get("sif_sha256", actual) != actual):
            raise ValidationError('SIF hash, kind or source does not match declaration')
        result.update(kind='sif', source=source, sif_sha256=actual,
                      origin=value.get('origin', 'not-recorded'))
    else:
        ref = direct_oci_reference(value)
        result.update(kind="oci", digest=ref.partition("@")[2])
    return result


def bind_download(a, variants):
    """Share the public source and identity rules of Init and static validation."""
    from .artifact_mapping import expand_variant_template
    b = dict(a)
    if any(k in a for k in ("source", "root", "path", "artifact")) or a.get("readonly", True) is not True:
        raise ValidationError("Acquired inputs are read-only and cannot also use local mappings")
    from .resource_acquisition import validate_source
    source = validate_source(a["acquire"])
    if source["type"] == "https":
        if a.get("sha256", source["sha256"]) != source["sha256"]:
            raise ValidationError("Acquired input hash differs from source declaration")
        b["sha256"] = source["sha256"]
    else:
        declared_revision = expand_variant_template(a.get("revision", source["revision"]), variants,
                                                    field="Artifact revision")
        if declared_revision != source["revision"]:
            raise ValidationError("Acquired input revision differs from source declaration")
        b["revision"] = source["revision"]
    b.update(readonly=True, location="download")
    return b


def validate_resolved_inputs(source_root, requirements, artifacts, variants, inventory):
    """Bind staged source declarations to the inventory measured by this caller."""
    fixed = []
    for a in artifacts:
        if not isinstance(a, dict):
            raise ValidationError("Invalid artifact resource")
        if a.get("location") == "resource" or "source" in a:
            name = a.get("resource")
            if (a.get("location") != "resource" or not isinstance(a.get("source"), str)
                    or not isinstance(name, str) or name != "inputs/" + str(Path(a["source"]))
                    or name not in inventory or inventory[name] != a.get("sha256")):
                raise ValidationError("Missing or inconsistent artifact resource")
            # The original declaration is retained in the plan. Pass the
            # measured digest to model validation without reopening the file.
            a = dict(a)
            del a["source"]
        fixed.append(a)
    return validate_inputs(source_root, requirements, fixed, variants)


def validate_inputs(source_root, requirements, artifacts=(), variants=None):
    """Shared static checks after image selection; no Base environment required."""
    root = Path(source_root).resolve()
    if not root.is_dir():
        raise ValidationError('Experiment source_root must be an existing directory')
    if not isinstance(artifacts, (list, tuple)):
        raise ValidationError("artifacts must be a list")
    if variants is not None and not isinstance(variants, dict):
        raise ValidationError("variants must be an object")
    checked_artifacts = []
    for artifact in artifacts:
        if not isinstance(artifact, dict) or not isinstance(artifact.get("kind"), str) or not artifact["kind"]:
            raise ValidationError("Expected artifact object with kind")
        check_no_secrets(artifact)
        a = dict(artifact)
        if "acquire" in a:
            a = bind_download(a, variants or {})
        if "sha256" in a:
            from .resource_acquisition import valid_hash
            valid_hash(a["sha256"])
        if "source" in a:
            if not isinstance(a["source"], str):
                raise ValidationError("Artifact source must be a path")
            path = inside(root, a["source"])
            if not path.is_file():
                raise ValidationError("Artifact source must be an existing regular file")
            actual = sha256(path)
            if a.get("sha256", actual) != actual:
                raise ValidationError("Artifact source checksum mismatch: " + a.get("name", "unnamed"))
            a["sha256"] = actual
        checked_artifacts.append(a)
    req = scan_requirements(root, requirements)
    models = validate_model_artifacts(checked_artifacts, variants)
    return {'ruleset_version': RULESET_VERSION, 'status': 'passed-static-validation',
            'requirements': req, 'models': models,
            'pending': ['dependency-resolution-in-selected-base',
                        'base-version-conflict-check', 'mounted-artifact-verification']}


def validate_request(request, relative_to=None):
    """A data-only CI request; never executes system.py/experiment.py."""
    if not isinstance(request, dict):
        raise ValidationError('Validation input must be an object')
    allowed = {'schema_version', 'source_root', 'image', 'requirements', 'artifacts', 'variants'}
    if (set(request) - allowed or type(request.get("schema_version")) is not int
            or request["schema_version"] != 1):
        raise ValidationError('Unsupported validation request schema/fields')
    check_no_secrets(request)
    if not isinstance(request.get("source_root", "."), str) or not request.get("source_root", ".").strip():
        raise ValidationError("Invalid source_root")
    if not isinstance(request.get("variants", {}), dict):
        raise ValidationError("variants must be an object")
    root = Path(request.get("source_root", "."))
    if not root.is_absolute():
        root = Path(relative_to or '.') / root
    image = pin_image(request.get('image'))
    result = validate_inputs(root, request.get('requirements', []),
                             request.get('artifacts', []), request.get('variants', {}))
    return dict(result, image=image)


def validate_saved_plan(path, resources):
    """Re-check a generated plan and its immutable resources without modifying it."""
    path, resources = Path(path), Path(resources).resolve()
    plan = strict_json(path.read_text(encoding='utf-8'))
    from .planning import validate_plan_version
    validate_plan_version(plan)
    check_no_secrets(plan)
    inventory = plan.get("resources")
    if not isinstance(inventory, dict) or "runtime.pyz" not in inventory:
        raise ValidationError("Missing runtime resource in plan")
    scripts = plan.get("setup_scripts", [])
    if not isinstance(scripts, list) or any(
            not isinstance(name, str) or not name.startswith("inputs/") or name not in inventory
            or Path(name).suffix not in (".sh", ".bash") for name in scripts):
        raise ValidationError("Invalid setup script resource")
    if (not isinstance(plan.get("artifacts"), list) or not isinstance(plan.get("requirements"), list)
            or not isinstance(plan.get("parameters"), dict)):
        raise ValidationError("Missing artifact, requirements or parameter declarations")
    for relative, expected in inventory.items():
        if not isinstance(relative, str) or relative != str(Path(relative)):
            raise ValidationError("Invalid resource path")
        item = inside(resources, relative, must_exist=True)
        if (item.is_symlink() or item.resolve() != item or not item.is_file()
                or sha256(item) != expected):
            raise ValidationError('Fixed resource changed: ' + relative)
    # Includes and constraints must remain pinned in the staged input set.
    requested = []
    for item in plan['requirements']:
        if not isinstance(item, str) or not item.startswith('inputs/') or item not in inventory:
            raise ValidationError('Unsupported staged requirements location')
        requested.append(item[len('inputs/'):])
    image = pin_image(plan['base'])
    source_root = resources / "inputs" if any(k.startswith("inputs/") for k in inventory) else resources
    result = validate_resolved_inputs(source_root, requested, plan['artifacts'],
        {k: v if isinstance(v, list) else [v] for k, v in plan['parameters'].items()}, inventory)
    for name, checksum in result["requirements"]["files"].items():
        if inventory.get("inputs/" + name) != checksum:
            raise ValidationError("Missing requirements resource: " + name)
    if result['requirements']['pins'] != plan.get('requirement_pins'):
        raise ValidationError('Recorded pins differ from the staged requirements')
    return dict(result, image=image, plan=str(path))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument('--request', type=Path, help='JSON declaration for CI (paths relative to this file)')
    modes.add_argument('--plan', type=Path, help='Generated container.json or concrete execution plan')
    modes.add_argument('--image', help='Fixed image URI for direct checks')
    modes.add_argument('--pip-report', type=Path, help='Saved pip dry-run report; no installation')
    parser.add_argument('--pins', type=Path, help='JSON {package: [exact versions]}, with --pip-report')
    parser.add_argument('--base-inventory', type=Path, help='Saved Base inventory or environment.json, with --pip-report')
    parser.add_argument('--resources', type=Path, help='Staged resources, required with --plan')
    parser.add_argument('--source-root', type=Path)
    parser.add_argument('-r', '--requirements', action='append', default=[])
    parser.add_argument('--model-revision', help='Optional full immutable model commit to check')
    args = parser.parse_args(argv)
    if args.pip_report and (not args.pins or not args.base_inventory):
        parser.error('--pip-report requires --pins and --base-inventory')
    if not args.pip_report and (args.pins or args.base_inventory):
        parser.error('--pins/--base-inventory are only valid with --pip-report')
    if args.plan and not args.resources:
        parser.error('--plan requires --resources')
    if not args.plan and args.resources:
        parser.error('--resources is only valid with --plan')
    if not args.image and (args.source_root or args.requirements or args.model_revision):
        parser.error('--source-root/-r/--model-revision are only valid with --image')
    try:
        if args.pip_report:
            from packaging.version import Version, InvalidVersion
            def equal(left, right):
                try:
                    return Version(left) == Version(right)
                except InvalidVersion:
                    return left == right
            base = strict_json(args.base_inventory.read_text(encoding='utf-8'))
            if not isinstance(base, dict):
                raise ValidationError("Expected Base inventory object")
            base = base.get('base', base)
            result = validate_additions(
                strict_json(args.pip_report.read_text(encoding='utf-8')),
                strict_json(args.pins.read_text(encoding='utf-8')),
                base['packages'], version_equal=equal)
        elif args.request:
            request = strict_json(args.request.read_text(encoding='utf-8'))
            result = validate_request(request, args.request.parent)
        elif args.plan:
            result = validate_saved_plan(args.plan, args.resources)
        else:
            artifacts = ([{'name': 'model', 'kind': 'model', 'revision': args.model_revision}]
                         if args.model_revision is not None else [])
            result = validate_request({'schema_version': 1, 'image': {'uri': args.image},
                'source_root': str(args.source_root or Path.cwd()),
                'requirements': args.requirements, 'artifacts': artifacts})
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0
    except (ValueError, OSError, KeyError, TypeError) as error:
        result = {'ruleset_version': RULESET_VERSION, 'status': 'failed',
                  'code': getattr(error, 'code', 'DECLARATION_INVALID'), 'error': str(error),
                  'details': getattr(error, 'details', {})}
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
