# SPDX-License-Identifier: Apache-2.0
"""Portable, data-only Stack contract; no Catalog/source/YAML imports."""
import re
from .util import ValidationError, strict, check_no_secrets
from .resource_acquisition import _relative, valid_hash

STACK_DIR = 'shared/container/software-stacks/'
RECIPE_DIR = 'resources/container/recipes/'
SOURCE_PREFIX = 'benchmark-source/repository/'
VERSION_FILE_ENV = 'STACK_VERSION_FILE'
BUILD_CONTEXT = '/bpce-build/context/'
STACK_SELECTOR = 'stack_recipe'

def _version(value, label):
    if type(value) is not int or value != 1:
        raise ValidationError('Unsupported ' + label + ' schema')


def _versions(value):
    if (not isinstance(value, dict) or not value or any(
            not isinstance(k, str) or not k or not isinstance(v, str) or not v.strip()
            for k, v in value.items())):
        raise ValidationError('Software Stack versions must be explicit nonempty strings')
    check_no_secrets(value)
    return value


def validate_frozen_stack(spec):
    """Portable validation; no source repository, YAML or network required."""
    value = spec['software_stack']
    strict(value, ('schema_version', 'definition', 'recipe', 'versions', 'version_file', 'recipe_files', 'components', 'prebuilt'), 'frozen Software Stack',
           ('schema_version', 'definition', 'recipe', 'recipe_files'))
    version = value['schema_version']
    if type(version) is not int or version not in (1, 2, 3, 4):
        raise ValidationError('Unsupported frozen Software Stack schema')
    if (version == 4) != ('prebuilt' in value):
        raise ValidationError('Prebuilt image marker does not match frozen Stack version')
    if version != 3 and "components" in value:
        raise ValidationError("Unexpected parameterized Stack request")
    if version == 3:
        import json
        build = spec.get("image_build", {})
        components = value.get("components")
        if not isinstance(components, dict) or not components or not build.get("resolve_script"):
            raise ValidationError("Incomplete parameterized Stack request")
        expected = {}
        for name, item in components.items():
            strict(item, ("required", "recommended", "default", "explicit", "selected", "origin"),
                   "requested component", ("required", "default", "selected", "origin"))
            expected[name] = item["selected"]
        argument = json.dumps(expected, sort_keys=True, separators=(",", ":"))
        if build["environment"].get("STACK_COMPONENTS") != argument or not build["checks"] or any(
                argv[-1] != argument for argv in build["checks"]):
            raise ValidationError("Component selection differs between build and checks")
    elif version == 4:
        base = spec.get('base', {})
        if ({'version_file', 'versions'} & value.keys()
                or {'image_build', 'benchmark_image_build'} & spec.keys()
                or not re.fullmatch(r'docker://[^\s@]+@sha256:[0-9a-f]{64}', base.get('uri', ''))
                or value['prebuilt'] != {k: base.get(k) for k in ('uri', 'platform', 'accelerator', 'tools')}):
            raise ValidationError('Invalid frozen prebuilt Stack or unexpected build')
    elif version == 1:
        if 'version_file' in value or 'versions' not in value:
            raise ValidationError('Legacy Stack requires versions metadata')
        _versions(value['versions'])
    else:
        if 'versions' in value or 'version_file' not in value:
            raise ValidationError('Stack schema 2 requires one version_file, not versions metadata')
        rel = _relative(value['version_file'])
        build = spec.get('image_build', {})
        path = BUILD_CONTEXT + rel
        if (not rel.startswith(STACK_DIR) or rel not in build.get('files', {})
                or build.get('environment', {}).get(VERSION_FILE_ENV) != path
                or not build.get('checks')
                or any(not argv or argv[-1] != path for argv in build['checks'])):
            raise ValidationError('Software Stack version_file must bind construction and validation')
    resources = spec.get('resources', {})
    for key in ('definition', 'recipe'):
        ref = value[key]
        strict(ref, ('resource', 'sha256'), 'frozen definition reference', ('resource', 'sha256'))
        _relative(ref['resource'])
        if resources.get(ref['resource']) != valid_hash(ref['sha256']):
            raise ValidationError('Frozen definition is not bound to source resources: ' + key)
    if not value['definition']['resource'].startswith(SOURCE_PREFIX + STACK_DIR):
        raise ValidationError('Invalid frozen Stack resource')
    recipe_resource = value['recipe']['resource']
    if not recipe_resource.startswith(SOURCE_PREFIX + 'experiments/') or '/' + RECIPE_DIR not in recipe_resource or not recipe_resource.endswith('.yaml'):
        raise ValidationError('Invalid frozen Benchmark Recipe resource')
    base = spec.get('base', {})
    if (base.get('release') != 'stack-' + value['definition']['sha256']
            or (version != 4 and 'image_build' not in spec) or 'image_publish' in spec
            or base.get('accelerator') != spec.get('runtime', {}).get('gpu')
            or base.get('kind') != 'oci' or base.get('digest') != base.get('uri', '').split('@')[-1]
            or (version not in (3, 4) and not re.fullmatch(
                r'docker://docker\.io/library/ubuntu@sha256:[0-9a-f]{64}', base.get('uri', '')))):
        raise ValidationError('Frozen Software Stack has no matching fixed OS/build contract')
    if not isinstance(value['recipe_files'], dict):
        raise ValidationError('Frozen recipe_files must be a mapping')
    for name, digest in value['recipe_files'].items():
        _relative(name)
        if not name.startswith('inputs/resources/') or resources.get(name) != valid_hash(digest):
            raise ValidationError('Frozen Benchmark Recipe resource mismatch: ' + name)
    if 'benchmark_image_build' in spec:
        build = spec['benchmark_image_build']
        from .image_build import validate_frozen_build
        validate_frozen_build(build, resources, spec['runtime'])
        if any(build['tools'].get(k) != v for k, v in spec['image_build']['tools'].items()):
            raise ValidationError('Benchmark image build must retain Software Stack tools')
        if any(value['recipe_files'].get(item['resource']) != item['sha256'] for item in build['files'].values()):
            raise ValidationError('Benchmark image build is not bound to Recipe files')
    return value
