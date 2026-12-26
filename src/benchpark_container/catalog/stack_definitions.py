# SPDX-License-Identifier: Apache-2.0
"""Definition-only Catalog: source-owned, fixed recipe resolution at Init.

No registration, image acquisition, build or dependency resolution here.
The portable plan validator below is deliberately stdlib-only.
"""
from pathlib import Path, PurePosixPath
from copy import deepcopy
import re

from ..util import ValidationError, strict, sha256
from ..resource_acquisition import _relative, valid_hash

from ..stack_contract import (STACK_DIR, RECIPE_DIR, SOURCE_PREFIX, _version, _versions,
                              VERSION_FILE_ENV, BUILD_CONTEXT)
SETTINGS = ('requirements', 'setup_scripts', 'protected_packages', 'smoke_imports',
            'artifacts', 'environment', 'executables', 'image_build')




def _file(root, rel):
    _relative(rel)
    if '.git' in PurePosixPath(rel).parts:
        raise ValidationError('Git internals are not recipe assets')
    current = Path(root)
    for part in PurePosixPath(rel).parts:
        current = current / part
        if current.is_symlink():
            raise ValidationError('Symlink in recipe assets: ' + rel)
    if not current.is_file():
        raise ValidationError('Missing regular recipe asset: ' + rel)
    return current


def _fixed_files(root, declared):
    if not isinstance(declared, dict):
        raise ValidationError('file_sha256 must be a mapping')
    result = {}
    for rel, expected in declared.items():
        path = _file(root, rel)
        if sha256(path) != valid_hash(expected):
            raise ValidationError('Fixed recipe asset changed: ' + rel)
        result[rel] = path
    return result


def _yaml(root, rel):
    from .config import load_yaml_with_digest
    return load_yaml_with_digest(_file(root, rel))


def _filename(value):
    if (not isinstance(value, str) or not re.fullmatch(r'[a-zA-Z0-9][a-zA-Z0-9_.-]*\.yaml', value)):
        raise ValidationError('Software Stack definition must be one Catalog filename')
    return value




def _select_versions(components, policy, variants):
    from packaging.specifiers import SpecifierSet
    from packaging.version import Version
    from ..image_selection import choice

    if (not isinstance(components, dict) or not components or not isinstance(policy, dict)
            or not all(isinstance(k, str) for k in components)):
        raise ValidationError("Invalid Stack component declarations")
    if set(policy) - set(components):
        raise ValidationError("Benchmark requires a component absent from this build method")
    result = {}
    for name, default in sorted(components.items()):
        if not re.fullmatch(r"[a-z][a-z0-9_]*", name) or not isinstance(default, str):
            raise ValidationError("Invalid Stack component")
        rule = policy.get(name, {})
        strict(rule, ("requires", "recommends"), "Benchmark component " + name)
        required = rule.get("requires", "")
        recommended = rule.get("recommends")
        explicit = choice(variants, name + "_version")
        # Invalid unused defaults must not reappear when a user override is removed.
        try:
            if not isinstance(required, str):
                raise ValueError
            constraint = SpecifierSet(required)
            versions = [default]
            if "recommends" in rule:
                versions.append(recommended)
            if explicit != "default":
                versions.append(explicit)
            for version in versions:
                if not isinstance(version, str) or not version or version.strip() != version:
                    raise ValueError
                Version(version)
        except ValueError as err:
            raise ValidationError("Invalid Stack component version or constraint: " + name) from err
        candidates = [(explicit, "user")] if explicit != "default" else [
            (recommended, "benchmark"), (default, "stack")]
        selected = next(((v, origin) for v, origin in candidates if v and
                         Version(v) in constraint), None)
        if selected is None and explicit != "default":
            raise ValidationError(f"{name}: requested {explicit} conflicts with Benchmark {required}")
        if selected is None:
            selected = (str(constraint), "benchmark-requirement")
        result[name] = dict(required=required, recommended=recommended, default=default,
                            explicit=None if explicit == "default" else explicit,
                            selected=selected[0], origin=selected[1])
    return result


def _frozen_stack_schema(stack, selected_runtime):
    """Validate the source declaration and return the worker's build contract.

    Source schema 4 is runtime-neutral. freeze_build checks the selected
    backend's capabilities for each stage. Keep the source hash and the two
    existing wire formats for fixed and parameterized builds. A pinned
    input with no derived build has its own frozen representation.
    """
    strict(stack, ('schema_version', 'platform', 'accelerator', 'runtime', 'os_base', 'versions',
                   'version_file', 'image_build', 'file_sha256', 'components'), 'Software Stack',
           ('schema_version', 'platform', 'accelerator', 'os_base', 'image_build', 'file_sha256'))
    schema = stack['schema_version']
    if type(schema) is not int or schema not in (1, 2, 3, 4):
        raise ValidationError('Unsupported Software Stack schema')
    if not isinstance(stack['image_build'], dict):
        raise ValidationError('Software Stack image_build must be an object')
    if schema == 4:
        if 'runtime' in stack:
            raise ValidationError('Software Stack schema 4 does not allow runtime selection')
        if stack['image_build'] == {'mode': 'none'}:
            if {'version_file', 'versions', 'components'} & stack.keys() or stack['file_sha256'] != {}:
                raise ValidationError('A prebuilt Stack cannot declare build inputs or versions')
            return 4
        if ('version_file' in stack) == ('components' in stack) or 'versions' in stack:
            raise ValidationError('Software Stack schema 4 requires exactly one of version_file or components')
        if 'version_file' in stack and 'resolve_script' in stack['image_build']:
            raise ValidationError('Fixed Software Stack cannot declare a package resolution script')
        return 2 if 'version_file' in stack else 3

    # Legacy declarations are compatibility constraints, never fallback choices.
    if 'runtime' not in stack:
        raise ValidationError('Legacy Software Stack requires an explicit runtime constraint')
    runtimes = stack['runtime']
    if schema == 3 and isinstance(runtimes, list):
        if not runtimes or any(name not in ('apptainer', 'singularity') for name in runtimes):
            raise ValidationError('Invalid native SIF runtime selection')
    else:
        runtimes = [runtimes]
    if selected_runtime not in runtimes:
        raise ValidationError('Selected runtime does not match the legacy Software Stack constraint')
    return schema


def resolve_recipe(request, root, system, runtime, variants):
    from benchpark_integration.source_repository import find_source_root
    from ..image_selection import choice
    from ..image_build import freeze_build
    from ..requirements import scan_requirements
    from ..reproducibility import pin_image
    from ..contracts import container_tools
    forbidden = {'default_image', 'default_release', 'base_candidates', 'image_build',
                 'image_publish', 'image_tools', 'image_accelerator'}
    if forbidden & request.keys() or any(choice(variants, k) != 'default' for k in
                                        ('container_image', 'container_release')):
        raise ValidationError('Benchmark Recipe cannot be combined with image/build/release overrides')
    rel = _relative(request['benchmark_recipe'])
    if not rel.startswith(RECIPE_DIR) or '/' in rel[len(RECIPE_DIR):] or not rel.endswith('.yaml'):
        raise ValidationError('Benchmark Recipe must be a file under ' + RECIPE_DIR)
    repo = find_source_root(root)
    if repo is None:
        raise ValidationError('Benchmark Recipe requires a declared Apps source repository')
    recipe, recipe_hash = _yaml(root, rel)
    strict(recipe, ('schema_version', 'software_stack', 'settings', 'file_sha256', 'components'), 'Benchmark Recipe',
           ('schema_version', 'software_stack', 'file_sha256'))
    _version(recipe['schema_version'], 'Benchmark Recipe')
    ref = recipe['software_stack']
    if isinstance(ref, list):
        matches = []
        for candidate in ref:
            fields = ("platform", "accelerator", "definition", "sha256")
            strict(candidate, fields, "Software Stack candidate", fields)
            if (candidate["platform"], candidate["accelerator"]) == (system["platform"], runtime["gpu"]):
                matches.append({k: candidate[k] for k in ("definition", "sha256")})
        if len(matches) != 1:
            raise ValidationError("Expected one Stack build method for this System, found " + str(len(matches)))
        ref, = matches
    strict(ref, ('definition', 'sha256'), 'Software Stack reference', ('definition', 'sha256'))
    stack_rel = STACK_DIR + _filename(ref['definition'])
    stack, stack_hash = _yaml(repo, stack_rel)
    if stack_hash != valid_hash(ref['sha256']):
        raise ValidationError('Software Stack definition digest mismatch')
    schema = _frozen_stack_schema(stack, runtime["runtime"])
    if (stack["platform"], stack["accelerator"]) != (system["platform"], runtime["gpu"]):
        raise ValidationError('Software Stack platform/accelerator mismatch')
    if schema != 3 and ("components" in recipe or "components" in stack):
        raise ValidationError("Version requests require a parameterized Software Stack")
    if schema == 3:
        if "versions" in stack or "version_file" in stack or "resolve_script" not in stack["image_build"]:
            raise ValidationError("Parameterized Software Stack requires a package resolution script")
        selections = _select_versions(stack.get("components"), recipe.get("components", {}), variants)
        version_metadata = {"components": selections}
    elif schema == 4:
        version_metadata = {}
    elif schema == 1:
        if 'version_file' in stack or 'versions' not in stack:
            raise ValidationError('Legacy Stack requires versions metadata')
        _versions(stack['versions'])
        version_metadata = {'versions': stack['versions']}
    else:
        if 'versions' in stack or 'version_file' not in stack:
            raise ValidationError('Stack schema 2 requires one version_file, not versions metadata')
        version_metadata = {'version_file': _relative(stack['version_file'])}
    # Fixed Ubuntu builds retain their narrower base policy.
    os_base = stack['os_base']
    strict(os_base, ('uri', 'tools'), 'OS Base Image', ('uri', 'tools'))
    if not isinstance(os_base['uri'], str) or (schema not in (3, 4) and not re.fullmatch(
            r'docker://docker\.io/library/ubuntu@sha256:[0-9a-f]{64}', os_base['uri'])):
        raise ValidationError('OS Base Image must use a fixed official Ubuntu OCI digest')
    if schema in (3, 4) and not re.fullmatch(r"docker://[^\s@]+@sha256:[0-9a-f]{64}", os_base["uri"]):
        raise ValidationError("Stack requires a digest-pinned OCI base")
    container_tools(os_base['tools'])
    image = dict(os_base, managed=False, platform=stack['platform'], accelerator=stack['accelerator'])
    pin_image(image)
    if schema == 4:
        version_metadata['prebuilt'] = {key: image[key] for key in ('uri', 'platform', 'accelerator', 'tools')}
    files = _fixed_files(repo, stack['file_sha256'])
    if any(not f.startswith(STACK_DIR) for f in files):
        raise ValidationError('Software Stack build assets must stay in the definition Catalog')
    declaration = deepcopy(stack['image_build'])
    if schema in (2, 3):
        from ..image_build import validate_build_environment
        validate_build_environment(declaration.get("environment", {}))
    if schema == 3:
        import json
        expected = {k: v["selected"] for k, v in selections.items()}
        argument = json.dumps(expected, sort_keys=True, separators=(",", ":"))
        env = declaration.setdefault("environment", {})
        if "STACK_COMPONENTS" in env or "STACK_COMPONENTS" in system.get("build_environment", {}):
            raise ValidationError("STACK_COMPONENTS is fixed by Experiment resolution")
        env["STACK_COMPONENTS"] = argument
        from ..image_build import _check_commands
        declaration["checks"] = [argv + [argument] for argv in _check_commands(declaration.get("checks"))]
    if schema == 2:
        version_rel = version_metadata['version_file']
        if version_rel not in files or version_rel not in declaration.get('files', []):
            raise ValidationError('Software Stack version_file must be a fixed build file')
        path = BUILD_CONTEXT + version_rel
        env = declaration.setdefault('environment', {})
        if VERSION_FILE_ENV in env or VERSION_FILE_ENV in system.get('build_environment', {}):
            raise ValidationError('Stack version_file environment is derived, not user supplied')
        env[VERSION_FILE_ENV] = path
        from ..image_build import _check_commands
        declaration['checks'] = [argv + [path] for argv in _check_commands(declaration.get('checks'))]
    build, staged = None, {}
    if schema != 4:
        build, staged = freeze_build(declaration, repo, runtime, system.get('build_environment', {}))
        if set(files) != set(build['files']) or any(
                build['files'][name]['sha256'] != stack['file_sha256'][name] for name in files):
            raise ValidationError('Software Stack scripts/files must exactly match their fixed hashes')
    settings = recipe.get('settings', {})
    strict(settings, SETTINGS, 'Benchmark Recipe settings')
    assets = _fixed_files(root, recipe['file_sha256'])
    if any(not f.startswith('resources/') for f in assets):
        raise ValidationError('Benchmark Recipe assets must stay under resources/')
    # Recipe settings may share common Experiment resources. Every explicitly
    # selected file (including nested pip requirements) must be fixed here.
    required = set()
    for key in ('setup_scripts', 'requirements'):
        seq = settings.get(key, [])
        if not isinstance(seq, list) or any(not isinstance(x, str) for x in seq):
            raise ValidationError('Invalid Benchmark Recipe ' + key)
        required.update(seq)
    if settings.get('requirements'):
        required.update(scan_requirements(root, settings['requirements'])['files'])
    if 'artifacts' in settings:
        if not isinstance(settings['artifacts'], list) or any(not isinstance(a, dict) for a in settings['artifacts']):
            raise ValidationError('Invalid Benchmark Recipe artifacts')
        for a in settings['artifacts']:
            if 'source' in a:
                if not isinstance(a['source'], str):
                    raise ValidationError('Invalid Benchmark Recipe artifact source')
                required.add(a['source'])
    benchmark_build = None
    if 'image_build' in settings:
        if build is None:
            raise ValidationError('A prebuilt Stack must run its input image directly')
        benchmark_build, benchmark_files = freeze_build(settings['image_build'], root, runtime,
                                                       system.get('build_environment', {}))
        required.update(benchmark_build['files'])
        if any(benchmark_build['files'][name]['sha256'] != recipe['file_sha256'].get(name)
               for name in benchmark_build['files']):
            raise ValidationError('Benchmark image build files must be fixed by the Recipe')
        if any(benchmark_build['tools'].get(k) != v for k, v in build['tools'].items()):
            raise ValidationError('Benchmark image build must retain Software Stack tools')
        staged.update(benchmark_files)
    if not required <= assets.keys():
        raise ValidationError('Benchmark Recipe explicit files are not all fixed')
    recipe_repo_rel = (Path(root) / rel).relative_to(repo).as_posix()
    metadata = {'schema_version': schema,
                'definition': {'resource': SOURCE_PREFIX + stack_rel, 'sha256': stack_hash},
                'recipe': {'resource': SOURCE_PREFIX + recipe_repo_rel, 'sha256': recipe_hash},
                **version_metadata,
                'recipe_files': {('inputs/' + f): h for f, h in recipe['file_sha256'].items()}}
    staged.update({'inputs/' + f: p for f, p in assets.items()})
    result = dict(request, **settings)
    result.update(default_image=image, default_release='stack-' + stack_hash)
    # Metadata is frozen separately from the existing generic image_build.
    result.pop('benchmark_recipe')
    result.pop('image_build', None)  # optional second build is kept separately
    return result, build, benchmark_build, staged, metadata, (stack_rel, *sorted(files))
