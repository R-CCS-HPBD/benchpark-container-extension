# SPDX-License-Identifier: Apache-2.0
"""Repository paths supplied by trusted, normally installed locator providers.

Only a checkout locator is installed. Benchmark definitions remain in their
checkout and are discovered by native repository readers on each invocation.
No native Benchpark imports, configuration writes, network access, or monkey
patches are performed here.
"""
from copy import deepcopy
import importlib.metadata
import os
from pathlib import Path, PurePosixPath
import re

from .api import ExtensionError
from .support.io import read_object, unique_yaml

GROUP = 'benchpark.repositories.v1'
KINDS = {
    'experiments': ('experiments', 'experiment.py'),
    'applications': ('repos/ramble_applications', 'application.py'),
    'packages': ('repos/spack_repo/benchpark', 'package.py'),
    'systems': ('systems', 'system.py'),
}
PROVIDER_NAME = re.compile(r'^[a-z][a-z0-9]*(?:-[a-z0-9]+)*$')
FEATURE_NAME = re.compile(r'^[A-Za-z][A-Za-z0-9_-]*$')


def _points():
    points = importlib.metadata.entry_points()
    return list(points.select(group=GROUP)) if hasattr(points, 'select') else list(points.get(GROUP, ()))


def installed_providers():
    """Return explicitly installed locators, not every directory on the machine."""
    found = {}
    for ep in _points():
        if ep.name in found:
            raise ExtensionError('Duplicate repository provider: ' + ep.name)
        try:
            provider = ep.load()()
        except Exception as exc:
            raise ExtensionError('Cannot load repository provider ' + ep.name) from exc
        version = getattr(provider, 'api_version', None)
        if type(version) is not int or version != 1:
            raise ExtensionError('Unsupported repository provider API: ' + ep.name)
        found[ep.name] = provider
    return found


def registered_roots():
    return {Path(p.source_root).resolve() for p in installed_providers().values()
            if isinstance(getattr(p, 'source_root', None), str)}


def select_repository(context):
    """Resolve one explicitly feature-bound repository implementation."""
    if not isinstance(context, dict):
        raise ExtensionError('Invalid repository selection context')

    kind = context.get('kind')
    name = context.get('name')
    features = context.get('features', ())

    if kind not in KINDS or not isinstance(name, str):
        raise ExtensionError('Invalid repository selection target')
    if not isinstance(features, (tuple, list)) or not all(
            isinstance(feature, str) for feature in features):
        raise ExtensionError('Invalid repository selection features')

    selected = []
    activated = []

    for provider_name, candidate in sorted(installed_providers().items()):
        bound_features = tuple(getattr(candidate, 'features', ()) or ())
        if bound_features and set(bound_features).issubset(set(features)):
            activated.append(provider_name)

        value = candidate.handle(
            'repository_select',
            {
                'kind': kind,
                'name': name,
                'features': list(features),
            },
        )
        if value is None:
            continue
        if not isinstance(value, dict) or value.get("provider") != provider_name:
            raise ExtensionError("Repository selection owner mismatch: " + provider_name)
        if (value.get("name") != name or value.get("kind") != kind or not bound_features
                or not set(bound_features).issubset(features)
                or value.get("features") != list(bound_features)):
            raise ExtensionError("Repository selection target mismatch: " + provider_name)
        if not all(isinstance(value.get(k), str) and Path(value[k]).is_absolute()
                   for k in ("source_root", "repository", "object_root", "object_dir")):
            raise ExtensionError("Repository selection paths missing: " + provider_name)
        root = Path(value["source_root"])
        repository = Path(value["repository"])
        parent = Path(value["object_root"])
        leaf = Path(value["object_dir"])
        child = name.replace("-", "_") if kind == "packages" else name
        if (root != Path(candidate.source_root).resolve() or repository != root / KINDS[kind][0]
                or parent != repository_object_root(repository, kind) or leaf != parent / child
                or not (leaf / KINDS[kind][1]).is_file()):
            raise ExtensionError("Repository selection path mismatch: " + provider_name)
        selected.append(value)

    if len(selected) > 1:
        raise ExtensionError(
            'Ambiguous repository provider selection (%s): %s'
            % (kind, name)
        )

    if selected:
        return selected[0]

    if activated:
        raise ExtensionError(
            'No repository implementation for %s (%s) in activated provider(s): %s'
            % (name, kind, ', '.join(activated))
        )

    return None


def _directory(path):
    path = Path(path)
    if not path.is_dir() or path.is_symlink():
        raise ExtensionError('Repository directory is missing or symlinked: ' + str(path))
    return path


def repository_descriptor(path):
    """Read the same unambiguous descriptor for lookup and presentation."""
    path = _directory(path)
    descriptor = path / 'repo.yaml'
    if not descriptor.is_file() or descriptor.is_symlink():
        raise ExtensionError('Repository descriptor missing or symlinked: ' + str(descriptor))
    data = unique_yaml(descriptor.read_bytes(), str(descriptor))
    repo = data.get('repo') if isinstance(data, dict) else None
    if not isinstance(repo, dict) or not isinstance(repo.get('namespace'), str) or not repo['namespace']:
        raise ExtensionError('Invalid repository descriptor: ' + str(descriptor))
    if not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.-]*", repo["namespace"]):
        raise ExtensionError("Invalid repository namespace: " + str(descriptor))
    return repo


def repository_object_root(path, kind):
    """Inspect native layout without importing any application/experiment code."""
    path = Path(path)
    descriptor = path / "repo.yaml"
    repo = repository_descriptor(path)
    default = 'packages' if kind == 'packages' else ''
    sub = repo.get('subdirectory', default)
    if not isinstance(sub, str) or Path(sub).is_absolute() or '..' in PurePosixPath(sub).parts:
        raise ExtensionError('Unsafe repository subdirectory: ' + str(descriptor))
    current = path
    for part in PurePosixPath(sub).parts:
        current = _directory(current / part)
    return current


def repository_names(path, kind):
    current = repository_object_root(path, kind)
    filename = KINDS[kind][1]
    result = set()
    for child in sorted(current.iterdir()):
        if child.is_symlink():
            raise ExtensionError('Repository object symlink is not supported: ' + str(child))
        if child.is_dir() and (child / filename).is_file():
            if (child / filename).is_symlink():
                raise ExtensionError('Repository definition symlink: ' + str(child / filename))
            result.add(child.name.replace('-', '_') if kind == 'packages' else child.name)
    return result


class RepositoryProvider:
    api_version = 1

    def __init__(self, source_root, name, baseline=None, display_name=None, features=()):
        path = Path(source_root)
        if not path.is_absolute():
            raise ExtensionError('Installed repository locator must use an absolute checkout path')
        if not isinstance(name, str) or not PROVIDER_NAME.fullmatch(name):
            raise ExtensionError('Invalid repository provider name: ' + str(name))
        self.source_root = str(path)
        self.name = name
        self.baseline = baseline or {}
        if display_name is not None and (
                not isinstance(display_name, str) or not display_name.strip() or not display_name.isprintable()):
            raise ExtensionError('Invalid repository display name')
        self.display_name = display_name.strip() if isinstance(display_name, str) else name
        if isinstance(features, str):
            features = (features,)
        if not isinstance(features, (tuple, list)) or not all(
                isinstance(feature, str) and FEATURE_NAME.fullmatch(feature)
                for feature in features):
            raise ExtensionError('Invalid repository activation features')
        self.features = tuple(sorted(set(features)))

    def paths(self):
        root = _directory(self.source_root)
        result = {}
        for kind, (rel, _) in KINDS.items():
            path = root / rel
            # Experiment and Application repositories are required. The others
            # remain optional, e.g. a container-only application needs no build.
            if kind in ('experiments', 'applications') or path.exists() or path.is_symlink():
                current = root
                for part in Path(rel).parts:
                    current = _directory(current / part)
                repository_names(path, kind)
                result[kind] = str(path.resolve())
        return result

    def handle(self, event, context):
        if event == 'repository_accounting':
            from .accounting import additions
            return additions(self, context)
        if event == 'repository_binding':
            kind = context.get('kind')
            namespace = context.get('namespace')
            name = context.get('name')
            if kind != 'experiments' or not isinstance(namespace, str) or not isinstance(name, str):
                raise ExtensionError('Invalid qualified repository request')
            if not self.features:
                return None
            paths = self.paths()
            if kind not in paths:
                return None
            repo_path = Path(paths[kind])
            object_root = repository_object_root(repo_path, kind)
            # Match the actual, validated repository descriptor, never a
            # constructed provider name (which is not a stable namespace).
            if namespace != repository_descriptor(repo_path)['namespace']:
                return None
            names = repository_names(repo_path, kind)
            if name not in names:
                raise ExtensionError('Qualified repository object missing: ' + namespace + '.' + name)
            object_dir = object_root / name
            return {
                'provider': self.name,
                'display_name': self.display_name,
                'kind': kind,
                'namespace': namespace,
                'name': name,
                'repository': str(repo_path.resolve()),
                'object_root': str(object_root.resolve()),
                'object_dir': str(object_dir.resolve()),
                'source_root': str(Path(self.source_root).resolve()),
                'features': list(self.features),
            }
        if event == 'repository_select':
            kind = context.get('kind')
            name = context.get('name')
            requested = context.get('features', ())
            if kind not in KINDS or not isinstance(name, str):
                raise ExtensionError('Invalid repository selection request')
            if not isinstance(requested, (tuple, list)) or not all(
                    isinstance(feature, str) for feature in requested):
                raise ExtensionError('Invalid repository selection features')
            # A repository without activation features remains an ordinary
            # external repository and never overrides a native object.
            if not self.features or not set(self.features).issubset(set(requested)):
                return None
            paths = self.paths()
            if kind not in paths:
                return None
            repo_path = Path(paths[kind])
            if name not in repository_names(repo_path, kind):
                return None
            parent = repository_object_root(repo_path, kind)
            object_name = name.replace('-', '_') if kind == 'packages' else name
            object_dir = parent / object_name
            filename = KINDS[kind][1]
            if not (object_dir / filename).is_file():
                return None
            return {
                'provider': self.name,
                'display_name': self.display_name,
                'kind': kind,
                'name': name,
                'repository': str(repo_path.resolve()),
                'object_root': str(parent.resolve()),
                'object_dir': str(object_dir.resolve()),
                'source_root': str(Path(self.source_root).resolve()),
                'features': list(self.features),
            }

        if event == 'repository_list_group':
            kind = context['kind']
            if kind not in ('benchmarks', 'experiments'):
                return None
            paths = self.paths()
            if 'experiments' not in paths:
                return None
            names = repository_names(Path(paths['experiments']), 'experiments')
            # Namespace-aware Benchpark displays `namespace.experiment` while
            # the legacy UI shows `experiment`.  Only claim namespaced entries
            # from this provider's actual repo.yaml namespace.  Do not claim
            # identically named objects from a different registered repository.
            namespace = repository_descriptor(paths['experiments'])['namespace']
            native_benchmarks = context.get('native_benchmarks', ())
            if not isinstance(native_benchmarks, (tuple, list)) or not all(
                    isinstance(name, str) for name in native_benchmarks):
                raise ExtensionError('Invalid native benchmark provenance')
            native_benchmarks = set(native_benchmarks)
            items = []
            for item in context['collection']:
                benchmark = item.split('+', 1)[0] if kind == 'experiments' else item
                # Same logical name may intentionally have Native and feature-
                # bound implementations. Listing remains logical: the provider
                # groups only objects that are external-only, while request-time
                # repository_select chooses the alternate same-name provider.
                if '.' in benchmark:
                    repo_namespace, short_name = benchmark.rsplit('.', 1)
                    if repo_namespace == namespace and short_name in names:
                        items.append(item)
                elif benchmark in names and benchmark not in native_benchmarks:
                    items.append(item)
            # Display a short, copyable command while preserving the exact
            # qualified entry as the accounting identity.  Selection is still
            # performed by the user's explicit feature variants, not display.
            result = {'label': self.display_name, 'items': items}
            if kind == 'experiments' and self.features:
                display = {}
                for item in items:
                    head, marker, options = item.partition('+')
                    if head.startswith(namespace + '.'):
                        head = head[len(namespace) + 1:]
                    readable = head + (marker + options if marker else '')
                    for feature in self.features:
                        # A positive flag is a required explicit request, not
                        # part of the repository name or an implied default.
                        if '+' + feature not in readable.split():
                            readable += ' +' + feature
                    display[item] = readable
                result['display'] = display
            return result
        if event == 'repository_entries':
            kind = context['kind']
            entries = deepcopy(context['entries'])
            paths = self.paths()
            if kind not in paths:
                return entries
            repo_path = Path(paths[kind])
            parent = repository_object_root(repo_path, kind)
            names = repository_names(repo_path, kind)
            seen = {name: Path(directory).resolve() for name, directory in entries}
            for name in sorted(names):
                if name in seen:
                    if seen[name] != parent:
                        # Feature-bound repositories may intentionally provide
                        # another implementation of an existing logical
                        # benchmark. The normal listing keeps one logical name;
                        # request-time provider selection chooses the
                        # implementation.
                        if self.features and kind != 'systems':
                            continue
                        raise ExtensionError('Repository name collision (%s): %s' % (kind, name))
                else:
                    entries.append([name, str(parent)])
            return entries
        if event != 'repositories':
            raise ExtensionError('Unsupported repository event: ' + str(event))
        data = deepcopy(context['repositories'])
        base = Path(context['config_dir']).resolve()
        if not isinstance(data, dict) or not data:
            raise ExtensionError('Native Benchpark repository configuration is missing')
        paths = self.paths()
        for kind, external in paths.items():
            values = data.get(kind, [])
            if not isinstance(values, list) or not all(isinstance(v, str) for v in values):
                raise ExtensionError('Native repository group must be a list: ' + kind)
            target = Path(external)
            external_names = repository_names(target, kind)
            existing = [(base / Path(v).expanduser()).resolve() for v in values]
            # Preserve native ordering and reject ambiguity; an already listed
            # identical path is reused, never appended twice.
            for path in existing:
                if path == target:
                    continue
                overlap = external_names & repository_names(path, kind)
                if overlap:
                    # Feature-bound Experiment/Application/Package repositories
                    # may intentionally shadow the same logical benchmark.
                    # Systems remain unique and unconditionally fail closed.
                    if not self.features or kind == 'systems':
                        raise ExtensionError('Repository name collision (%s): %s; %s and %s' %
                                             (kind, ', '.join(sorted(overlap)), path, target))
            if target not in existing:
                # Relative strings work with Benchpark versions whose resolver
                # only returns a path for relative configuration entries.
                data[kind] = values + [os.path.relpath(target, base)]
        return data


class SystemRepositoryProvider(RepositoryProvider):
    """Expose one Systems repository. Base classes resolve but are not selectable."""

    def __init__(self, source_root, name, display_name, base_classes):
        super().__init__(source_root, name, display_name=display_name)
        self.base_classes = frozenset(base_classes)

    def paths(self):
        path = _directory(self.source_root) / 'systems'
        names = repository_names(path, 'systems')
        if not self.base_classes < names:
            raise ExtensionError('Missing System base class or no concrete Systems')
        return {'systems': str(path.resolve())}


def from_locator(filename):
    data = read_object(Path(filename), "installed repository locator")
    if (type(data.get("schema_version")) is not int or data["schema_version"] != 1
            or not isinstance(data.get("source_root"), str) or not isinstance(data.get("name"), str)):
        raise ExtensionError("Invalid installed repository locator")
    root, name = data["source_root"], data["name"]
    label = data.get("display_name")
    if data.get("kind") == "benchpark-system-locator":
        bases = data.get("base_classes")
        if (not isinstance(label, str) or not isinstance(bases, list)
                or not all(isinstance(b, str) and b for b in bases) or len(bases) != len(set(bases))):
            raise ExtensionError("Invalid system locator")
        return SystemRepositoryProvider(root, name, label, bases)
    if data.get("kind") != "benchpark-repository-locator" or not isinstance(data.get("baseline", {}), dict):
        raise ExtensionError("Invalid installed repository locator")
    features = data.get("features", [])
    if (not isinstance(features, list) or not all(isinstance(f, str) for f in features)
            or len(features) != len(set(features))):
        raise ExtensionError("Invalid repository activation features")
    return RepositoryProvider(root, name, data.get("baseline"), label, features)
