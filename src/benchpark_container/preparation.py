# SPDX-License-Identifier: Apache-2.0
"""Container-side environment preparation orchestrated from the host.

The host only launches the declared container runtime.  Every software action
below executes *inside the Common Base container* using the Base's declared
Bash and any tools needed by the declared work. The extension does not inject
Python, pip, a resolver, a
package-manager binary, or a venv bootstrap.
"""
import hashlib
from contextlib import ExitStack
import locale
import json
import os
from pathlib import Path, PurePosixPath
import re
import signal
import subprocess
import time

from .util import ValidationError, atomic_json, strict_json
from .backends.base import command_scope, prepared_command
from .reproducibility_rules import (
    ReproducibilityError, canonical, base_inventory, distribution_inventory, pin_inventory, protected_names)
from .contracts import (base_tools, container_tools, executable_value, validate_targets,
                        validate_preparation, validate_environment, DEPENDENCY_POLICY, ROOT, INPUTS,
                        PYTHON_PREFIX, TOOLS_PREFIX, WORK)
from .artifacts import tree_identity


class EnvironmentBuildError(RuntimeError):
    def __init__(self, message, code="ENVIRONMENT_BUILD_FAILED", details=None):
        self.code = code
        self.details = details or {}
        super().__init__(message)


_INSPECT = r'''
import csv, hashlib, importlib, importlib.metadata, io, json, os, re, site, sys, pathlib
sys.dont_write_bytecode = True
def canonical(n): return re.sub(r"[-_.]+", "-", n).lower()
def fhash(path):
    h=hashlib.sha256()
    with open(path,"rb") as f:
        for b in iter(lambda:f.read(1024*1024),b""): h.update(b)
    return h.hexdigest()
modules=json.loads(sys.argv[1])
mode=sys.argv[2]
search=None
pth=[]
bins=[]
if mode!="environment":
    root=pathlib.Path(sys.argv[3]).resolve(strict=True)
    if not root.is_dir(): raise ValueError("private prefix must be a directory")
    def walk_error(error): raise error
    sites=set()
    for directory, dirs, files in os.walk(root, onerror=walk_error):
        here=pathlib.Path(directory)
        for entry in dirs + files:
            child=here/entry
            if child.is_symlink() and root not in child.resolve().parents:
                raise ValueError("link outside private prefix")
            if entry.endswith(".pth"): pth.append(str(child))
            if entry.endswith(".dist-info"):
                if child.is_symlink() or not child.is_dir():
                    raise ValueError("invalid distribution metadata directory")
                sites.add(str(here))
        if "bin" in dirs: bins.append(str(here/"bin"))
    search=sorted(sites)
    bins.sort()
    pth.sort()
dists=importlib.metadata.distributions() if search is None else importlib.metadata.distributions(path=search)
packages={}
items=[]
for d in dists:
    n=d.metadata.get("Name")
    if search is not None and (not n or not d.version):
        raise ValueError("incomplete distribution metadata")
    if not n: continue
    name=canonical(n); version=str(d.version)
    packages.setdefault(name,version)
    if search is not None:
        hashes=[]
        # Some importlib versions filter nonexistent files. Read the
        # original wheel inventory before checking coverage and scope.
        record=d.read_text("RECORD")
        if not record: raise ValueError("missing distribution file list")
        listed=set()
        for row in csv.reader(io.StringIO(record, newline=""), strict=True):
            if len(row)!=3 or not row[0]: raise ValueError("invalid distribution file list")
            if row[0] in listed: raise ValueError("duplicate path in distribution file list")
            listed.add(row[0])
        for f in sorted(listed):
            p=pathlib.Path(d.locate_file(f)).resolve()
            if root not in p.parents: raise ValueError("file outside private prefix")
            if not p.is_file(): raise ValueError("distribution has a missing file")
            hashes.append(str(f)+"\0"+fhash(p))
        h=hashlib.sha256("\n".join(hashes).encode()).hexdigest()
        items.append({"name":name,"version":version,"content_sha256":h})
loaded={}
if mode=="environment":
    for name in modules:
        m=importlib.import_module(name)
        p=os.path.realpath(m.__file__) if getattr(m,"__file__",None) else None
        loaded[name]={"file":p,"file_sha256":fhash(p) if p and os.path.isfile(p) else None,
                      "version":str(getattr(m,"__version__","unknown"))}
paths=[]
for p in list(site.getsitepackages())+list(sys.path):
    if p and os.path.isdir(p) and os.path.basename(p) in ("site-packages","dist-packages"):
        p=os.path.realpath(p)
        if p not in paths: paths.append(p)
print(json.dumps({"python":sys.version,"executable":sys.executable,"prefix":sys.prefix,
                  "packages":packages,"distributions":sorted(items,key=lambda x:(x["name"],x["version"])),
                  "imports":loaded,"site_paths":paths,"path":os.environ.get("PATH",""),
                  "pythonpath":os.environ.get("PYTHONPATH", ""), "pythonhome":os.environ.get("PYTHONHOME", ""),
                  "python_version":list(sys.version_info[:3]),
                  "prefix_sites":search or [], "prefix_bins":bins, "pth_files":pth}))
'''



class _SessionPreparationPort:
    """Adapt the existing preparation command contract to one session."""

    def __init__(self, session, evidence_name="preparation-session"):
        self.session = session
        self.evidence_name = evidence_name

    def run(self, command, timeout, environment, pwd, log, check, **options):
        try:
            # ExecutionRequest carries only strings. Match the ordinary
            # backend conversion of already validated numeric declarations.
            values = {k: str(v) for k, v in (environment or {}).items()}
            proc = self.session.run(command, timeout, values, pwd,
                                    merge_output=log is not None, **options)
        except subprocess.TimeoutExpired as error:
            if log is not None:
                Path(log).write_bytes((error.output or b"") +
                                      (error.stderr or b""))
            raise
        if log is not None:
            Path(log).write_bytes(proc.stdout + proc.stderr)
            stdout = stderr = None
        else:
            def decode(data):
                return data.decode(locale.getpreferredencoding(False)).replace(
                    "\\r\\n", "\\n").replace("\\r", "\\n")
            stdout, stderr = decode(proc.stdout), decode(proc.stderr)
        result = subprocess.CompletedProcess(list(command), proc.returncode,
                                             stdout, stderr)
        if check and result.returncode:
            result.check_returncode()
        return result, list(command)


def _session_evidence(rt):
    if isinstance(rt, _SessionPreparationPort):
        return {"execution_scope": "container-session-command",
                "session_command": "%s/%d.command.json"
                                   % (rt.evidence_name, rt.session.index)}
    return {}


def _container_run(rt, image, scratch, inputs, mounts, command, timeout,
                   environment=None, pwd=WORK, log=None, check=False, **options):
    """Launch one command through the container runtime; never execute it natively."""
    if isinstance(rt, _SessionPreparationPort):
        return rt.run(command, timeout, environment, pwd, log, check, **options)
    argv = rt.argv(image, scratch, inputs, mounts, command, environment, pwd=pwd)
    stream = open(log, 'wb') if log is not None else None
    try:
        with prepared_command(rt, argv) as prepared:
            with subprocess.Popen(prepared.argv, stdout=stream or subprocess.PIPE,
                                  stderr=subprocess.STDOUT if stream else subprocess.PIPE,
                                  text=stream is None, env=prepared.host_environment, start_new_session=True) as child:
                try:
                    stdout, stderr = child.communicate(timeout=timeout)
                except BaseException as error:
                    try:
                        os.killpg(child.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    stdout, stderr = child.communicate()
                    if isinstance(error, subprocess.TimeoutExpired):
                        error.stdout, error.stderr = stdout, stderr
                    raise
                proc = subprocess.CompletedProcess(argv, child.returncode, stdout, stderr)
                prepared.report_outcome(proc.returncode, "COMPLETED" if proc.returncode == 0 else "FAILED")
    finally:
        if stream is not None:
            stream.close()
    if check and proc.returncode:
        raise subprocess.CalledProcessError(proc.returncode, argv,
            output=getattr(proc, 'stdout', None), stderr=getattr(proc, 'stderr', None))
    return proc, argv


def _capture(rt, image, scratch, inputs, mounts, command, timeout, environment, stem,
             require_json=False, check=True, pwd=WORK):
    stem = Path(stem)
    evidence = [stem.with_suffix('.command.json'), stem.with_suffix('.stdout.log'),
                stem.with_suffix('.stderr.log')]
    existing = [str(path) for path in evidence if path.exists()]
    if existing:
        raise EnvironmentBuildError(
            'Evidence stem reused inside one attempt: ' + str(stem),
            'EVIDENCE_STEM_REUSED', {'stem': str(stem), 'existing': existing})
    try:
        proc, argv = _container_run(rt, image, scratch, inputs, mounts, command, timeout,
                                    environment=environment, pwd=pwd)
    except subprocess.TimeoutExpired as error:
        def text(value):
            return value.decode('utf-8', errors='replace') if isinstance(value, bytes) else value or ''
        stem.with_suffix('.stdout.log').write_text(text(error.stdout), encoding='utf-8')
        stem.with_suffix('.stderr.log').write_text(text(error.stderr), encoding='utf-8')
        atomic_json(stem.with_suffix('.command.json'), {'argv': error.cmd, 'timeout_seconds': timeout, 'timed_out': True, **_session_evidence(rt)})
        raise EnvironmentBuildError('Common Base command timed out; see ' + str(stem),
            'BASE_PROBE_TIMEOUT', {'log': stem.name, 'timeout_seconds': timeout}) from error
    stem.with_suffix('.stdout.log').write_text(proc.stdout or '', encoding='utf-8')
    stem.with_suffix('.stderr.log').write_text(getattr(proc, 'stderr', '') or '', encoding='utf-8')
    atomic_json(stem.with_suffix('.command.json'), {'argv': argv, 'exit_code': proc.returncode, **_session_evidence(rt)})
    if check and proc.returncode:
        raise EnvironmentBuildError('Common Base command failed; see ' + str(stem),
            'BASE_COMMAND_FAILED', {'command': argv, 'exit_code': proc.returncode, 'log': stem.name})
    if require_json:
        try:
            data = strict_json(proc.stdout)
        except (ValueError, TypeError) as error:
            raise EnvironmentBuildError('Invalid probe JSON; see ' + str(stem),
                'BASE_PROBE_INVALID_JSON', {'log': stem.name}) from error
        if not isinstance(data, dict):
            raise EnvironmentBuildError('Base probe result must be an object', 'BASE_PROBE_INVALID_JSON')
        return data
    return proc, argv


def _inspect(rt, image, scratch, inputs, mounts, python, modules, timeout,
             environment=None, layer=None, log_stem=None):
    command = [python, '-c', _INSPECT, json.dumps(list(modules)), 'prefix' if layer else 'environment']
    if layer:
        command.append(layer)
    return _capture(rt, image, scratch, inputs, mounts, command, timeout, environment,
                    log_stem or (Path(scratch).parent / 'inspection'), require_json=True)


_SHELL_PROBE = r"""
test -n "${BASH_VERSION:-}" || exit 2
set -euo pipefail
printf '%s\0%s\0%s\0' "$BASH" "$BASH_VERSION" "${PATH-}"
"""

_TOOL_PROBE = r"""
import json, sys
print(json.dumps({"python": sys.executable,
                  "python_version": list(sys.version_info[:3])}))
"""


def preflight_shell(rt, image, scratch, inputs, mounts, requested, timeout, environment, attempt):
    """Probe the declared Bash with Bash itself; no interpreter injection."""
    shell = container_tools(requested)['shell']
    validate_targets(mounts, (shell,), concrete=True)
    proc, _ = _capture(rt, image, scratch, inputs, mounts,
        [shell, '-c', _SHELL_PROBE], timeout, environment, attempt / 'base-shell')
    fields = (proc.stdout or '').split('\0')
    if len(fields) != 4 or fields[-1] or not fields[0].startswith('/') or not fields[1]:
        raise EnvironmentBuildError('Invalid Bash probe output', 'BASE_SHELL_CAPABILITY_MISSING')
    observed = container_tools({'shell': fields[0]})
    validate_targets(mounts, (observed['shell'],), concrete=True)
    return dict(observed, shell_version=fields[1], path=fields[2])


def preflight_tools(rt, image, scratch, inputs, mounts, requested, timeout, environment, attempt,
                    require_pip=True):
    """Python preparation preflight; callers explicitly decide whether pip is needed."""
    requested = base_tools(requested)
    tools = preflight_shell(rt, image, scratch, inputs, mounts, requested, timeout, environment, attempt)
    python = _capture(rt, image, scratch, inputs, mounts,
        [requested['python'], '-c', _TOOL_PROBE], timeout,
        environment, attempt / 'base-tools', require_json=True)
    if tuple(python.get('python_version', ())) < (3, 8):
        raise EnvironmentBuildError('Common Base Python >=3.8 is required; no interpreter is injected',
                                    'BASE_PYTHON_CAPABILITY_MISSING')
    tools.update(python=executable_value(python.get('python'), 'Observed Base Python'),
                 python_version=python['python_version'])
    validate_targets(mounts, (tools['python'], tools['shell']), concrete=True)
    package_manager = {}
    if require_pip:
        # The selected Base supplies the only package manager. Probe once and
        # carry the observed command forward under one immutable evidence stem.
        pip_command = [tools['python'], '-m', 'pip']
        pip_proc, pip_argv = _capture(rt, image, scratch, inputs, mounts,
            pip_command + ['--version'], timeout, environment, attempt / 'base-pip-version')
        (attempt / 'base-pip-version.log').write_text(pip_proc.stdout or '', encoding='utf-8')
        package_manager = {
            'source': 'common-base', 'command': pip_command,
            'version_output': (pip_proc.stdout or '').strip(), 'probe_command': pip_argv,
        }
    return tools, package_manager



def _pip_check(rt, image, scratch, inputs, mounts, pip_command, timeout, environment, log_path):
    """Run Base pip check and retain raw evidence without parsing version-specific prose."""
    stem = Path(log_path).with_suffix('')
    proc, argv = _capture(rt, image, scratch, inputs, mounts, pip_command + ['check'],
        timeout, environment, stem, check=False, pwd=INPUTS)
    text = proc.stdout or ''
    Path(log_path).write_text(text, encoding='utf-8')
    if proc.returncode == 0:
        return {'exit_code': 0, 'issues': [], 'stdout': text, 'command': argv, 'checker_status': 'ok'}
    stderr = getattr(proc, 'stderr', '') or ''
    if proc.returncode != 1 or 'Traceback' in stderr:
        raise EnvironmentBuildError('Common Base pip check could not complete; see ' + str(log_path),
            'DEPENDENCY_CHECKER_FAILED', {'exit_code': proc.returncode, 'log': Path(log_path).name})
    issues = sorted({line.strip() for line in text.splitlines() if line.strip()})
    if not issues:
        raise EnvironmentBuildError('Common Base pip check failed without dependency diagnostics; see ' + str(log_path),
            'DEPENDENCY_CHECKER_FAILED', {'exit_code': proc.returncode, 'log': Path(log_path).name})
    return {'exit_code': 1, 'issues': issues, 'stdout': text, 'command': argv, 'checker_status': 'issues'}


def dependency_check_delta(before, after):
    return sorted(set(after.get('issues', [])) - set(before.get('issues', [])))


def validate_layer_inventory(base_packages, distributions, pins,
                             policy='legacy-base-pip-prefix-v1', protected_packages=None):
    """Validate a private Python Layer against the immutable Common Base.

    Non-locked/legacy paths must not shadow any Base distribution. Only an
    explicit, correctly-versioned and hash-verified private lock may overlay
    a *non-protected* Base distribution. The Common Base is never mutated.
    """
    if policy not in ('legacy-base-pip-prefix-v1', 'hashed-private-prefix-v1'):
        raise EnvironmentBuildError('Unknown Python dependency install policy',
                                    'UNKNOWN_DEPENDENCY_INSTALL_POLICY', {'policy': policy})
    try:
        base = base_inventory(base_packages)
        fixed = pin_inventory(pins)
        protected = protected_names({} if protected_packages is None else protected_packages)
        resolved = distribution_inventory(distributions)
    except ReproducibilityError as error:
        raise EnvironmentBuildError(str(error), error.code, error.details) from error
    conflicts, unpinned, approved = [], [], []
    for name, version in resolved.items():
        pinned = version in fixed.get(name, [])
        if name in base:
            delta = {'name': name, 'base_version': base[name], 'layer_version': version}
            if policy == 'hashed-private-prefix-v1' and pinned and name not in protected:
                approved.append(delta)
            else:
                conflicts.append(delta)
        if not pinned:
            unpinned.append({'name': name, 'version': version})
    if conflicts:
        raise EnvironmentBuildError('Python requirements shadow a protected or unapproved Common Base distribution',
                                    'BASE_VERSION_CONFLICT', {'conflicts': conflicts})
    if unpinned and policy == 'hashed-private-prefix-v1':
        raise EnvironmentBuildError('Unpinned additional/transitive dependencies installed by Common Base pip',
                                    'UNPINNED_TRANSITIVE_DEPENDENCY', {'packages': unpinned})
    return {'status': 'different' if unpinned else 'passed',
            'validated_additions': len(distributions) - len(unpinned),
            'base_shadow_conflicts': [], 'approved_base_shadows': approved,
            'unpinned_additions': unpinned}


def _require_imports(observation, modules):
    imports = observation.get("imports")
    missing = [name for name in modules if not isinstance(imports, dict)
               or not isinstance(imports.get(name), dict) or not imports[name]]
    if missing:
        raise EnvironmentBuildError("Missing import observations", "IMPORT_EVIDENCE_MISSING",
                                    {"modules": missing})


def _verify_locked_activation(packages, additions):
    # Only distributions actually installed in this prefix are required.
    # A marker or constraint in a lock alone does not request installation.
    inactive = []
    for item in additions:
        name = canonical(item["name"])
        observed = packages.get(name)
        if observed != item["version"]:
            inactive.append({"name": name, "layer_version": item["version"], "active_version": observed})
    if inactive:
        raise EnvironmentBuildError("Installed lock does not match active packages",
                                    "INACTIVE_LOCKED_DISTRIBUTION", {"packages": inactive})


def compare_observed_pins(packages, pins):
    """Report observed versions against declared version candidates.

    Static pins may include conditional requirements and constraints.
    Absence alone does not establish an installation failure.
    """
    try:
        observed = base_inventory(packages)
        fixed = pin_inventory(pins)
    except ReproducibilityError as error:
        raise EnvironmentBuildError(str(error), error.code, error.details) from error
    rows = {}
    for name, versions in sorted(fixed.items()):
        expected = sorted(set(versions))
        actual = observed.get(name)
        status = (
            'not-observed' if actual is None else
            'match' if actual in expected else 'different')
        rows[name] = {
            'expected': expected,
            'observed': actual,
            'status': status,
        }
    states = {row['status'] for row in rows.values()}
    status = (
        'different' if 'different' in states else
        'partial' if 'not-observed' in states else
        'matched' if rows else 'not-requested')
    return {
        'status': status,
        'scope': 'declared-version-candidates',
        'markers_evaluated': False,
        'packages': rows,
    }


def _safe_log_name(index, relative):
    name = re.sub(r'[^A-Za-z0-9_.-]+', '-', Path(relative).name).strip('-') or 'setup'
    return 'setup-%02d-%s.log' % (index, name)


def _prefix_activation(info, before):
    sites, bins = info.get('prefix_sites', []), info.get('prefix_bins', [])
    if not isinstance(sites, list) or not isinstance(bins, list):
        raise EnvironmentBuildError("Expected lists of prefix paths", "INVALID_PREFIX_LAYOUT")
    for path in sites + bins:
        if (not isinstance(path, str) or any(c in path for c in ":\n\r\x00")
                or path != str(PurePosixPath(path)) or ".." in PurePosixPath(path).parts
                or (path != PYTHON_PREFIX and not path.startswith(PYTHON_PREFIX + '/'))):
            raise EnvironmentBuildError('Prefix layout escaped private install root', 'INVALID_PREFIX_LAYOUT')
    if info.get('pth_files'):
        raise EnvironmentBuildError('A requirement installed .pth activation that cannot be represented by the private prefix contract; put it in the Common Base or a setup script',
                                    'UNSUPPORTED_PREFIX_ACTIVATION', {'files': info['pth_files']})
    return {
        'PYTHONPATH': ':'.join(sites + ([before['pythonpath']] if before.get('pythonpath') else [])),
        'PATH': ':'.join(bins + [TOOLS_PREFIX + '/bin', before['path']]),
        'BPCE_PREFIX': TOOLS_PREFIX,
        'PYTHONNOUSERSITE': '1',
        'PYTHONDONTWRITEBYTECODE': '1',
    }


def _freeze_entry(value):
    """Admit pins or recognizable credential-free direct references only."""
    from .util import check_no_secrets, validate_https

    name = r"[A-Za-z0-9][A-Za-z0-9._-]*"
    if re.fullmatch(name + r"==v?[0-9][A-Za-z0-9._+!-]*", value):
        return True
    match = re.fullmatch(r"(?:" + name + r" @ |-e )(\S+)", value)
    if not match:
        return False
    location = match.group(1)
    address, sep, fragment = location.partition("#")
    if sep and not re.fullmatch(r"sha256=[a-fA-F0-9]{64}|egg=" + name, fragment):
        return False
    try:
        check_no_secrets(address)
        if any(c in address for c in "?#\\\x00"):
            return False
        if address.startswith(("file:///", "/")):
            return True
        validate_https(address.removeprefix("git+"))
        return True
    except ValueError:
        return False


def collect_pip_freeze(rt, image, scratch, inputs, mounts,
                       python, timeout, environment):
    """Observe the constructed Python environment without installing anything."""
    command = [python, '-m', 'pip', '--disable-pip-version-check',
               'freeze', '--all']
    result = {
        'status': 'unavailable',
        'command': command,
        'scope': 'constructed-python-environment',
    }
    options = (
        {'private_output': True, 'terminal_observation': True}
        if isinstance(rt, _SessionPreparationPort) else {})
    try:
        proc, _ = _container_run(
            rt, image, scratch, inputs, mounts, command,
            min(timeout, 120), environment=environment, **options)
    except (OSError, subprocess.TimeoutExpired) as error:
        result['error_type'] = type(error).__name__
        return result

    result['exit_code'] = proc.returncode
    if proc.returncode != 0:
        return result

    output = proc.stdout
    if not isinstance(output, str):
        result['reason'] = 'unexpected-output-type'
        return result

    lines = []
    omitted = 0
    for line in output.splitlines(keepends=True):
        value = line.rstrip('\r\n')
        if not _freeze_entry(value):
            omitted += 1
            continue
        lines.append(line)

    result['omitted_lines'] = omitted
    if omitted and not lines:
        result['status'] = 'withheld'
        return result

    result.update(status='partial' if omitted else 'collected',
                  text=''.join(lines))
    return result



def prepare_environment(rt, image, scratch, inputs, mounts, spec, attempt, timeout,
                        *, session_factory=None, final_session=None):
    """Prepare declared per-experiment additions with tools from the selected Base.

    Bash is common to all execution. Python inspection and pip are requested
    by requirements/protection/import declarations, not by an image's language.
    Scripts share the private tools prefix, not their process environments.
    """
    result = {
        'schema_version': 6,
        'state': 'preparing', 'phase': 'contract-validation',
        'construction': spec.get('dependency_policy'),
        'requirements': spec.get('requirements', []),
        'setup_scripts': spec.get('setup_scripts', []),
        'protected_packages': spec.get('protected_packages', {}),
        'started_at': time.time(), 'install_commands': [], 'setup_commands': [],
        'boundary': 'container-native-tools/declared-preparation',
        'resolved_additions': [], 'validation': {'status': 'not-requested'},
    }
    out = attempt / 'environment.json'
    try:
        with ExitStack() as stack:
            needs = validate_preparation(spec)
            result['required_tools'] = needs
            result['pip_freeze'] = (
                {'status': 'unavailable', 'reason': 'validation-incomplete'} if needs['python'] else
                {'status': 'not-applicable', 'reason': 'python-not-requested'})
            from .contracts import execution_tools
            requested = execution_tools(spec)
            validate_environment(spec.get('environment', {}), needs['python'])
            # Frozen old plans retain their pre-change preparation environment.
            env = {} if spec['dependency_policy'] == DEPENDENCY_POLICY else dict(spec.get('environment', {}))

            offline = spec.get('setup', {}).get('offline', False)
            if 'setup' in spec:
                result['acquisition_policy'] = {
                    'mode': 'offline' if offline else 'online',
                    'managed_resources': 'local-only' if offline else 'fetch-missing',
                    'pip_index': 'disabled' if offline else 'configured',
                    'recipe_network_isolation': 'not-guaranteed',
                }
            if offline:
                env.update(PIP_NO_INDEX='1', PIP_DISABLE_PIP_VERSION_CHECK='1')
            if needs['python']:
                env.update(PYTHONNOUSERSITE='1', PYTHONDONTWRITEBYTECODE='1')
            tools_dir = scratch / 'tools'
            tools_dir.mkdir()
            if session_factory is not None:
                shell = container_tools(requested)['shell']
                validate_targets(mounts, (shell,), concrete=True)
                result['phase'] = 'session-startup'
                result['execution_transport'] = {
                    'kind': 'fifo-session-v1',
                    'command_scope': 'container-session-command',
                    'evidence': 'preparation-session',
                }
                rt = _SessionPreparationPort(stack.enter_context(
                    session_factory(rt, image, scratch, inputs, mounts,
                                    shell, timeout, attempt / 'preparation-session')))
            result['phase'] = 'tool-preflight'
            if needs['python']:
                tools, package_manager = preflight_tools(
                    rt, image, scratch, inputs, mounts, requested, timeout, env, attempt,
                    require_pip=needs['pip'])
                if needs['pip']:
                    result['package_manager'] = package_manager
            else:
                tools = preflight_shell(rt, image, scratch, inputs, mounts, requested, timeout, env, attempt)
            result['tools'] = tools
            activation = {'BPCE_BASE_SHELL': tools['shell'], 'BPCE_PREFIX': TOOLS_PREFIX}

            if needs['python']:
                python = tools['python']
                activation.update(BPCE_BASE_PYTHON=python,
                                  PYTHONNOUSERSITE='1', PYTHONDONTWRITEBYTECODE='1')
                result['phase'] = 'base-inspection'
                protected = spec.get('protected_packages', {})
                before = _inspect(rt, image, scratch, inputs, mounts, python,
                    protected.values(), timeout, env, log_stem=attempt / 'base-inspection')
                result['base'] = before
                for package in protected:
                    if canonical(package) not in before['packages']:
                        raise EnvironmentBuildError('Required Base package is absent: ' + package, 'PROTECTED_BASE_MISSING')
                _require_imports(before, protected.values())
                base_path = before['path']
            else:
                base_path = tools['path']

            if needs['pip']:
                prefix = scratch / 'python'
                prefix.mkdir()
                pip = package_manager['command']
                result['phase'] = 'base-dependency-baseline'
                baseline = _pip_check(rt, image, scratch, inputs, mounts, pip, timeout, env,
                                      attempt / 'pip-check-before.log')
                result['dependency_check_before'] = baseline

            if spec.get('setup_scripts'):
                activation['PATH'] = TOOLS_PREFIX + '/bin' + (':' + base_path if base_path else '')
            setup_env = dict(env, **activation)
            result['phase'] = 'setup-scripts'
            for index, rel in enumerate(spec.get('setup_scripts', []), 1):
                if not rel.startswith('inputs/') or '..' in Path(rel).parts:
                    raise EnvironmentBuildError('Invalid setup script path: ' + rel, 'SETUP_SCRIPT_INVALID')
                command = [tools['shell'], INPUTS + '/' + rel[len('inputs/'):]]
                name = _safe_log_name(index, rel)
                try:
                    proc, argv = _container_run(rt, image, scratch, inputs, mounts, command, timeout,
                                               environment=setup_env, pwd=INPUTS, log=attempt / name)
                except subprocess.TimeoutExpired as error:
                    result['setup_commands'].append({'resource': rel, 'command': error.cmd,
                                                    'log': name, 'timed_out': True})
                    raise EnvironmentBuildError('Setup script timed out: ' + rel,
                                                'SETUP_SCRIPT_TIMEOUT') from error
                result['setup_commands'].append({'resource': rel, 'command': argv, 'log': name,
                                                'exit_code': proc.returncode})
                if proc.returncode:
                    raise EnvironmentBuildError('Setup script failed: ' + rel, 'SETUP_SCRIPT_FAILED',
                                                {'exit_code': proc.returncode})
            result['tools_layer'] = tree_identity(tools_dir)

            if needs['pip']:
                result['phase'] = 'dependency-installation'
                if spec.get('requirements'):
                    command = pip + ['install', '--prefix', PYTHON_PREFIX]
                    if offline:
                        command += ['--no-index']
                    # Private-prefix installs must not ask pip to uninstall packages
                    # from an immutable Base SIF. A fully hashed *.lock.txt is a
                    # closed installation input: pip must not resolve unpinned
                    # transitive packages or replace protected Base components.
                    locked_requirements = bool(spec.get('requirement_pins')) and all(
                        Path(rel).name.endswith('.lock.txt') for rel in spec['requirements'])
                    if locked_requirements:
                        protected_names = {canonical(p) for p in spec.get('protected_packages', {})}
                        pinned_names = {canonical(p) for p in spec['requirement_pins']}
                        overlap = sorted(protected_names.intersection(pinned_names))
                        if overlap:
                            raise EnvironmentBuildError(
                                'Protected Base package cannot be included in private requirements lock',
                                'PROTECTED_BASE_REQUIREMENT_CONFLICT', {'packages': overlap})
                        command += ['--ignore-installed', '--no-deps', '--only-binary=:all:', '--require-hashes']
                    result['dependency_install_policy'] = (
                        'hashed-private-prefix-v1' if locked_requirements else 'legacy-base-pip-prefix-v1')
                    for rel in spec['requirements']:
                        if not rel.startswith('inputs/') or '..' in Path(rel).parts:
                            raise EnvironmentBuildError('Invalid staged requirements path: ' + rel)
                        command += ['--requirement', INPUTS + '/' + rel[len('inputs/'):]]
                    proc, argv = _container_run(rt, image, scratch, inputs, mounts, command, timeout,
                                               environment=env, pwd=INPUTS, log=attempt / 'pip-install.log')
                    result['install_commands'].append(argv)
                    if proc.returncode:
                        raise EnvironmentBuildError('Common Base pip dependency installation failed; see pip-install.log',
                                                    'DEPENDENCY_INSTALL_FAILED', {'exit_code': proc.returncode})
                else:  # Only a frozen legacy plan requests pip without requirements.
                    (attempt / 'pip-install.log').write_text('No additional Python requirements.\n')
            if final_session is not None:
                stack.close()
                # final_session moves the fixed layer into read-only storage.
                # The old scratch path must never be used after this handoff.
                if needs['pip']:
                    result['prefix_identity'] = tree_identity(prefix)
                rt, scratch = stack.enter_context(final_session(tools['shell']))
                env.update(spec.get('environment', {}))
            if needs['pip']:
                result['phase'] = 'dependency-layer-validation'
                layer = _inspect(rt, image, scratch, inputs, mounts, python, [], timeout, env,
                                 layer=PYTHON_PREFIX, log_stem=attempt / 'prefix-inspection')
                atomic_json(attempt / 'layer-inventory.json', layer)
                result['resolved_additions'] = layer['distributions']
                result['validation'] = validate_layer_inventory(
                    before['packages'], layer['distributions'], spec.get('requirement_pins', {}),
                    policy=result.get('dependency_install_policy', 'legacy-base-pip-prefix-v1'),
                    protected_packages=spec.get('protected_packages', {}))
                activation.update(_prefix_activation(layer, before))
                active = dict(env, **activation)
                result['phase'] = 'dependency-check'
                after_check = _pip_check(rt, image, scratch, inputs, mounts, pip, timeout, active,
                                         attempt / 'pip-check-after.log')
                result['dependency_check_after'] = after_check
                delta = dependency_check_delta(baseline, after_check)
                result['dependency_check_delta'] = {
                    'new_issues': delta, 'baseline_exit_code': baseline['exit_code'],
                    'after_exit_code': after_check['exit_code'],
                }
                if delta:
                    raise EnvironmentBuildError('Additional requirements introduced dependency conflicts',
                                                'DEPENDENCY_CHECK_FAILED', {'new_issues': delta})
                if final_session is None:
                    result['prefix_identity'] = tree_identity(prefix)

            result['runtime_environment'] = activation

            if needs['python']:
                result['phase'] = 'import-validation'
                modules = list(dict.fromkeys(list(protected.values()) + spec.get('smoke_imports', [])))
                after = _inspect(rt, image, scratch, inputs, mounts, python, modules, timeout,
                                 dict(env, **activation), log_stem=attempt / 'active-inspection')
                result['constructed'] = after
                result['requirement_comparison'] = compare_observed_pins(
                    after['packages'], spec.get('requirement_pins', {}))
                _require_imports(after, modules)
                if result.get("dependency_install_policy") == "hashed-private-prefix-v1":
                    _verify_locked_activation(after["packages"], result["resolved_additions"])
                for package, module in protected.items():
                    if (after['packages'].get(canonical(package)) != before['packages'][canonical(package)]
                            or after['imports'].get(module) != before['imports'].get(module)):
                        raise EnvironmentBuildError('Base package/import changed: ' + package, 'PROTECTED_BASE_SHADOW')
                result['protected_validation'] = 'passed' if protected else 'not-requested'
                result['import_validation'] = {'status': 'passed', 'modules': modules} if modules else {'status': 'not-requested'}
            if 'software_stack' in spec and 'image_build' in spec:
                result['phase'] = 'software-stack-validation'
                checks = spec['image_build']['checks']
                for i, argv in enumerate(checks):
                    if spec['software_stack']['schema_version'] == 2:
                        # Use the same fixed bytes from the verified read-only inputs,
                        # not a potentially shadowed copy in a derived rootfs.
                        argv = argv[:-1] + ['/bpce/inputs/' + spec['software_stack']['version_file']]
                    _capture(rt, image, scratch, inputs, mounts, argv, timeout,
                             dict(env, **activation), attempt / ('software-stack-check-%d' % i))
                result['software_stack_validation'] = {'status': 'passed', 'checks': len(checks)}
                if final_session is not None and 'benchmark_image_build' in spec:
                    recipe_checks = spec['benchmark_image_build']['checks']
                    for index, argv in enumerate(recipe_checks):
                        _capture(rt, image, scratch, inputs, mounts, argv, timeout, dict(env, **activation),
                                 attempt / ('benchmark-image-check-%d' % index))
                    result['benchmark_image_validation'] = {'status': 'passed', 'checks': len(recipe_checks)}
            # A timeout during private collection may close the worker. Do it
            # only after all required validation and construction commands.
            if needs["python"]:
                result["phase"] = "pip-freeze"
                result['pip_freeze'] = collect_pip_freeze(
                    rt, image, scratch, inputs, mounts, python, timeout,
                    dict(env, **activation))

                freeze = result['pip_freeze']
                text = freeze.pop('text', None)
                if text is not None:
                    payload = text.encode('utf-8')
                    try:
                        with (attempt / 'pip-freeze.txt').open('xb') as fp:
                            fp.write(payload)
                    except OSError as error:
                        freeze.update(status='unavailable',
                                      error_type=type(error).__name__)
                    else:
                        freeze.update(
                            file='pip-freeze.txt',
                            sha256=hashlib.sha256(payload).hexdigest(),
                            bytes=len(payload))
            result.update(state='ready', phase='complete',
                          software_preparation='completed' if any((spec.get('setup_scripts'), needs['python']))
                          else 'not-requested')
            return result
    except BaseException as error:
        result.update(state='failed', error_type=type(error).__name__, error=str(error),
                      error_code=getattr(error, 'code', 'ENVIRONMENT_BUILD_FAILED'),
                      error_details=getattr(error, 'details', {}))
        raise
    finally:
        result['finished_at'] = time.time()
        atomic_json(out, result)
