# SPDX-License-Identifier: Apache-2.0
"""OCI CLI lifecycle shared by compatible backends, without workload semantics.

Separate create/inspect/start prevents execution before image identity is checked.
Every invocation is labelled and removed by verified ID, never by a global prune.
"""
from contextlib import contextmanager
import os
from pathlib import Path
import platform
import re
import subprocess
import sys
import uuid

from .base import ImageRef, PreparedCommand, RuntimeBackend, RuntimeCapabilities, oci_reference
from ..util import ValidationError, native_image_platform, atomic_json, strict_json

LABEL = "org.benchpark.bpce.invocation"
HASH_ID = re.compile(r"sha256:[0-9a-f]{64}")
CONTAINER_ID = re.compile(r"[0-9a-f]{64}")


def _environment(items):
    if items is None:
        return {}
    if not isinstance(items, list):
        raise ValidationError("Invalid container environment metadata")
    result = {}
    for item in items:
        if not isinstance(item, str) or "=" not in item or "\x00" in item:
            raise ValidationError("Invalid container environment entry")
        name, value = item.split("=", 1)
        if not name or name in result:
            raise ValidationError("Invalid or duplicate container environment name")
        result[name] = value
    return result


def canonical_reference(value):
    """Normalize Docker Hub aliases, not arbitrary repositories sharing a hash."""
    repository, digest = value.rsplit('@', 1)
    first = repository.split('/')[0]
    if '/' not in repository or ('.' not in first and ':' not in first and first != 'localhost'):
        repository = 'docker.io/' + repository
    if first == 'index.docker.io' and repository.startswith('index.docker.io/'):
        repository = 'docker.io/' + repository.partition('/')[2]
    if repository.startswith('docker.io/') and repository.count('/') == 1:
        repository = 'docker.io/library/' + repository.split('/', 1)[1]
    return repository + '@' + digest


class OCIRuntimeBackend(RuntimeBackend):
    capabilities = RuntimeCapabilities(image_kinds=frozenset({'oci'}))
    preferred_image_kinds = ('oci',)

    def __init__(self, settings):
        super().__init__(settings)
        self.pending = {}
        self.event_sequence = 0
        self.closed = False
        self.image_environments = {}
        self.control_timeout = self.settings.get('backend_options', {}).get('control_timeout_seconds', 30)

    def cli(self):
        return [self.executable]

    def _run(self, command, timeout=None, check=True):
        result = subprocess.run(command, capture_output=True, text=True, env=self.host_env(),
                                timeout=self.control_timeout if timeout is None else timeout)
        if check and result.returncode:
            raise ValidationError(self.name + ' command failed: ' + ' '.join(command) + ': ' + result.stderr.strip())
        return result

    def _object(self, command, timeout=None, allow_absent=False):
        result = self._run(command, timeout, check=False)
        if result.returncode:
            # A daemon/permission/transport failure must NOT become "not found".
            if allow_absent and re.fullmatch(
                    r'(?:Error(?: response from daemon)?:\s*)?No such (?:image|container|object)(?::[^\r\n]+)?',
                    result.stderr.strip(), re.I):
                return None
            raise ValidationError(self.name + ' inspect failed: ' + result.stderr.strip())
        try:
            data = strict_json(result.stdout)
        except (TypeError, ValueError, RecursionError) as error:
            raise ValidationError(self.name + ' inspect did not return JSON') from error
        if not isinstance(data, list) or len(data) != 1 or not isinstance(data[0], dict):
            raise ValidationError(self.name + ' inspect must return exactly one object')
        return data[0]

    def resolve_image(self, base, timeout):
        if isinstance(base.get('managed'), dict):
            from .managed_oci import restore_oci
            return restore_oci(self, base, timeout)
        reference = oci_reference(base)
        info = self._object(self.cli() + ['image', 'inspect', reference], timeout, allow_absent=True)
        if info is None:
            args = self.cli() + ['pull']
            declared = base.get('platform', 'unverified')
            if declared != 'unverified':
                args += ['--platform', declared]
            self._run(args + [reference], timeout)
            info = self._object(self.cli() + ['image', 'inspect', reference], timeout)
        digests = info.get('RepoDigests')
        if (not isinstance(digests, list) or not all(isinstance(d, str) and '@sha256:' in d for d in digests)
                or canonical_reference(reference) not in {canonical_reference(d) for d in digests}):
            raise ValidationError('Inspected image RepoDigests do not contain the requested pinned repository digest')
        return self._validated_image(info, base, reference)

    def resolve_local_image(self, base, timeout):
        reference = oci_reference(base)
        info = self._object(self.cli() + ['image', 'inspect', reference], timeout, allow_absent=True)
        if info is None:
            raise ValidationError('OFFLINE_IMAGE_MISSING: ' + reference)
        digests = info.get('RepoDigests') or []
        if canonical_reference(reference) not in {canonical_reference(d) for d in digests}:
            raise ValidationError('Local image digest mismatch')
        return self._validated_image(info, base, reference)

    def load_prepared_image(self, base, prepared, timeout):
        if prepared.get('kind') != 'oci' or not HASH_ID.fullmatch(prepared.get('reference', '')):
            raise ValidationError('Prepared OCI image requires a verified image ID')
        info = self._object(self.cli() + ['image', 'inspect', prepared['reference']], timeout)
        image = self._validated_image(info, base, prepared['identity'])
        if image.reference != prepared['reference'] or dict(image.details) != prepared['details']:
            raise ValidationError('Prepared OCI image changed; rerun setup in a new workspace')
        return image

    def _validated_image(self, info, base, reference):
        digests = info.get('RepoDigests') or []
        image_id = info.get('Id', '')
        if not isinstance(image_id, str) or not HASH_ID.fullmatch(image_id):
            raise ValidationError('OCI image inspect returned an invalid content-addressed image ID')
        if any(not isinstance(item, str) or not item or "/" in item
               for item in (info.get("Os"), info.get("Architecture"))):
            raise ValidationError("Invalid OCI image platform metadata")
        observed = info['Os'] + '/' + info['Architecture']
        variant = info.get('Variant')
        if variant is not None and (not isinstance(variant, str) or '/' in variant):
            raise ValidationError("Invalid OCI image platform variant")
        if variant:
            observed += '/' + variant
        declared = base.get('platform', 'unverified')
        native = native_image_platform(platform.machine())
        if native is None or observed.split('/')[:2] != native.split('/'):
            raise ValidationError('OCI image platform does not match the execution host; implicit emulation is not allowed')
        if declared != 'unverified' and not (observed == declared or (declared.count('/') == 1 and observed.startswith(declared + '/'))):
            raise ValidationError('OCI image platform differs from the declared platform')
        # An image-defined anonymous writable volume could hide the Base or
        # bypass the explicit artifact contract even with a read-only rootfs.
        config = info.get("Config")
        if not isinstance(config, dict):
            raise ValidationError("Missing or invalid image configuration")
        if config.get('Volumes'):
            raise ValidationError('Image-defined VOLUME mounts are not supported; declare mounts explicitly as artifacts')
        # Retain only in memory for verification, never dump image credentials.
        self.image_environments[image_id] = _environment(config.get("Env"))
        return ImageRef('oci', image_id, reference, {'oci_digest': reference, 'image_id': image_id,
                        'repo_digests': sorted(digests), 'platform': observed})

    def create_options(self, request, environment):
        """Concrete backend owns device, user, security and CLI differences."""
        raise NotImplementedError

    def build_command(self, request):
        self.validate_request(request)
        self.execution_binding(request)
        if self.closed:
            raise ValidationError("Cannot reuse a closed runtime backend")
        if not isinstance(request.image, ImageRef) or request.image.kind != 'oci':
            raise ValidationError('OCI build_command requires a resolved ImageRef, not a SIF or mutable tag')
        if not HASH_ID.fullmatch(request.image.reference):
            raise ValidationError('Execute OCI images only by the verified image ID')
        environment = dict(request.environment)
        options = self.create_options(request, environment)
        rootfs = self.settings.get('backend_options', {}).get('rootfs')
        token = request.invocation_id if rootfs else uuid.uuid4().hex
        if rootfs and (not token or not re.fullmatch(r'[0-9a-f]{32}', token)):
            raise ValidationError('Disposable execution requires a planned invocation')
        name = 'bpce-' + token
        create = self.cli() + ['create', '--name', name, '--label', LABEL + '=' + token,
                '--pull', 'never'] + ([] if rootfs else ['--read-only']) + [
                '--no-healthcheck', '--workdir', request.workdir,
                '--tmpfs', '/tmp:rw,nosuid,nodev', '--tmpfs', '/var/tmp:rw,nosuid,nodev'] + options
        for mount in request.mounts:
            create += ['--mount', 'type=bind,src=' + mount.source + ',dst=' + mount.target +
                        (',readonly' if mount.readonly else '')]
        for key, value in sorted(environment.items()):
            create += ['--env', key + '=' + value]
        # Setting ENTRYPOINT and explicit argv avoids image ENTRYPOINT/CMD
        # rewriting the requested Python/pip/Bash command.
        create += ['--entrypoint', request.command[0], request.image.reference] + list(request.command[1:])
        start = self.cli() + ['start', '--attach', name]
        event = {'name': name, 'invocation_id': token, 'creation_command': create,
                 'command': start, 'image_id': request.image.reference, 'image_identity': request.image.identity,
                 'environment': environment, 'state': 'planned', 'cleanup': 'not-started'}
        if rootfs:
            from ..disposable import invocation_role
            event['role'] = invocation_role(self, request)
            event['rootfs'] = dict(rootfs, initial_state='fresh-empty-upper')
        self.pending[tuple(start)] = (event, request)
        self.events.append(event)
        return start

    def _owned(self, event, allow_absent=False):
        target = event.get('container_id', event['name'])
        info = self._object(self.cli() + ['container', 'inspect', target], allow_absent=allow_absent)
        if info is None:
            return None
        container_id = info.get('Id', '')
        if not isinstance(container_id, str) or not CONTAINER_ID.fullmatch(container_id):
            raise ValidationError('Invalid container ID; refusing cleanup')
        labels = (info.get('Config') or {}).get('Labels') or {}
        if labels.get(LABEL) != event['invocation_id']:
            raise ValidationError('Container ownership label mismatch; refusing to delete another container')
        if event.get('container_id', container_id) != container_id:
            raise ValidationError('Container ID changed; refusing cleanup')
        event['container_id'] = container_id
        return info

    def _verify_created(self, event, request):
        info = self._owned(event)
        if info.get('Image') != event['image_id']:
            raise ValidationError('Created container image ID differs from the resolved immutable image')
        config = info.get('Config') or {}
        if config.get('Entrypoint') != [request.command[0]] or (config.get('Cmd') or []) != list(request.command[1:]):
            raise ValidationError('Created container command differs from the requested argv')
        if config.get("WorkingDir") != request.workdir:
            raise ValidationError("Created container working directory differs from the resolved plan")
        host = info.get("HostConfig")
        if not isinstance(host, dict) or host.get("Privileged") is not False:
            raise ValidationError("Cannot verify unprivileged Docker execution")
        if host.get("VolumesFrom"):
            raise ValidationError("Inherited Docker volumes are not allowed")
        disposable = "rootfs" in event
        if host.get("ReadonlyRootfs") is not (not disposable):
            raise ValidationError("Created container rootfs mode differs")
        if disposable and (host.get("IpcMode") != "private" or host.get("PidMode") != ""):
            raise ValidationError("Disposable Docker namespace configuration differs")
        expected_tmpfs = {"/tmp", "/var/tmp"}
        if not isinstance(host.get("Tmpfs"), dict) or set(host["Tmpfs"]) != expected_tmpfs:
            raise ValidationError("Docker tmpfs set differs")
        mounts = info.get("Mounts")
        if not isinstance(mounts, list):
            raise ValidationError("Missing Docker mount observations")
        actual = {}
        seen_targets = set()
        for mount in mounts:
            target = mount.get("Destination") if isinstance(mount, dict) else None
            if not isinstance(target, str) or target in seen_targets:
                raise ValidationError("Invalid or duplicate Docker mount observation")
            seen_targets.add(target)
            if mount.get("Type") == "tmpfs" and target in expected_tmpfs:
                continue
            if (mount.get("Type") != "bind" or target in expected_tmpfs
                    or mount.get("Propagation") != "rprivate"):
                raise ValidationError("Unexpected Docker mount or propagation")
            actual[target] = mount
        if disposable:
            from ..disposable import bind_docker_generated
            bind_docker_generated(self, request, info)
        if set(actual) != {m.target for m in request.mounts}:
            raise ValidationError('Created container bind mount set differs from the resolved plan')
        for mount in request.mounts:
            seen = actual[mount.target]
            if seen.get('Source') != mount.source or seen.get('RW') is not (not mount.readonly):
                raise ValidationError('Created container mount source/mode differs from the resolved plan')
        actual_environment = _environment(config.get("Env"))
        expected_environment = dict(self.image_environments.get(event['image_id'], {}), **event['environment'])
        if actual_environment != expected_environment:
            raise ValidationError('Created container environment differs from image plus explicit execution environment')
        event['image_verified_before_start'] = True
        event['state'] = 'created-verified'

    def _persist(self):
        if self.attempt is not None:
            # Immutable event snapshots, never overwrite a prior state. The
            # final summary is published exactly once by close().
            self.event_sequence += 1
            atomic_json(self.attempt / ('runtime-event-%06d.json' % self.event_sequence), self.events)

    def _cleanup(self, event):
        if event['state'] == 'planned':
            event['cleanup'] = 'not-created'
            return
        info = self._owned(event, allow_absent=True)
        if info is None:
            if event['state'] == 'creating':
                raise ValidationError('Container creation outcome is unknown; inspect the recorded name on the daemon before retrying')
            event['cleanup'] = 'already-absent'
            return
        state = info.get('State') or {}
        event['container_state'] = {key: state[key] for key in ('Status', 'Running', 'ExitCode', 'OOMKilled', 'Error') if key in state}
        if info.get('Image') != event['image_id']:
            event['image_mismatch'] = True
            if 'rootfs' in event:
                raise ValidationError('Refusing removal after disposable image identity changed')
        if 'rootfs' in event:
            from ..disposable import retain_requested
            result = event.get('process_result') or {}
            if (retain_requested(event) and state.get('Status') == 'exited'
                    and state.get('Running') is False and state.get('ExitCode') == result.get('exit_code')
                    and event.get('admission', {}).get('status') == 'verified'):
                event.update(cleanup='retained', release_basis='verified-stopped-container',
                             retained_state={'kind': 'docker-container', 'locator': event['container_id']})
                return
        self._run(self.cli() + ['rm', '--force', '--volumes', event['container_id']])
        if self._owned(event, allow_absent=True) is not None:
            raise ValidationError('Docker removal was not confirmed')
        event['cleanup'] = 'removed'

    @contextmanager
    def command_scope(self, command):
        from ..disposable import timed_stage
        key = tuple(command)
        if key not in self.pending:
            raise ValidationError('Unknown or reused runtime invocation')
        event, request = self.pending[key]
        if 'rootfs' in event:
            if getattr(self, 'active_disposable_event', None) is not None:
                raise ValidationError('Overlapping disposable Docker invocation')
            self.pending.pop(key)
            self.active_disposable_event = event
        root = None
        error = None
        try:
            with timed_stage(event, "prepare"):
                if 'rootfs' in event:
                    from ..disposable import prepare_admission
                    root = prepare_admission(self, request)
                event['state'] = 'creating'
                self._persist()
                created = self._run(event['creation_command'])
                identifier = created.stdout.strip()
                if not CONTAINER_ID.fullmatch(identifier):
                    raise ValidationError('create did not return a full container ID')
                event['container_id'] = identifier
                self._verify_created(event, request)
                # Start the verified ID, never a name which could be reassigned.
                command[:] = self.cli() + ['start', '--attach', event['container_id']]
                event['command'] = list(command)
                self._persist()
            yield PreparedCommand.bind(self, command, event)
            event['state'] = 'process-returned'
            if root is not None:
                from ..disposable import finish_admission
                with timed_stage(event, "verify_evidence"):
                    finish_admission(self, request, event)
                if 'process_result' not in event:
                    raise ValidationError('Disposable invocation result was not reported')
        except BaseException as caught:
            error = caught
            event['error_type'] = type(caught).__name__
            event['error'] = str(caught)
            raise
        finally:
            try:
                with timed_stage(event, "cleanup"):
                    self._cleanup(event)
                    if root is not None:
                        from ..disposable import release_admission_root
                        release_admission_root(self, request, root, retain=event.get('cleanup') == 'retained')
            except Exception as cleanup_error:
                event['cleanup'] = 'failed'
                event['cleanup_error'] = str(cleanup_error)
                if error is None:
                    raise
                print('BPCE runtime cleanup failed: ' + str(cleanup_error), file=sys.stderr)
            finally:
                if 'rootfs' in event:
                    self.active_disposable_event = None
                self._persist()
                self.pending.pop(key, None)
        # A detached CLI can exit while the benchmark is still running. Removal
        # of that container is an owned cleanup, never a successful measurement.
        result = event.get('process_result') or {}
        if result.get('state') == 'COMPLETED':
            native = event.get('container_state') or {}
            if (native.get('Status') != 'exited' or native.get('Running') is not False
                    or type(native.get('ExitCode')) is not int or type(result.get('exit_code')) is not int
                    or native['ExitCode'] != 0 or result['exit_code'] != 0
                    or native.get('OOMKilled', False) is not False or native.get('Error')
                    or event.get('image_mismatch')):
                event['state'] = 'exit-unconfirmed'
                self._persist()
                raise ValidationError('Docker foreground exit did not match the container state')

    def close(self):
        if self.closed:
            return
        failures = []
        for key, (event, request) in list(self.pending.items()):
            try:
                self._cleanup(event)
            except Exception as error:
                event.update(cleanup='failed', cleanup_error=str(error))
                failures.append(str(error))
            finally:
                self.pending.pop(key, None)
        self._persist()
        if self.attempt is not None:
            atomic_json(self.attempt / 'runtime-invocations.json', self.events)
        self.closed = True
        if failures:
            raise ValidationError('Runtime cleanup failed: ' + '; '.join(failures))
