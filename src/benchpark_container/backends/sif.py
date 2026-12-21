# SPDX-License-Identifier: Apache-2.0
"""Shared native-SIF behavior. Apptainer and Singularity remain distinct backends."""
from contextlib import contextmanager
import csv
import fcntl
import hashlib
import io
import json
import os
import re
import stat
import shutil
from pathlib import Path
import subprocess
import tempfile

from .base import RuntimeBackend, RuntimeCapabilities, ImageRef, oci_reference
from ..util import ValidationError, identity, atomic_json, sha256


class SIFRuntimeBackend(RuntimeBackend):
    private_image_cache = True
    capabilities = RuntimeCapabilities(readonly_overlay_formats=frozenset({"squashfs"}),
                                       image_build_formats=frozenset({"sif-definition-v1"}),
                                       preparation_session=True)
    env_prefix = ""
    cache_namespace = ""

    @classmethod
    def validate_config(cls, settings):
        from ..util import strict
        options = settings.get('backend_options', {})
        strict(options, ('isolation', 'site_mounts', 'tmp_sandbox', 'rootfs',
                         'singularity_mount_policy', 'sif_build_policy'), 'SIF site options')
        if 'sif_build_policy' in options:
            from .sif_policy import validate_reference
            validate_reference(options['sif_build_policy'])
        if 'singularity_mount_policy' in options:
            if (cls.name != 'singularity' or options['singularity_mount_policy'] != 'ce-session-v2'
                    or options.get('isolation', 'contained') != 'contained' or options.get('tmp_sandbox')):
                raise ValidationError('Unsupported CE mount policy or isolation')
        if 'rootfs' in options:
            from ..disposable import validate_rootfs
            validate_rootfs(settings)
        sandbox = options.get('tmp_sandbox', False)
        if type(sandbox) is not bool:
            raise ValidationError('tmp_sandbox must be boolean')
        if sandbox and cls.name != 'singularity':
            raise ValidationError('tmp_sandbox requires SingularityCE')
        if options.get('isolation', 'contained') not in ('contained', 'host-ipc-pid'):
            raise ValidationError('Unknown SIF isolation policy')
        if not isinstance(options.get('site_mounts', []), list):
            raise ValidationError('site_mounts must be a list')
        for entry in options.get('site_mounts', []):
            strict(entry, ('source','target','readonly'), 'site mount', ('source','target','readonly'))
            from .base import Mount
            from ..contracts import validate_targets
            Mount(entry['source'], entry['target'], entry['readonly'])
            validate_targets([{'target':entry['target']}], concrete=True)

    def __init__(self, settings):
        super().__init__(settings)
        self.pending = {}
        self.event_sequence = 0
        self.closed = False
        self.disposable_host_cwd = None
        self.active_disposable_event = None

    def host_env(self):
        if getattr(self, "setup_private_root", None) is not None:
            return self.validation_host_env(self.setup_private_root)
        env = super().host_env()
        if self.settings.get('backend_options', {}).get('rootfs') and self.attempt is not None:
            root = self.disposable_host_cwd
            if root is None:
                # Control commands such as --version run outside of an invocation.
                root = self.attempt / ".runtime-control"
            root.mkdir(mode=0o700, exist_ok=True)
            for name in ("home", "tmp", "cache", "config"):
                (root / name).mkdir(mode=0o700, exist_ok=True)
            env.update(HOME=str(root / "home"), XDG_CACHE_HOME=str(root / "cache"),
                       XDG_CONFIG_HOME=str(root / "config"))
            for key in ("TMPDIR", "TMP", "TEMP", self.env_prefix + "TMPDIR"):
                env[key] = str(root / "tmp")
            env[self.env_prefix + "CACHEDIR"] = str(root / "cache")
            if self.disposable_host_cwd is not None and self.settings["backend_options"]["rootfs"].get("apptainer_config"):
                env["APPTAINER_CONFIG_FILE"] = str(root / "apptainer.conf")
                env["APPTAINER_CONFIGDIR"] = str(root / "config")
            return env
        env[self.env_prefix + "CACHEDIR"] = str(self.image_cache / "oci-cache")
        if self.settings.get("backend_options", {}).get("tmp_sandbox", False):
            root = self._sandbox_private_root()
            root.mkdir(parents=True, exist_ok=True)
            for key in ("TMPDIR", "TMP", "TEMP", self.env_prefix + "TMPDIR"):
                env[key] = str(root)
        return env

    def _sandbox_private_root(self):
        if self.attempt is not None:
            return self.attempt.resolve() / "scratch" / ".sif-runtime"
        return self.image_cache / ".sif-runtime"

    @property
    def image_cache(self):
        return self.cache / self.cache_namespace if self.cache_namespace else self.cache

    def image_build_command(self, output, definition, *, fakeroot):
        if type(fakeroot) is not bool:
            raise ValidationError("fakeroot must be explicitly declared")
        # Never use sudo, --force, --notest, or host %setup scripts.
        return [self.executable, "build"] + (["--fakeroot"] if fakeroot else []) + [str(output), str(definition)]

    @contextmanager
    def private_scratch(self, parent, name):
        from ..disposable import _host_mounts
        root = Path(tempfile.mkdtemp(prefix=name + "-", dir=parent))
        owned = root.stat()
        try:
            for child in ("home", "tmp", "var-tmp", "cache", "config", "work"):
                (root / child).mkdir(mode=0o700)
            yield root
        except BaseException:
            # Failed or interrupted scopes retain their files and admission evidence.
            raise
        else:
            if name in ("verification", "final-validation", "preparation-host", "resolver-host"):
                label = {"verification": "test", "final-validation": "final", "preparation-host": "preparation", "resolver-host": "preparation"}[name]
                self.finish_validation_admission(parent / (label + "-admission"))
            if (root.is_symlink() or not os.path.samestat(owned, root.stat())
                    or any(path.is_relative_to(root) for path in _host_mounts())):
                raise ValidationError("Unconfirmed validation scratch ownership or mount: " + str(root))
            shutil.rmtree(root)
            if os.path.lexists(root):
                raise ValidationError("Validation scratch cleanup incomplete: " + str(root))

    def validation_host_env(self, root):
        env = {
            "PATH": os.defpath, "HOME": str(root / "home"),
            "TMPDIR": str(root / "tmp"), "TMP": str(root / "tmp"), "TEMP": str(root / "tmp"),
            "XDG_CONFIG_HOME": str(root / "config"), "XDG_CACHE_HOME": str(root / "cache"),
            self.env_prefix + "TMPDIR": str(root / "work"),
            self.env_prefix + "CACHEDIR": str(root / "cache"),
        }

        config = getattr(self, "validation_config", None)
        if config:
            env["APPTAINER_CONFIG_FILE"] = str(config)
        return env

    def validation_admission(self, private, label, mounts, workdir, paths):
        """Prepare the existing mount guard for this single native namespace."""
        import pkgutil
        import uuid
        from ..disposable import _host_mounts, _source_id, _write_row
        token = uuid.uuid4().hex
        audit = private.parent / (label + "-admission")
        audit.mkdir(mode=0o700)
        control, observed = audit / "control", audit / "observed"
        control.mkdir(); observed.mkdir()
        guard = pkgutil.get_data(__package__.rsplit(".", 1)[0], "resources/disposable_guard.sh")
        if not guard:
            raise ValidationError("Missing bundled validation guard")
        (control / "guard.sh").write_bytes(guard)
        import time
        start = int(time.clock_gettime(time.CLOCK_BOOTTIME) * os.sysconf("SC_CLK_TCK"))
        (control / "launch-ticks").write_text(str(start))
        host = _host_mounts()
        (control / "host-devices").write_text("".join(d + "\n" for d in sorted({d for values in host.values() for d, _ in values})))
        with (control / "host-namespaces.tsv").open("x") as f:
            for ns in ("mnt", "pid", "ipc"):
                _write_row(f, ns, _source_id(Path("/proc/self/ns") / ns))
        binds = [(control, "/bpce-validation", True), (observed, "/bpce-validation-observed", False),
                 (private / "home", "/bpce-home", False)]
        if label == "preparation" and getattr(self, "resolving_packages", False):
            # --containall supplies an empty resolv.conf. Honor the site's frozen
            # runtime policy, and validate a private read-only copy like other binds.
            config = getattr(self, "validation_config", None)
            if config:
                policy = re.findall(r"(?im)^\s*config resolv_conf\s*=\s*(yes|no)\s*$",
                                    Path(config).read_text())
                if policy == ["yes"]:
                    resolver = private / "resolv.conf"
                    resolver.write_bytes(Path("/etc/resolv.conf").read_bytes())
                    binds.append((resolver, "/etc/resolv.conf", True))
        seen = set()
        with (control / "expected.tsv").open("x") as f:
            for source, target, ro in [*mounts, *binds]:
                source = Path(source)
                if (target in seen or source.resolve(strict=True) != source or
                        any(m != source and m.is_relative_to(source) for m in host)):
                    raise ValidationError("Invalid validation mount source/target: " + target)
                seen.add(target)
                _write_row(f, target, "ro" if ro else "rw", "fixed" if ro else "private",
                           _source_id(source), "-", "-")
        for n in ("tmp", "var_tmp"):
            path = workdir / n
            path.mkdir(mode=0o700, exist_ok=True)
            (control / (n + ".id")).write_text(_source_id(path))
        with (control / "environment.tsv").open("x") as f:
            for var, (src, target) in paths.items():
                src.mkdir(mode=0o700, exist_ok=True)
                _write_row(f, var, target, _source_id(src))
        if "singularity_mount_policy" in self.settings.get("backend_options", {}):
            from ..disposable import ce_mount_sources
            ce_mount_sources(self, control, [(src, target) for src, target, _ in [*mounts, *binds]])
        (control / "token").write_text(token)
        args = ["--no-mount", "hostfs,bind-paths,home,cwd,sys", "--home", str(private / "home") + ":/bpce-home"]
        for source, target, ro in binds:
            args += ["--bind", str(source) + ":" + target + (":ro" if ro else ":rw")]
        return token, args

    def finish_validation_admission(self, audit):
        from ..disposable import _observed_namespaces, _read_observation
        observed = audit / "observed"
        token = (audit / "control/token").read_text()
        raw = _read_observation(observed, "mountinfo", 16 * 1024 * 1024)
        if (_read_observation(observed, "accepted", 64) != (token + "\n").encode()
                or _read_observation(observed, "mountinfo.sha256", 80).strip() != hashlib.sha256(raw).hexdigest().encode()):
            raise ValidationError("Validation admission receipt mismatch")
        namespaces = _observed_namespaces(observed)
        # A synchronous runtime exit and an empty process group are complemented
        # by checking the actual private namespaces captured by the admission guard.
        from ..disposable import _source_id
        start = int((audit / "control/launch-ticks").read_text())
        for entry in Path("/proc").iterdir():
            if not entry.name.isdecimal():
                continue
            try:
                if entry.stat().st_uid != os.getuid():
                    continue
                # The private namespace and its launcher descendants were created
                # after admission was staged. Avoid inspecting unrelated older sessions.
                born = int((entry / "stat").read_text().rsplit(")", 1)[1].split()[19])
                if born < start - 1:
                    continue
                if any(_source_id(entry / "ns" / n) == namespaces[n] for n in ("mnt", "pid")):
                    raise ValidationError("Validation namespace is still in use: " + entry.name)
            except (ProcessLookupError, FileNotFoundError):
                continue
        atomic_json(audit / "release.json", {"namespaces": namespaces, "live_launch_namespace_users": 0, "launch_ticks": start})

    @contextmanager
    def setup_session_scope(self, work, name, *, writable_root=False):
        with self.private_scratch(work, name) as private:
            self.setup_private_root = private
            self.resolving_packages = name == "resolver-host"
            self.setup_writable_root = writable_root
            try:
                yield private
            finally:
                self.setup_private_root = None
                self.resolving_packages = False
                self.setup_writable_root = False

    def build_private_candidate(self, argv, work, timeout):
        from ..image_build import run_logged
        with self.private_scratch(work, "construction") as private:
            args = argv[:-2] + ["--notest"]
            for name in ("tmp", "var-tmp"):
                path = private / name
                path.chmod(0o1777)
                st = path.stat()
                argument = "bpce_" + name.replace("-", "_")
                args += ["--build-arg", f"{argument}={st.st_dev}:{st.st_ino}"]
            args += ["--bind", str(private / "tmp") + ":/tmp:rw",
                                "--bind", str(private / "var-tmp") + ":/var/tmp:rw"] + argv[-2:]
            atomic_json(work / "build-argv.json", args)
            run_logged(args, work / "build.log", timeout, self.validation_host_env(private), cwd=private)
        return args

    def test_private_candidate(self, candidate, work, timeout):
        from ..image_build import run_logged
        digest = sha256(candidate)
        with self.private_scratch(work, "verification") as private:
            env = self.validation_host_env(private)
            token, admission_args = self.validation_admission(private, "test", [], private / "work", {
                "HOME": (private / "home", "/bpce-home"), "TMPDIR": (private / "work/tmp", "/tmp"),
                "XDG_CACHE_HOME": (private / "home/.cache", "/bpce-home/.cache")})
            args = [self.executable, "test", "--cleanenv", "--containall", "--no-eval",
                    *admission_args, "--workdir", str(private / "work"), "--pwd", "/",
                    "--env", "BPCE_VALIDATION_TOKEN=" + token + ",TMPDIR=/tmp,XDG_CACHE_HOME=/bpce-home/.cache",
                    "--writable-tmpfs", str(candidate)]
            atomic_json(work / "test-argv.json", args)
            run_logged([self.executable, "sif", "list", str(candidate)],
                       work / "image-info.log", timeout, env, cwd=private)
            run_logged(args, work / "test.log", timeout, env, cwd=private)
        if sha256(candidate) != digest:
            raise ValidationError("Candidate SIF changed during isolated test")
        atomic_json(work / "test-result.json", {"exit_code": 0, "sif_sha256": digest,
                                                "cleanup": "removed"})

    def check_built_image(self, path, platform, log, timeout):
        # Setup already requires a build node matching the declared CPU platform.
        # Validate SIF structure and container startup; uname would report the
        # shared host kernel, NOT independently prove rootfs/GPU compatibility.
        from ..image_build import run_logged
        run_logged([self.executable, "sif", "list", str(path)], log, timeout, self.host_env())
        args = [self.executable, "exec", "--cleanenv"]
        if self.settings.get("backend_options", {}).get("tmp_sandbox", False):
            work = self._sandbox_private_root() / "startup"
            work.mkdir(parents=True, exist_ok=True)
            args += ["--tmp-sandbox", "--contain", "--workdir", str(work), "--pwd", "/"]
        run_logged(args + [str(path), "/bin/sh", "-c", ":"],
                   Path(str(log) + ".startup"), timeout, self.host_env())

    def resolve_image(self, base, timeout):
        from ..environment_snapshot import validate_environment_binding
        snapshot = validate_environment_binding(base)
        image = self._resolve_base_image(base, timeout)
        if snapshot is None:
            return image
        details = dict(image.details, environment_snapshot=snapshot,
                       environment_sha256=snapshot["environment_sha256"])
        if "overlay" in base:
            details["overlay"] = base["overlay"]
        return ImageRef(image.kind, image.reference, image.identity, details)

    def _resolve_base_image(self, base, timeout):
        if isinstance(base.get("managed"), dict):
            from ..image_store import verify_managed
            verified = verify_managed(base)
            if base.get("kind") == "oci":
                return self._managed_oci(base, verified, timeout)
        if base.get("kind") == "sif":
            path = Path(base["source"])
            if not path.is_file() or sha256(path) != base["sif_sha256"]:
                raise ValidationError("Pinned local SIF has changed")
            return self._reference(path)
        uri = oci_reference(base)
        cache = self.image_cache
        cache.mkdir(parents=True, exist_ok=True)
        # Preserve the original Apptainer cache key and verification metadata.
        key = identity({"uri": base["uri"], "platform": base.get("platform")})
        sif, metadata = cache / (key + ".sif"), cache / (key + ".json")
        with open(cache / (key + ".lock"), "a+b") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if sif.exists():
                if not metadata.is_file():
                    raise ValidationError("Existing image has no verification metadata")
                saved = json.loads(metadata.read_text())
                if saved["uri"] != base["uri"] or saved["sif_sha256"] != sha256(sif):
                    raise ValidationError("Cached SIF has changed")
                return self._reference(sif)
            fd, temporary = tempfile.mkstemp(prefix=".pull-", suffix=".sif", dir=cache)
            os.close(fd)
            os.unlink(temporary)
            try:
                subprocess.run([self.executable, "pull", temporary, "docker://" + uri],
                               check=True, env=self.host_env(), timeout=timeout)
                digest = sha256(temporary)
                os.rename(temporary, sif)
                atomic_json(metadata, {"uri": base["uri"], "sif_sha256": digest})
            finally:
                if os.path.exists(temporary):
                    os.unlink(temporary)
        return self._reference(sif)

    def _managed_oci(self, base, verified, timeout):
        # Conversion uses retained local bytes, not the original registry.
        # The derived SIF cache is not the authoritative store; its exact hash
        # and the original OCI identity are both observed in CER.
        cache = self.image_cache
        cache.mkdir(parents=True, exist_ok=True)
        version = self.version()
        descriptor = {"stored_digest": verified["root_digest"],
                      "manifest_digest": verified["manifest_digest"],
                      "platform": base["platform"], "runtime": self.name, "version": version}
        key = identity(descriptor)
        sif, metadata = cache / (key + ".sif"), cache / (key + ".json")
        with open(cache / (key + ".lock"), "a+b") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if sif.exists():
                if not metadata.is_file():
                    raise ValidationError("Cached managed-OCI SIF has no verification metadata")
                saved = json.loads(metadata.read_text())
                if saved.get("source") != descriptor or saved.get("sif_sha256") != sha256(sif):
                    raise ValidationError("Cached managed-OCI SIF identity changed")
            else:
                fd, temporary = tempfile.mkstemp(prefix=".oci-build-", suffix=".sif", dir=cache)
                os.close(fd); os.unlink(temporary)
                try:
                    from ..image_store import selected_layout
                    with tempfile.TemporaryDirectory(prefix="oci-view-", dir=cache) as view_root:
                        view = selected_layout(verified, Path(view_root) / "layout")
                        subprocess.run([self.executable, "build", temporary, "oci:" + str(view)],
                                       check=True, timeout=timeout, env=self.host_env())
                    digest = sha256(temporary)
                    os.rename(temporary, sif)
                    atomic_json(metadata, {"source": descriptor, "sif_sha256": digest})
                finally:
                    if os.path.exists(temporary): os.unlink(temporary)
        image = self._reference(sif)
        return ImageRef(image.kind, image.reference, image.identity,
                        dict(image.details, managed_source=True, source_oci_digest=verified["root_digest"],
                             source_manifest_digest=verified["manifest_digest"], conversion=descriptor))

    def resolve_local_image(self, base, timeout):
        if base.get("kind") == "oci" and not isinstance(base.get("managed"), dict):
            key = identity({"uri": base["uri"], "platform": base.get("platform")})
            if not (self.image_cache / (key + ".sif")).is_file():
                raise ValidationError("OFFLINE_IMAGE_MISSING: run online workspace setup first")
        # Managed OCI conversion uses retained local blobs, not the network.
        return self.resolve_image(base, timeout)

    def load_prepared_image(self, base, prepared, timeout):
        if prepared.get("kind") != "sif":
            raise ValidationError("Prepared SIF image is missing")
        image = self._reference(prepared["reference"])
        if image.identity != prepared["identity"]:
            raise ValidationError("Prepared SIF content changed")
        if base.get("kind") == "sif" and image.details["sif_sha256"] != base["sif_sha256"]:
            raise ValidationError("Prepared SIF differs from requested Base")
        details = prepared.get("details", {})
        if details.get("sif_sha256") != image.details["sif_sha256"]:
            raise ValidationError("Prepared image observation mismatch")
        if base.get("environment_snapshot") is not None:
            from ..environment_snapshot import verify_environment_files
            verify_environment_files(base)
            if details.get("environment_snapshot") != base["environment_snapshot"]:
                raise ValidationError("Prepared composition differs from requested Base")
        return ImageRef(image.kind, image.reference, image.identity, details)

    def _reference(self, path):
        digest = sha256(path)
        return ImageRef("sif", str(path), "sha256:" + digest,
                        {"sif_path": str(path), "sif_sha256": digest})

    def image(self, base, timeout):
        """Retain the earlier helper's path-returning interface."""
        return Path(self.resolve_image(base, timeout).reference)

    def observe_image(self, image):
        if not isinstance(image, ImageRef):
            image = self._reference(image)
        return super().observe_image(image)

    def build_command(self, request):
        self.validate_request(request)
        self.execution_binding(request)
        image = request.image
        if isinstance(image, ImageRef) and image.kind != "sif":
            raise ValidationError("Resolve OCI to a pinned SIF before building the command")
        if any(c in str(image) for c in ':,\n\r\x00') or str(image).startswith('-'):
            raise ValidationError("Cannot encode bind/image path: " + str(image))
        scratch_mount = next(
            (m for m in request.mounts if m.target == "/bpce" and not m.readonly),
            None,
        )
        if scratch_mount is None:
            raise ValidationError(
                "SIF contained execution requires the writable /bpce scratch mount"
            )
        rootfs = self.settings.get('backend_options', {}).get('rootfs')
        if rootfs:
            if not isinstance(image, ImageRef) or image.kind != "sif":
                raise ValidationError("Disposable SIF requires a verified image reference")
            token = request.invocation_id
            if (self.closed or self.attempt is None or not token
                    or not re.fullmatch(r'[0-9a-f]{32}', token)):
                raise ValidationError("Disposable SIF requires a planned invocation")
            native_root = self.attempt.resolve() / ".runtime" / token
            contained_workdir = native_root / "workdir"
        else:
            contained_workdir = Path(scratch_mount.source) / ".contained-workdir"
            contained_workdir.mkdir(parents=True, exist_ok=True)

        args = [
            self.executable,
            "exec",
            "--cleanenv",
            "--containall" if self.settings.get("backend_options", {}).get("isolation", "contained") == "contained" else "--contain",
            "--no-eval",
            "--workdir",
            str(contained_workdir),
        ]
        if getattr(self, "setup_private_root", None) is not None:
            private = self.setup_private_root
            label = "final" if self.setup_writable_root else "preparation"
            scratch = Path(scratch_mount.source)
            token, admission_args = self.validation_admission(private, label,
                [(m.source, m.target, m.readonly) for m in request.mounts], contained_workdir, {
                    "HOME": (private / "home", "/bpce-home"), "TMPDIR": (scratch / "tmp", "/bpce/tmp"),
                    "XDG_CACHE_HOME": (scratch / "cache", "/bpce/cache")})
            args += admission_args
            if self.setup_writable_root:
                args.append("--writable-tmpfs")
        if rootfs:
            if rootfs.get("apptainer_config"):
                from ..disposable import APPTAINER_SYSFS
                # Set the native HOME value; the private /bpce bind already supplies its directory.
                args += ["--no-mount", "hostfs,bind-paths,home,cwd,sys",
                         "--home", str(Path(scratch_mount.source) / "home") + ":/bpce/home"]
                for target in APPTAINER_SYSFS:
                    args += ["--bind", target + ":" + target + ":ro"]
            else:
                args += ["--no-mount", "hostfs,bind-paths,home,cwd"]
        sandbox = self.settings.get("backend_options", {}).get("tmp_sandbox", False)
        if sandbox:
            args.append("--tmp-sandbox")
        if request.accelerator == "nvidia":
            args.append("--nv")
        elif request.accelerator == "amd":
            args.append("--rocm")
        elif request.accelerator != "none":
            raise ValidationError("Unknown GPU passthrough setting")
        overlay = image.details.get("overlay") if isinstance(image, ImageRef) else None
        if overlay is not None:
            if sandbox:
                raise ValidationError("tmp_sandbox with Overlay is not yet supported")
            from ..environment_snapshot import verify_overlay, validate_snapshot
            snapshot = image.details.get("environment_snapshot")
            validate_snapshot(snapshot)
            comp = snapshot["composition"]
            if comp["base"] != {"kind": "sif", "digest": "sha256:" + image.details["sif_sha256"]} or comp["overlay"] != {k: overlay[k] for k in ("format", "sha256", "readonly")}:
                raise ValidationError("Overlay request does not match its frozen environment")
            verify_overlay(overlay)
            path = overlay["source"]
            if not isinstance(path, str) or not Path(path).is_absolute() or any(c in path for c in ":,\n\r\x00"):
                raise ValidationError("Cannot encode Overlay path")
            args += ["--overlay", path + ":ro"]
        if rootfs:
            if rootfs["driver"] == "tmpfs":
                args.append("--writable-tmpfs")
            else:
                args += ["--overlay", str(native_root / "rootfs.ext3")]
        for mount in request.mounts:
            args += ["--bind", mount.source + ":" + mount.target + (":ro" if mount.readonly else ":rw")]
        args += ["--pwd", request.workdir]
        fields = [key + "=" + value
                  for key, value in sorted(request.environment.items())
                  if not (rootfs and rootfs.get("apptainer_config") and key == "HOME")]
        if fields:
            # pflag uses CSV parsing only for two or more equals signs.
            # An identical singleton pair forces CSV parsing without
            # introducing another environment variable.
            if len(fields) == 1:
                fields = fields * 2
            stream = io.StringIO()
            csv.writer(stream, lineterminator="").writerow(fields)
            args += ["--env", stream.getvalue()]
        payload = list(request.command)
        if getattr(self, "setup_private_root", None) is not None:
            payload = ["/bin/bash", "--noprofile", "--norc", "-p", "/bpce-validation/guard.sh",
                       token, "validation-" + label, *payload]
        command = args + [str(image)] + payload
        if rootfs:
            from ..disposable import invocation_role
            event = {"role": invocation_role(self, request), "invocation_id": token, "image_identity": image.identity,
                     "rootfs": dict(rootfs, initial_state="fresh-empty-upper"),
                     "state": "planned", "cleanup": "not-started"}
            self.pending[tuple(command)] = (request, event)
            self.events.append(event)
        return command

    def _persist_disposable(self):
        self.event_sequence += 1
        atomic_json(self.attempt / ("runtime-event-%06d.json" % self.event_sequence), self.events)

    def _create_disposable(self, root, event):
        config = event["rootfs"].get("apptainer_config")
        if config is not None:
            source = getattr(self, "disposable_apptainer_config_path", None)
            if source is None:
                raise ValidationError("Missing frozen Apptainer configuration")
            data = Path(source).read_bytes()
            if hashlib.sha256(data).hexdigest() != config["sha256"]:
                raise ValidationError("Apptainer configuration changed during copy")
            directives = re.findall(rb"(?m)^[ \t]*mount slave[ \t]*=[ \t]*([^\s#]+)[^\n]*$", data)
            if directives != [b"no"]:
                raise ValidationError("Qualified Apptainer configuration requires mount slave = no")
            with (root / "apptainer.conf").open("xb") as stream:
                stream.write(data)
            (root / "apptainer.conf").chmod(0o400)
        work = root / "workdir"
        work.mkdir(mode=0o700)
        for name in ("tmp", "var_tmp"):
            directory = work / name
            directory.mkdir(mode=0o700)
            info = directory.stat()
            (root / "control" / (name + ".id")).write_text(f"{info.st_dev}:{info.st_ino}\n")
        env = self.host_env()
        if event["rootfs"]["driver"] != "ext3":
            return
        path = root / "rootfs.ext3"
        # An existing filename to overlay create could denote an existing SIF.
        if os.path.lexists(path):
            raise ValidationError("Disposable overlay destination already exists")
        size_mib = event["rootfs"]["size_mib"]
        space = os.statvfs(root)
        if not space.f_bavail or (space.f_files > 0 and not space.f_favail):
            raise ValidationError("DISPOSABLE_CREATE_FAILED: no free blocks or inodes for ext3")
        native = subprocess.run([self.executable, "overlay", "create", "--sparse", "--size",
                                 str(size_mib), str(path)], cwd=root, env=env,
                                stdin=subprocess.DEVNULL, capture_output=True, timeout=300,
                                text=True)
        if native.returncode != 0:
            raise ValidationError("DISPOSABLE_CREATE_FAILED: overlay create returned %d: %s"
                                  % (native.returncode, native.stderr.strip()[-2048:]))
        info = path.lstat()
        if (not stat.S_ISREG(info.st_mode) or info.st_nlink != 1
                or info.st_uid != os.getuid() or info.st_size != size_mib * 1024 * 1024):
            raise ValidationError("Disposable overlay is not a new owned filesystem image")
        path.chmod(0o600)
        event["private_overlay"] = {"inode": info.st_ino, "device": info.st_dev,
                                    "size_bytes": info.st_size}

    @contextmanager
    def command_scope(self, command):
        if not self.settings.get("backend_options", {}).get("rootfs"):
            yield
            return
        from ..disposable import finish_admission, prepare_admission, release_admission_root, retain_requested, timed_stage
        key = tuple(command)
        if key not in self.pending or self.active_disposable_event is not None:
            raise ValidationError("Unknown, reused or overlapping disposable SIF invocation")
        request, event = self.pending.pop(key)
        event["state"] = "creating"
        self._persist_disposable()
        root = None
        try:
            with timed_stage(event, "prepare"):
                root = prepare_admission(self, request)
                self.disposable_host_cwd = root
                self._create_disposable(root, event)
            event["state"] = "prepared"
            self._persist_disposable()
            self.active_disposable_event = event
            yield
            event["state"] = "process-returned"
            with timed_stage(event, "verify_evidence"):
                finish_admission(self, request, event)
            result = event.get("process_result") or {}
            if (result.get("state") not in ("COMPLETED", "FAILED")
                    or type(result.get("exit_code")) is not int
                    or not 0 <= result["exit_code"] < 128):
                raise ValidationError("DISPOSABLE_CLEANUP_UNCONFIRMED: no normal foreground return")
            # The native foreground exec waits for its contained PID namespace.
            # At abnormal exit the runtime/children may remain; retain all state.
            if event.get("admission", {}).get("status") != "verified":
                raise ValidationError("Disposable SIF namespace admission was not verified")
            with timed_stage(event, "cleanup"):
                retain = retain_requested(event)
                if retain:
                    overlay = root / "rootfs.ext3"
                    info = overlay.lstat()
                    expected = event["private_overlay"]
                    if (not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or
                            (info.st_dev, info.st_ino) != (expected["device"], expected["inode"])):
                        raise ValidationError("Retained overlay identity changed")
                    event["retained_state"] = {"kind": "sif-ext3", "locator": str(overlay.relative_to(self.attempt))}
                release_admission_root(self, request, root, retain=retain)
            event.update(state="exited", cleanup="retained" if retain else "removed",
                         release_basis="contained-foreground-exit-and-verified-namespace")
        except BaseException as exc:
            owned = request.invocation_id in self.disposable_owned_roots
            event.update(failed_stage=event["state"], state="failed",
                         error_type=type(exc).__name__, error=str(exc),
                         cleanup="unconfirmed" if owned else "not-created")
            raise
        finally:
            self.active_disposable_event = None
            self.disposable_host_cwd = None
            self._persist_disposable()

    def close(self):
        if not self.settings.get("backend_options", {}).get("rootfs") or self.closed:
            return
        for request, event in self.pending.values():
            event["cleanup"] = "not-created"
        self.pending.clear()
        if self.attempt is not None:
            atomic_json(self.attempt / "runtime-invocations.json", self.events)
        self.closed = True
