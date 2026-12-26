# SPDX-License-Identifier: Apache-2.0
"""Host-side admission for one invocation of a native disposable rootfs."""
import hashlib
from io import StringIO
import os
import pkgutil
import platform
import re
import shutil
import stat
import uuid
from contextlib import contextmanager
from time import monotonic
from dataclasses import replace
from pathlib import Path, PurePosixPath

from .artifacts import content_identity
from .backends.base import Mount
from .util import ValidationError, atomic_json, sha256, strict, strict_json

CONTROL = "/bpce/.launch-admission"
GUARD_ARGV = ("/bin/bash", "--noprofile", "--norc", "-p", CONTROL + "/guard.sh")
EVIDENCE = "/bpce/.launch-evidence"
SCRIPT = "/bpce/benchmark.sh"
# Explicit, qualified Apptainer topology view (not fixed software inputs).
APPTAINER_SYSFS = ("/sys/devices", "/sys/bus", "/sys/class", "/sys/dev",
                   "/sys/module", "/sys/block", "/sys/fs/cgroup")
DIGEST = re.compile(r"[0-9a-f]{64}")
INTERNAL_CHILDREN = {CONTROL, EVIDENCE, SCRIPT, "/bpce/inputs", "/bpce/python",
                     "/bpce/tools", "/bpce/verified-inputs.json"}


def reject(detail):
    raise ValidationError("DISPOSABLE_MOUNT_REJECTED: " + str(detail))


def _absolute(value):
    return (isinstance(value, str) and value.startswith("/") and not value.startswith("//")
            and value == str(PurePosixPath(value)) and ".." not in PurePosixPath(value).parts
            and not any(c in value for c in "\0\n\r\t"))


def _digest(value):
    return isinstance(value, str) and DIGEST.fullmatch(value) is not None


def validate_rootfs(settings):
    options = settings["backend_options"]
    value = options["rootfs"]
    strict(value, {"mode", "driver", "size_mib", "mount_receipt", "apptainer_config", "retention"}, "rootfs", {"mode", "driver"})
    runtime = settings["runtime"]
    drivers = {"docker": ("native",), "apptainer": ("tmpfs", "ext3"),
               "singularity": ("tmpfs", "ext3")}
    if (value["mode"] != "disposable" or value["driver"] not in drivers.get(runtime, ())
            or options.get("tmp_sandbox") or options.get("ipc") == "host"
            or options.get("isolation", "contained") != "contained"):
        raise ValidationError("DISPOSABLE_UNSUPPORTED: incompatible runtime, rootfs or shared namespace")
    if value["driver"] == "ext3":
        if type(value.get("size_mib")) is not int or value["size_mib"] < 1:
            raise ValidationError("ext3 rootfs requires a positive integer size_mib")
    elif "size_mib" in value:
        raise ValidationError("size_mib applies only to ext3")
    retention = value.get("retention", "discard")
    if retention not in ("discard", "retain", "retain-on-failure"):
        raise ValidationError("Unknown disposable retention policy")
    if value["driver"] == "tmpfs" and retention != "discard":
        raise ValidationError("Disposable tmpfs cannot retain its rootfs")
    if "apptainer_config" in value:
        ref = value["apptainer_config"]
        strict(ref, {"path", "sha256"}, "Apptainer configuration reference", {"path", "sha256"})
        if runtime != "apptainer" or not _absolute(ref["path"]) or not _digest(ref["sha256"]):
            raise ValidationError("Invalid disposable Apptainer configuration reference")
    if "mount_receipt" in value:
        ref = value["mount_receipt"]
        strict(ref, {"path", "sha256"}, "mount receipt reference", {"path", "sha256"})
        if not _absolute(ref["path"]) or not _digest(ref["sha256"]):
            raise ValidationError("Invalid disposable mount receipt reference")


def invocation_role(rt, request):
    probe = getattr(rt, "disposable_probe_scratch", None)
    return "probe" if probe is not None and any(
        m.target == "/bpce" and Path(m.source) == probe for m in request.mounts) else "payload"


def retain_requested(event):
    if event.get("role") == "probe":
        return False
    policy = event.get("rootfs", {}).get("retention", "discard")
    result = event.get("process_result") or {}
    return policy == "retain" or (policy == "retain-on-failure" and
                                  (result.get("state") != "COMPLETED" or result.get("exit_code") != 0))


def _root(rt, request):
    token = request.invocation_id
    if not isinstance(token, str) or not re.fullmatch("[a-f0-9]{32}", token) or not rt.attempt:
        reject("missing owned invocation")
    return Path(rt.attempt) / ".runtime" / token


def plan_admission(rt, request):
    """Only reserve names here. Native commands have no effect until command_scope."""
    token = uuid.uuid4().hex
    request = replace(request, invocation_id=token)
    root = _root(rt, request)
    scratch = next((Path(m.source) for m in request.mounts if m.target == "/bpce" and not m.readonly), None)
    if scratch is None or scratch not in (rt.attempt / "scratch", getattr(rt, "disposable_probe_scratch", None)):
        reject("scratch is not owned by this attempt")
    script = scratch / "benchmark.sh"
    expected = getattr(rt, "disposable_script_sha256", None)
    if script.is_symlink() or not script.is_file() or sha256(script) != expected:
        reject("unverified benchmark script")
    existing = [m for m in request.mounts if m.target == SCRIPT]
    if existing and existing != [Mount(str(script), SCRIPT, True)]:
        reject("unexpected benchmark script mount")
    mounts = [m for m in request.mounts if m.target != SCRIPT]
    mounts.extend((Mount(str(root / "owner.sh"), SCRIPT, True),
                   Mount(str(root / "control"), CONTROL, True),
                   Mount(str(root / "observed"), EVIDENCE, False)))
    targets = {m.target for m in mounts}
    if len(targets) != len(mounts):
        reject("duplicate mount")
    for target in targets:
        if not _absolute(target) or target == "/":
            reject("invalid mount target " + target)
        parents = set(str(p) for p in PurePosixPath(target).parents) & targets
        if parents and not (parents == {"/bpce"} and target in INTERNAL_CHILDREN):
            reject("nested mount " + target)
    env = dict(request.environment)
    env.setdefault("HOME", "/bpce/home")
    if rt.settings["backend_options"]["rootfs"].get("apptainer_config"):
        if env["HOME"] != "/bpce/home":
            reject("qualified Apptainer profile requires HOME=/bpce/home")
        for target in targets:
            if target == "/bpce/home" or target == "/sys" or target.startswith("/sys/"):
                reject("target reserved by qualified Apptainer profile: " + target)
    request = replace(request, mounts=tuple(mounts), environment=env, command=(
        *GUARD_ARGV, token, rt.name, *request.command))
    rt.disposable_plans[token] = request
    return request


def _mount_path(value):
    # Kernel mountinfo uses octal escapes for spaces, tabs, newlines and backslashes.
    return re.sub(r"\\(040|011|012|134)", lambda m: chr(int(m[1], 8)), value)


def _host_mounts():
    with open("/proc/self/mountinfo", encoding="utf-8", errors="surrogateescape") as stream:
        mounts = {}
        for line in stream:
            _, _, device, root, target, _ = line.split(" ", 5)
            mounts.setdefault(Path(_mount_path(target)), []).append((device, Path(_mount_path(root))))
    return mounts


def _backing_path(source, mounts):
    """Find a source's physical subtree even when a host bind gives it two paths."""
    anchor = next(p for p in (source, *source.parents) if p in mounts)
    device = source.stat().st_dev
    number = f"{os.major(device)}:{os.minor(device)}"
    roots = {root for dev, root in mounts[anchor] if dev == number}
    if len(roots) != 1:
        reject("ambiguous host mount for " + str(source))
    return number, roots.pop() / source.relative_to(anchor)


def _source_id(path):
    info = path.stat()
    return f"{info.st_dev}:{info.st_ino}"


def _receipt(rt, root):
    ref = rt.settings["backend_options"]["rootfs"].get("mount_receipt")
    if ref is None:
        return {}
    path = Path(getattr(rt, "disposable_mount_receipt_path", None) or ref["path"])
    if not path.is_file() or path.is_symlink() or sha256(path) != ref["sha256"]:
        reject("site mount receipt digest mismatch")
    copied = root / "mount-receipt.json"
    shutil.copyfile(path, copied)
    if sha256(copied) != ref["sha256"]:
        reject("site mount receipt changed")
    receipt = strict_json(copied.read_bytes())
    declarations = _receipt_entries(receipt)
    if (receipt["runtime_sha256"] != sha256(Path(rt.executable))
            or receipt["runtime_version"] != rt.version() or receipt["architecture"] != platform.machine()
            or receipt["kernel"] != platform.release()):
        reject("site mount receipt does not match this execution node")
    for name, digest in receipt["configuration"].items():
        if sha256(Path(name)) != digest:
            reject("site configuration changed")
    entries = {}
    for target, mount in declarations.items():
        source = Path(mount["source"]).resolve(strict=True)
        if content_identity(source)["sha256"] != mount["sha256"]:
            reject("site mount source changed: " + target)
        entries[target] = (source, mount["fstype"])
    return entries


def _receipt_entries(receipt):
    """Validate the saved declaration without opening paths on a review host."""
    keys = {"schema_version", "runtime_sha256", "runtime_version", "architecture", "kernel",
            "configuration", "mounts"}
    strict(receipt, keys, "site mount receipt", keys)
    if (type(receipt["schema_version"]) is not int or receipt["schema_version"] != 1
            or not _digest(receipt["runtime_sha256"])
            or not all(isinstance(receipt[key], str) and receipt[key].strip()
                       for key in ("runtime_version", "architecture", "kernel"))):
        reject("invalid site mount receipt identity")
    config = receipt["configuration"]
    if not isinstance(config, dict) or not config:
        reject("site receipt requires pinned runtime configuration files")
    if any(not _absolute(name) or not _digest(digest) for name, digest in config.items()):
        reject("invalid site configuration reference")
    entries = {}
    if not isinstance(receipt["mounts"], list):
        reject("invalid site mount list")
    for m in receipt["mounts"]:
        keys = {"target", "source", "sha256", "fstype", "expected_mode", "class"}
        strict(m, keys, "qualified mount", keys)
        target = m["target"]
        if (not _absolute(target) or target == "/" or target in entries or not _absolute(m["source"])
                or not _digest(m["sha256"]) or not isinstance(m["fstype"], str)
                or not re.fullmatch(r"[a-zA-Z0-9_.-]+", m["fstype"])
                or m["expected_mode"] != "ro" or m["class"] != "fixed"):
            reject("site receipts only qualify exact immutable read-only mounts")
        if any(PurePosixPath(target).is_relative_to(t) or PurePosixPath(t).is_relative_to(target) for t in entries):
            reject("overlapping site mount receipt entries")
        entries[target] = m
    return entries


def _write_row(stream, *fields):
    if any(not isinstance(f, str) or not f or any(c in f for c in "\0\r\n\t") for f in fields):
        reject("unencodable mount observation")
    stream.write("\t".join(fields) + "\n")


def _ce_mount_table():
    """Read host propagation groups and identify actual source mounts by FD ID."""
    def decode(path):
        return Path(_mount_path(path))

    table, groups = {}, set()
    with open("/proc/self/mountinfo", encoding="utf-8", errors="surrogateescape") as f:
        for line in f:
            pre, post = line.split(" - ", 1)
            mid, _, dev, origin, point, _, *tags = pre.split()
            values = {}
            for tag in tags:
                match = re.fullmatch(r"(shared|master|propagate_from):([1-9][0-9]*)", tag)
                if match:
                    key, value = match.groups()
                    if key in values:
                        reject("ambiguous host propagation group")
                    groups.add(value)
                    values[key] = value
            # A private mount namespace taking a slave copy of a shared mount
            # receives from the original peer group. Otherwise use its master.
            sender = values.get("shared", values.get("master"))
            table[mid] = (dev, post.split()[0], decode(origin), decode(point), sender)
    return table, groups


def ce_mount_sources(rt, control, pairs):
    """Describe every exact declared bind; sender IDs are host-side evidence."""
    if rt.name != "singularity" or rt.settings["backend_options"]["singularity_mount_policy"] != "ce-session-v2":
        reject("invalid CE mount policy")
    table, groups = _ce_mount_table()
    (control / "ce-host-groups").write_text("".join(g + "\n" for g in sorted(groups)))
    with (control / "ce-sources.tsv").open("x") as f:
        for source, target in pairs:
            path = Path(source)
            fd = os.open(path, os.O_PATH | os.O_NOFOLLOW | os.O_CLOEXEC)
            try:
                st = os.fstat(fd)
                if not (stat.S_ISDIR(st.st_mode) or stat.S_ISREG(st.st_mode)):
                    continue
                with open("/proc/self/fdinfo/%d" % fd) as info:
                    mid = next((s.split()[1] for s in info if s.startswith("mnt_id:")), None)
                if mid not in table:
                    reject("missing host mount for " + target)
                dev, typ, origin, point, sender = table[mid]
                if (not path.is_relative_to(point) or path.resolve(strict=True) != path or
                        dev != f"{os.major(st.st_dev)}:{os.minor(st.st_dev)}" or
                        not os.path.samestat(st, path.stat())):
                    reject("host mount changed for " + target)
                _write_row(f, target, dev, typ, str(origin / path.relative_to(point)), sender or "-")
            finally:
                os.close(fd)
    (control / "ce-mount-policy").write_text("ce-session-v2\n")


def _validate_writable_tree(source):
    # Empty/owner-initialized directories are cheap to inspect. A regular file
    # with an external hard link could expose a different attempt or fixed input.
    for parent, dirs, files in os.walk(source, followlinks=False, onerror=lambda exc: reject(exc)):
        for name in dirs + files:
            path = Path(parent, name)
            info = path.lstat()
            if stat.S_ISLNK(info.st_mode):
                if not path.resolve(strict=True).is_relative_to(source):
                    reject("link outside writable root: " + str(path))
            elif stat.S_ISREG(info.st_mode):
                if info.st_nlink != 1:
                    reject("hard-linked file in writable root: " + str(path))
            elif not stat.S_ISDIR(info.st_mode):
                reject("special file in writable root: " + str(path))


def _attempt_marker(directory):
    """Match an actual CER attempt, not a similarly named application directory."""
    if not re.fullmatch(r"[0-9a-f]{32}", directory.name):
        return False
    path = directory / "started.json"
    if not path.is_file() or path.is_symlink():
        return False
    try:
        record = strict_json(path.read_bytes())
    except (UnicodeError, ValueError):
        return False
    return (isinstance(record, dict) and record.get("kind") == "benchpark-container-execution-record"
            and record.get("attempt_id") == directory.name and record.get("run_id") == directory.name)


def _reject_run_input(source, runs_root, target):
    if (source.is_relative_to(runs_root) or runs_root.is_relative_to(source)
            or any(_attempt_marker(path) for path in (source, *source.parents))):
        reject("run output used as immutable input: " + target)
    if source.is_dir():
        # A broad RO site/input bind can also expose other live run trees.
        for directory, _, files in os.walk(source, onerror=lambda exc: reject(exc)):
            if "started.json" in files and _attempt_marker(Path(directory)):
                reject("fixed input exposes another managed attempt: " + target)


def _check_writable_environment(request, group):
    for key in ("HOME", "XDG_CACHE_HOME", "XDG_CONFIG_HOME", "TMPDIR", "TMP", "TEMP"):
        path = request.environment.get(key)
        if path is None:
            continue
        if not _absolute(path):
            reject("expected an absolute private directory in " + key)
        view = PurePosixPath(path)
        if any(view.is_relative_to(parent) for parent in ("/proc", "/sys", "/dev")):
            if not view.is_relative_to("/dev/shm"):
                reject(key + " points into a runtime interface")
        covering = sorted((m for m in request.mounts if view.is_relative_to(m.target)),
                          key=lambda m: len(m.target), reverse=True)
        if covering and (covering[0].readonly or Path(covering[0].source) in group):
            reject(key + " points outside private writable state")


@contextmanager
def owner_probe_mounts(rt, scratch, mounts):
    """Keep every writable probe mount private, preserving container-side paths."""
    parent = rt.attempt / ".owner-probe-scratch"
    parent.mkdir(mode=0o700)
    owned = _source_id(parent)
    private = parent / "scratch"
    private.mkdir(mode=0o700)
    for child in ("work", "home", "cache", "tmp"):
        (private / child).mkdir(mode=0o700)
    shutil.copyfile(Path(scratch) / "benchmark.sh", private / "benchmark.sh")
    outputs = parent / "outputs"
    outputs.mkdir(mode=0o700)
    group = getattr(rt, "disposable_group_outputs", ())
    probe_mounts, replacements = [], {}
    for i, entry in enumerate(mounts):
        if entry["readonly"]:
            probe_mounts.append(entry)
            continue
        source = Path(entry["resolved_source"])
        if (entry.get("location") != "attempt" or source.resolve(strict=True) != source
                or source.parent != rt.attempt / "outputs" and source not in group):
            reject("unowned writable output requested for owner probe: " + entry["target"])
        dest = outputs / str(i)
        dest.mkdir(mode=0o700)
        replacements[entry["target"]] = dest
        probe_mounts.append(dict(entry, resolved_source=str(dest)))
    rt.disposable_probe_scratch = private
    rt.disposable_probe_outputs = replacements
    try:
        yield private, probe_mounts
        # The native scope confirmed release. Keep the probe state on an
        # exception, out of both the workload and CER outputs.
        if (parent.resolve(strict=True) != parent or _source_id(parent) != owned
                or any(path.is_relative_to(parent) for path in _host_mounts())):
            reject("unconfirmed owner probe workspace release")
        shutil.rmtree(parent)
    finally:
        del rt.disposable_probe_scratch
        del rt.disposable_probe_outputs


def _emit_mounts(rt, request, root, manifest):
    fixed = {k: Path(v) for k, v in getattr(rt, "disposable_fixed_mounts", {}).items()}
    fixed.update({m.target: Path(m.source) for m in getattr(rt, "prepared_prefixes", ())})
    if getattr(rt, "verified_input_handoff", None):
        m = rt.verified_input_handoff[0]
        fixed[m.target] = Path(m.source)
    fixed.update({CONTROL: root / "control", SCRIPT: root / "owner.sh",
                  "/bpce-profiler-attempt/profiler-prepared": rt.attempt / "profiler-prepared"})
    private = {"/bpce": (rt.attempt / "scratch", getattr(rt, "disposable_probe_scratch", None)),
               EVIDENCE: (root / "observed",),
               "/bpce-profiler-attempt/profiler": (rt.attempt / "profiler",),
               "/bpce-profiler-attempt/coordination": (rt.attempt / "coordination",)}
    probe_scratch = getattr(rt, "disposable_probe_scratch", None)
    is_probe = probe_scratch is not None and any(
        m.target == "/bpce" and Path(m.source) == probe_scratch for m in request.mounts)
    if is_probe:
        probe_outputs = getattr(rt, "disposable_probe_outputs", {})
        private.update({target: (source,) for target, source in probe_outputs.items()})
    runs_root = Path(getattr(rt, "disposable_runs_root", rt.attempt.parent))
    group = set(map(Path, getattr(rt, "disposable_group_outputs", ())))
    site = _receipt(rt, root)
    _check_writable_environment(request, group)
    host_mounts = _host_mounts()
    devices = sorted({dev for entries in host_mounts.values() for dev, _ in entries})
    (root / "control/host-devices").write_text("\n".join(devices) + "\n")
    readonly, writable = set(), set()
    with manifest.open("x", encoding="utf-8") as stream:
        for m in request.mounts:
            source = Path(m.source)
            if source.resolve(strict=True) != source or any(p != source and p.is_relative_to(source) for p in host_mounts):
                reject("aliased or recursively mounted source " + m.source)
            fstype = "-"
            if m.target in site:
                expected, fstype = site.pop(m.target)
                if not m.readonly or source != expected or (m.target in fixed and fixed[m.target] != source):
                    reject("site receipt contradicts mount " + m.target)
                fixed[m.target] = expected
            if m.readonly:
                if fixed.get(m.target) != source:
                    reject("mount without a verified fixed source: " + m.target)
                if m.target not in (CONTROL, SCRIPT, "/bpce-profiler-attempt/profiler-prepared", "/bpce/verified-inputs.json"):
                    _reject_run_input(source, runs_root, m.target)
                readonly.add(source)
                kind = "fixed"
            else:
                if source in private.get(m.target, ()):
                    kind = "private"
                elif is_probe:
                    reject("probe may only write to its own output: " + m.target)
                elif source.parent == rt.attempt / "outputs" and source.is_dir():
                    kind = "output"
                elif source in group and source.is_dir():
                    kind = "group"
                else:
                    reject("shared or unowned writable mount: " + m.target)
                if not source.is_dir():
                    reject("non-directory writable source: " + m.target)
                if source in host_mounts:
                    reject("writable source must be a freshly owned directory: " + m.target)
                writable.add(source)
                if kind != "group":  # peers may already be producing group outputs
                    _validate_writable_tree(source)
            _write_row(stream, m.target, "ro" if m.readonly else "rw", kind,
                       _source_id(source), fstype, "-")
        if rt.settings["backend_options"]["rootfs"].get("apptainer_config"):
            scratch = next(Path(m.source) for m in request.mounts if m.target == "/bpce")
            home = scratch / "home"
            if home.resolve(strict=True) != home or not home.is_dir() or home in host_mounts:
                reject("invalid private home")
            for target in APPTAINER_SYSFS:
                source = Path(target)
                if source.resolve(strict=True) != source or not source.is_dir() or any(
                        p != source and p.is_relative_to(source) for p in host_mounts):
                    reject("unqualified topology source: " + target)
                fstype = "cgroup2" if target == "/sys/fs/cgroup" else "sysfs"
                _write_row(stream, target, "ro", "runtime-interface", _source_id(source), fstype, "-")
            (root / "control/qualified-apptainer").write_text(_source_id(home) + "\n")
        for target, (source, fstype) in site.items():
            if any(target == t or PurePosixPath(target).is_relative_to(t)
                   or PurePosixPath(t).is_relative_to(target) for t in (m.target for m in request.mounts)):
                reject("site mount overlaps a declared mount: " + target)
            if any(p != source and p.is_relative_to(source) for p in host_mounts):
                reject("recursive site mount")
            _reject_run_input(source, runs_root, target)
            readonly.add(source)
            _write_row(stream, target, "ro", "fixed", _source_id(source), fstype, "-")
    writable_backing = [_backing_path(path, host_mounts) for path in writable]
    for source in readonly:
        device, fixed = _backing_path(source, host_mounts)
        if any(dev == device and (fixed.is_relative_to(w) or w.is_relative_to(fixed))
               for dev, w in writable_backing):
            reject("read-only and writable sources overlap: " + str(source))


def _control_inputs(root):
    """Capture just the host-owned launch files, never the writable workload."""
    control, observed = root / "control", root / "observed"
    if any(p.is_symlink() or not p.is_dir() for p in (control, observed)):
        reject("changed admission directories")
    inputs = {"control": _source_id(control), "observed": _source_id(observed)}
    for path in (root / "owner.sh", *control.iterdir(), root / "mount-receipt.json",
                 root / "apptainer.conf"):
        if path.parent == root and not os.path.lexists(path) and path.name != "owner.sh":
            continue
        if path.is_symlink() or not path.is_file() or path.stat().st_nlink != 1:
            reject("changed admission input: " + path.name)
        inputs[str(path.relative_to(root))] = sha256(path)
    return inputs


def _check_inputs(rt, request, root):
    owned = rt.disposable_owned_roots.get(request.invocation_id)
    if (not owned or root.resolve(strict=True) != root or _source_id(root) != owned["root"]
            or owned["inputs"] != _control_inputs(root)):
        reject("changed admission inputs")
    return owned["inputs"]


def prepare_admission(rt, request):
    root = _root(rt, request)
    if rt.disposable_plans.pop(request.invocation_id, None) is not request:
        reject("invocation plan was not issued or has already been consumed")
    root.parent.mkdir(mode=0o700, exist_ok=True)
    owner = root.parent.lstat()
    if (root.parent.resolve(strict=True) != root.parent or not stat.S_ISDIR(owner.st_mode)
            or owner.st_uid != os.getuid() or owner.st_mode & 0o077):
        reject("aliased or non-private control root")
    root.mkdir(mode=0o700)
    owned = {"root": _source_id(root)}
    rt.disposable_owned_roots[request.invocation_id] = owned
    try:
        _stage(rt, request, root)
        owned["inputs"] = _control_inputs(root)
    except BaseException:
        # No native creation or launch has started at this point.
        remove_admission_root(rt, request, root)
        raise
    return root


def _stage(rt, request, root):
    control = root / "control"
    control.mkdir(mode=0o700)
    (root / "observed").mkdir(mode=0o700)
    scratch = Path(next(m.source for m in request.mounts if m.target == "/bpce"))
    script = scratch / "benchmark.sh"
    if script.is_symlink():
        reject("symlinked owner script")
    shutil.copyfile(script, root / "owner.sh")
    if sha256(root / "owner.sh") != rt.disposable_script_sha256:
        reject("owner script changed before admission")
    (root / "owner.sh").chmod(0o400)
    guard = pkgutil.get_data(__package__, "resources/disposable_guard.sh")
    if not guard:
        reject("missing bundled guard")
    (control / "guard.sh").write_bytes(guard)
    with (control / "host-namespaces.tsv").open("x") as stream:
        for name in ("mnt", "ipc", "pid"):
            _write_row(stream, name, _source_id(Path("/proc/self/ns", name)))
    # All nested binds need a placeholder inside this particular /bpce mount.
    for mount in request.mounts:
        if mount.target not in ("/bpce/inputs", "/bpce/tools", "/bpce/python", "/bpce/verified-inputs.json"):
            continue
        placeholder = scratch / PurePosixPath(mount.target).name
        if mount.target == "/bpce/verified-inputs.json":
            if not placeholder.exists():
                with placeholder.open("xb"):
                    pass
            if placeholder.is_symlink() or not placeholder.is_file() or placeholder.stat().st_size:
                reject("invalid receipt mountpoint")
        else:
            placeholder.mkdir(mode=0o700, exist_ok=True)
            if placeholder.is_symlink() or not placeholder.is_dir() or any(placeholder.iterdir()):
                reject("invalid fixed-input mountpoint: " + mount.target)
    # Make real targets in the writable scratch before mounting RO children.
    # Guard and evidence directories are reserved for this invocation.
    for target in (CONTROL, EVIDENCE):
        placeholder = scratch / PurePosixPath(target).name
        placeholder.mkdir(mode=0o700, exist_ok=True)
        if placeholder.is_symlink() or not placeholder.is_dir() or any(placeholder.iterdir()):
            reject("reserved nonempty or aliased mountpoint: " + target)
    _emit_mounts(rt, request, root, control / "expected.tsv")
    if "singularity_mount_policy" in rt.settings.get("backend_options", {}):
        ce_mount_sources(rt, control, [(m.source, m.target) for m in request.mounts])


def bind_docker_generated(rt, request, info):
    """Tie Engine-generated /etc files to this verified container, before start."""
    cid = info["Id"]
    if not re.fullmatch(r"[a-f0-9]{64}", cid):
        reject("invalid Docker container ID")
    root = _root(rt, request)
    inputs = _check_inputs(rt, request, root)
    manifest = root / "control/expected.tsv"
    original = manifest.read_bytes()
    if hashlib.sha256(original).hexdigest() != inputs["control/expected.tsv"]:
        reject("changed admission manifest")
    with StringIO() as stream:
        for field, name in (("HostsPath", "hosts"), ("HostnamePath", "hostname"),
                            ("ResolvConfPath", "resolv.conf")):
            path = info.get(field)
            suffix = "/containers/" + cid + "/" + name
            if not _absolute(path) or not path.endswith(suffix):
                reject("unconfirmed Docker-generated mount: " + name)
            _write_row(stream, "/etc/" + name, "rw", "engine", "-", "-", suffix)
        extra = stream.getvalue().encode("utf-8")
    with manifest.open("ab") as output:
        output.write(extra)
    inputs["control/expected.tsv"] = hashlib.sha256(original + extra).hexdigest()
    _check_inputs(rt, request, root)


def validate_mount_history(expected, lines, *, site_receipt=None, runtime_version=None):
    """Cross-check saved modes and coverage. Only the live guard sees file IDs."""
    targets = {}
    for row in expected:
        fields = row.split("\t")
        if (len(fields) != 6 or not all(fields) or not _absolute(fields[0]) or fields[0] == "/"
                or fields[0] in targets or fields[1] not in ("ro", "rw")):
            reject("invalid recorded mount plan")
        dest, mode, kind, source_id, filesystem, suffix = fields
        if kind == "engine":
            if (mode != "rw" or source_id != "-" or filesystem != "-"
                    or not re.fullmatch(r"/containers/[0-9a-f]{64}/(hosts|hostname|resolv\.conf)", suffix)
                    or dest != "/etc/" + suffix.rsplit("/", 1)[-1]):
                reject("invalid Engine mount plan")
        elif (kind not in ("private", "output", "group", "fixed", "runtime-interface")
              or (mode == "ro") != (kind in ("fixed", "runtime-interface"))
              or suffix != "-" or not re.fullmatch(r"[0-9]+:[0-9]+", source_id)):
            reject("invalid recorded mount plan entry")
        targets[dest] = (mode, kind, filesystem, suffix)
    for dest, kind in (("/bpce", "private"), (SCRIPT, "fixed"), (CONTROL, "fixed"), (EVIDENCE, "private")):
        if dest not in targets or targets[dest][1] != kind:
            reject("incomplete invocation mount plan")
    if site_receipt is not None:
        declarations = _receipt_entries(site_receipt)
        if site_receipt["runtime_version"] != runtime_version:
            reject("site receipt runtime version differs from execution")
        for dest, mount in declarations.items():
            if targets.get(dest) != ("ro", "fixed", mount["fstype"], "-"):
                reject("site receipt contradicts mount plan: " + dest)
    seen = set()
    for line in lines:
        head, _, tail = line.partition(" - ")
        pre, post = head.split(), tail.split()
        if (len(pre) < 6 or len(post) < 3 or not re.fullmatch("[0-9]+", pre[0])
                or not re.fullmatch("[0-9]+", pre[1]) or not re.fullmatch("[0-9]+:[0-9]+", pre[2])):
            reject("invalid recorded mountinfo")
        dest = _mount_path(pre[4])
        flags = set(pre[5].split(",")) & {"ro", "rw"}
        if not dest.startswith("/") or dest in seen or len(flags) != 1:
            reject("invalid or stacked recorded mountinfo")
        seen.add(dest)
        mode = "ro" if "ro" in post[2].split(",") else flags.pop()
        if dest == "/" and mode != "rw":
            reject("read-only disposable root in mountinfo")
        if dest in targets:
            required, kind, fs, suffix = targets[dest]
            if (required != mode or fs not in ("-", post[0])
                    or (kind == "engine" and not _mount_path(pre[3]).endswith(suffix))):
                reject("mountinfo contradicts the mount plan: " + dest)
    if "/" not in seen or not set(targets) <= seen:
        reject("missing planned targets in mountinfo")


def _read_observation(observed, name, limit):
    path = observed / name
    if (observed.is_symlink() or not path.is_file() or path.is_symlink()
            or path.stat().st_nlink != 1 or path.stat().st_size > limit):
        reject("missing/invalid guard evidence: " + name)
    return path.read_bytes()


def finish_admission(rt, request, event):
    token = request.invocation_id
    root = _root(rt, request)
    event["admission"] = {"status": "failed", "scope": "managed-filesystem"}
    inputs = _check_inputs(rt, request, root)
    observed = root / "observed"
    raw = _read_observation(observed, "mountinfo", 16 * 1024 * 1024)
    path = rt.attempt / ("mounts-" + token + ".json")
    if path.exists() or path.is_symlink():
        reject("duplicate mount evidence")
    try:
        if _read_observation(observed, "accepted", 64) != (token + "\n").encode():
            reject("guard did not accept this invocation")
        observed_digest = _read_observation(observed, "mountinfo.sha256", 128).decode("ascii").strip()
        if (not raw or not raw.endswith(b"\n") or not _digest(observed_digest)
                or observed_digest != hashlib.sha256(raw).hexdigest()):
            reject("incomplete or changed guard mount evidence")
        lines = raw.decode("utf-8").removesuffix("\n").split("\n")
        namespaces = _observed_namespaces(observed)
    except (ValueError, OSError) as exc:
        # Preserve the rejected snapshot even when native cleanup removes its
        # only copy. A diagnostic never qualifies as successful admission.
        atomic_json(path, {"invocation_id": token, "mount_contract": "managed-storage-v1", "status": "failed", "error": str(exc),
                           "mountinfo": raw.decode("utf-8", errors="backslashreplace").splitlines()})
        event["admission"].update(observed_mounts_file=path.name, observed_mounts_sha256=sha256(path))
        raise
    manifest = (root / "control/expected.tsv").read_bytes()
    digest = hashlib.sha256(manifest).hexdigest()
    if digest != inputs["control/expected.tsv"]:
        reject("changed admission manifest")
    expected = manifest.decode("utf-8").removesuffix("\n").split("\n")
    validate_mount_history(expected, lines)
    receipt = root / "mount-receipt.json"
    profile = {}
    if "singularity_mount_policy" in rt.settings.get("backend_options", {}):
        profile = {"singularity_mount_policy": rt.settings["backend_options"]["singularity_mount_policy"],
                   "ce_sources": (root / "control/ce-sources.tsv").read_text().splitlines(),
                   "ce_host_groups": (root / "control/ce-host-groups").read_text().splitlines()}
    atomic_json(path, {**profile, "invocation_id": token, "mount_contract": "managed-storage-v1", "mount_plan_sha256": digest,
        "namespaces": namespaces, "mountinfo_sha256": observed_digest,
        "expected_mounts": expected, "mountinfo": lines,
        "site_receipt": strict_json(receipt.read_bytes()) if receipt.exists() else None})
    event["admission"] = {"status": "verified", "scope": "managed-filesystem",
        "mount_contract": "managed-storage-v1",
        "mount_plan_sha256": digest, "observed_mounts_file": path.name,
        "observed_mounts_sha256": sha256(path)}


def _observed_namespaces(observed):
    namespaces = {}
    for row in _read_observation(observed, "namespaces.tsv", 512).decode("ascii").splitlines():
        fields = row.split("\t")
        if len(fields) != 2 or fields[0] in namespaces or not re.fullmatch(r"[0-9]+:[0-9]+", fields[1]):
            reject("invalid private namespace evidence")
        namespaces[fields[0]] = fields[1]
    if len(set(namespaces.values())) != 3:
        reject("incomplete or duplicate private namespace evidence")
    if (set(namespaces) != {"mnt", "ipc", "pid"}
            or any(value == _source_id(Path("/proc/self/ns", name)) for name, value in namespaces.items())):
        reject("missing or shared native namespace")
    return namespaces


def release_admission_root(rt, request, root, *, retain=False):
    if (root != _root(rt, request) or root.resolve(strict=True) != root
            or _source_id(root) != rt.disposable_owned_roots.get(request.invocation_id, {}).get("root")
            or any(path.is_relative_to(root) for path in _host_mounts())):
        reject("unconfirmed ownership or mount under invocation path")
    if not retain:
        shutil.rmtree(root)
    del rt.disposable_owned_roots[request.invocation_id]


def remove_admission_root(rt, request, root):
    release_admission_root(rt, request, root)


@contextmanager
def timed_stage(event, name):
    """Record only host operations for the opted-in invocation, including failed attempts."""
    if "rootfs" not in event:
        yield
        return
    start = monotonic()
    try:
        yield
    finally:
        event.setdefault("host_stage_seconds", {})[name] = monotonic() - start
