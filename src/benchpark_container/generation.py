# SPDX-License-Identifier: Apache-2.0
"""Plan-local ownership of prepared benchmark software (lifecycle B only)."""
from contextlib import contextmanager
import hashlib
import os
from pathlib import Path
import re
import shutil
import uuid

from .artifacts import _tree_paths
from .contracts import BENCHMARK_GENERATION
from .resource_acquisition import resource_lock
from .util import ValidationError, atomic_json, identity, sha256, strict_json


def managed(spec):
    return spec.get("preparation_lifecycle") == BENCHMARK_GENERATION


def require(ok, message):
    if not ok:
        raise ValidationError("Benchmark generation: " + message)


def read(path, expected=None):
    require(not path.is_symlink() and path.resolve() == path, "symlink at " + str(path))
    require(path.is_file(), "missing control file " + str(path))
    try:
        raw = path.read_bytes()
        data = strict_json(raw)
    except (OSError, ValueError) as error:
        raise ValidationError("Benchmark generation: invalid control data") from error
    require(isinstance(data, dict), "invalid control data")
    if expected is not None:
        require(hashlib.sha256(raw).hexdigest() == expected, "release receipt changed")
    return data


def inode(path):
    s = path.lstat()
    return [s.st_dev, s.st_ino]


def sync_dir(path):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _verify_child(base, record):
    """The per-generation store must own a single checked child and its lock."""
    from .image_build import _validate_cache
    build = record["builder"]["benchmark_image_build"]
    key = build["key"]
    require(isinstance(key, str) and re.fullmatch("[0-9a-f]{64}", key), "invalid owned child key")
    store = base / "benchmark-images"
    directory = store / "objects" / key
    sif = directory / "image.sif"
    lock = store / "locks" / (key + ".lock")
    require(Path(record["image"]["reference"]) == sif and sif.resolve() == sif
            and lock.resolve() == lock and lock.is_file() and lock.stat().st_size == 0,
            "owned child SIF mismatch")
    expected = {lock, directory / "record.json"} | {directory / rel for rel in build["files"]}
    allowed = {store / "objects", directory, store / "locks"}
    for path in _tree_paths(store):
        require(not path.is_symlink() and (
            path.is_dir() and (path in allowed or directory in path.parents)
            or path.is_file() and path in expected), "unrecorded owned child content")
    require(identity(_validate_cache(directory, build["request"])) == identity(build),
            "changed owned child record")


def _contents(target):
    # A cheap second inventory detects late changes without rehashing the SIF.
    return {p.relative_to(target): (s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_mode)
            for p in _tree_paths(target) for s in (p.lstat(),)}


def _reclaim(target, expected):
    def check_target():
        require(target.resolve() == target and inode(target) == expected, "changed owned target")
    check_target()
    parent_fd = os.open(target.parent, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        parent = os.fstat(parent_fd)
        check_target()
        for _, _, _, fd in os.fwalk(target.name, dir_fd=parent_fd, follow_symlinks=False):
            os.fchmod(fd, 0o700)
        os.fchmod(parent_fd, 0o700)
        try:
            check_target()
            require(os.path.samestat(parent, target.parent.lstat()), "changed owned target parent")
            shutil.rmtree(target)
            require(not os.path.lexists(target), "incomplete deletion")
            os.fsync(parent_fd)
        finally:
            os.fchmod(parent_fd, parent.st_mode & 0o7777)
    finally:
        os.close(parent_fd)


class Ownership:
    def __init__(self, spec, resources):
        self.spec = spec
        self.resources = Path(resources).resolve()
        self.key = identity(spec)
        self.root = self.resources.parent / "prepared" / self.key
        self.path = self.root / "state.json"
        self.lock = self.root.parent / ".locks" / (self.key + ".lock")

    def locked(self):
        require(self.root.resolve() == self.root and self.lock.resolve() == self.lock,
                "aliased plan or lock")
        return resource_lock(self.lock, self.spec["setup"]["timeout_seconds"])

    def load(self):
        require(self.root.resolve() == self.root, "aliased plan state")
        state = read(self.path)
        digest = state.pop("state_sha256", None)
        require(identity(state) == digest and state.get("plan") == self.key, "state identity changed")
        require(state.get("phase") in ("preparing", "setup-interrupted", "ready", "in-use",
                                       "interrupted", "retaining", "reclaiming", "consumed", "held")
                and isinstance(state.get("protected"), list), "invalid generation state")
        self.base(state)
        return state

    def save(self, state):
        atomic_json(self.path, dict(state, state_sha256=identity(state)), replace=True)
        sync_dir(self.root)

    def base(self, state):
        gen = state.get("generation")
        require(isinstance(gen, str) and re.fullmatch("[0-9a-f]{32}", gen), "invalid generation")
        path = self.root / "generations" / gen
        require(path.resolve() == path and path.is_dir() and identity(inode(path)) == identity(state.get("inode")),
                "generation directory changed")
        return path

    def _targets(self, state):
        base = self.base(state)
        expected = {"ready/layers"}
        if "benchmark_image_build" in self.spec:
            expected.add("benchmark-images")
        require(isinstance(state.get("targets"), dict) and set(state["targets"]) == expected,
                "invalid collection targets")
        for name, original in state["targets"].items():
            target = base / name
            if state["phase"] == "consumed":
                require(not os.path.lexists(target), "consumed target still present")
            else:
                require(target.resolve() == target and target.is_dir() and identity(inode(target)) == identity(original),
                        "changed owned target " + name)
        return base

    def _retention(self, protected, code):
        require(type(code) is int, "invalid owner exit code")
        policy = self.spec["runtime"]["backend_options"]["rootfs"].get("retention", "discard")
        require(policy in ("retain", "retain-on-failure", "discard"), "unknown retention policy")
        keep = bool(protected or policy == "retain" or (policy == "retain-on-failure" and code))
        return policy, keep

    def verify_release(self, state):
        base = self._targets(state)
        name = state.get("receipt", "")
        require(isinstance(name, str) and re.fullmatch(r"release-[0-9a-f]{32}\.json", name)
                and isinstance(state.get("receipt_sha256"), str), "invalid release receipt")
        receipt = read(base / name, state["receipt_sha256"])
        policy, keep = self._retention(state["protected"], receipt.get("owner_exit"))
        owner = receipt.get("owner")
        require(isinstance(owner, str) and owner, "invalid release receipt owner")
        members = state.get("members", {})
        if members:
            require(all(v == "done" and Path(owner) in Path(k).parents for k, v in members.items())
                    and len(members) == self.spec["parallel"]["tasks"], "invalid release receipt members")
        attempts = list(members) or [owner]
        evidence = receipt.get("evidence")
        require(isinstance(evidence, list) and len(evidence) == len(attempts)
                and all(isinstance(row, dict) and isinstance(row.get("attempt"), str) for row in evidence),
                "invalid release receipt evidence")
        expected = dict(self.binding(state), owner=owner, policy=policy, protected=state["protected"],
                        targets=state["targets"], owner_exit=receipt["owner_exit"],
                        action="retain" if keep else "discard", outcome="held" if keep else "consumed",
                        evidence=[{"attempt": p, "record": state["record"]} for p in sorted(attempts)])
        normalized = dict(receipt, evidence=sorted(evidence, key=lambda e: e["attempt"]))
        require(identity(normalized) == identity(expected) and state["phase"] == expected["outcome"],
                "release receipt mismatch")

    def ready(self):
        state = self.load()
        require(state["phase"] in ("ready", "held", "in-use"), "run Setup; state is " + state["phase"])
        return self.base(state) / "ready"

    @contextmanager
    def setup(self):
        with self.locked():
            if self.path.exists() or self.path.is_symlink():
                state = self.load()
                if state["phase"] in ("held", "consumed"):
                    self.verify_release(state)
                if state["phase"] in ("ready", "held"):
                    ready = self._targets(state) / "ready"
                    require(ready.is_dir() and not ready.is_symlink(), "missing available READY")
                    yield ready
                    return
                require(state["phase"] == "consumed", "Setup refused in state " + state["phase"])
            else:
                require(not self.root.exists(), "missing state for existing plan")
            base = self.root / "generations" / uuid.uuid4().hex
            base.mkdir(parents=True)
            state = dict(plan=self.key, generation=base.name, inode=inode(base),
                         phase="preparing", protected=[], owner=None)
            self.save(state)
            try:
                yield base / "ready"
                record = read(base / "ready/record.json")
                targets = ["ready/layers"]
                if "benchmark_image_build" in self.spec:
                    targets.append("benchmark-images")
                state.update(phase="ready", record=record["record_sha256"],
                             targets={name: inode(base / name) for name in targets})
                self.save(state)
            except BaseException:
                state["phase"] = "setup-interrupted"
                self.save(state)
                raise

    def claim(self, owner):
        with self.locked():
            state = self.load()
            require(state["phase"] in ("ready", "held"), "On refused; state is " + state["phase"])
            if state["phase"] == "held":
                self.verify_release(state)
            base = self._targets(state)
            require(read(base/"ready/ready.json")["record_sha256"] == state["record"], "READY mismatch")
            state.update(phase="in-use", owner=str(owner), members={})
            self.save(state)
            return self.binding(state)

    def interrupt(self, owner, reason):
        with self.locked():
            state = self.load()
            if state["phase"] == "in-use" and state["owner"] == str(owner):
                state.update(phase="interrupted", interruption=str(reason))
                self.save(state)

    def binding(self, state):
        return {k: state[k] for k in ("plan", "generation", "owner", "record")}

    def join(self, group, attempt):
        with self.locked():
            state = self.load()
            require(state["phase"] == "in-use" and state["owner"] == str(group)
                    and not os.path.lexists(group / "closed.json")
                    and group in attempt.parents and attempt.resolve() == attempt, "rank not admitted")
            require(read(group/"generation.json") == self.binding(state), "rank/group mismatch")
            require(str(attempt) not in state["members"], "duplicate rank attempt")
            state["members"][str(attempt)] = "active"
            self.save(state)
            return self.binding(state)

    def leave(self, group, attempt):
        with self.locked():
            state = self.load()
            require(state["phase"] == "in-use" and state["owner"] == str(group)
                    and state["members"].get(str(attempt)) == "active", "rank completion mismatch")
            state["members"][str(attempt)] = "done"
            self.save(state)

    def finish(self, owner, cases, code, *, parallel=False, unprofiled_attempts=()):
        from .disposable import _backing_path, _host_mounts
        from .setup_environment import _read_prepared
        with self.locked():
            state = self.load()
            require(state["phase"] == "in-use" and state["owner"] == str(owner), "owner mismatch")
            base = self.base(state)
            ready, record = _read_prepared(self.spec, self.resources, base/"ready", True)
            require(record["record_sha256"] == state["record"], "prepared record changed")
            if parallel:
                completed = {str(p): "done" for p, _ in cases}
                require(len(completed) == len(cases) == self.spec["parallel"]["tasks"]
                        and state["members"] == completed and all(owner in p.parents for p, _ in cases)
                        and (owner / "closed.json").is_file(), "incomplete group release")
                closure = read(owner / "closed.json")
                require(type(closure.get("launcher_exit_code")) is int
                        and not (closure["launcher_exit_code"] and not code), "invalid group release")
                require(read(owner / "generation.json") == self.binding(state), "changed group release binding")
            else:
                require(not state["members"] and len(cases) == 1 and cases[0][0] == owner,
                        "unexpected serial attempt")
            protected = list(state["protected"])
            evidence = []
            for attempt, cer in cases:
                obs = cer["observed"]
                require(obs.get("benchmark_generation") == self.binding(state)
                        and obs.get("disposable_integrity") == "verified"
                        and obs.get("prepared_environment_integrity_after") == "verified",
                        "release or fixed-input verification incomplete")
                if self.spec.get("profiler", {}).get("enabled") and not (
                        parallel and attempt in unprofiled_attempts):
                    result = cer["result"]
                    require(result.get("profiler_registration", {}).get("status") != "FAILED"
                            and result.get("profiler_diagnostic_error") is None
                            and result.get("profiler_status") is not None,
                            "required Profiler evidence unavailable")
                for name in ("ready.json", "record.json", "lock.json"):
                    retained = attempt / ("prepared-" + name)
                    require(retained.resolve() == retained and retained.is_file()
                            and not retained.samefile(ready / name)
                            and sha256(retained) == sha256(ready / name), "missing retained " + name)
                for rel, meta in record["files"].items():
                    copy = attempt/"source-evidence/prepared-environment"/rel
                    require(copy.resolve() == copy and copy.is_file() and not copy.samefile(ready / rel)
                            and sha256(copy) == meta["sha256"], "retained evidence changed")
                events = obs["runtime_invocations"]
                require(events and all(e.get("cleanup") in ("removed","retained") for e in events),
                        "invocation release incomplete")
                for e in events:
                    if e["cleanup"] == "retained":
                        protected.append(dict(attempt=str(attempt), invocation=e["invocation_id"],
                                              dependencies=list(state["targets"]), image=record["image"]["identity"],
                                              retained_state=e.get("retained_state")))
                evidence.append({"attempt": str(attempt), "record": state["record"]})
            self._targets(state)
            if "benchmark_image_build" in self.spec:
                _verify_child(base, record)
            inventory = {}
            mounts = _host_mounts()
            for name, expected in state["targets"].items():
                target = base/name
                require(target.resolve(strict=True) == target and inode(target) == expected,
                        "changed owned target " + name)
                require(not any(m.is_relative_to(base) for m in mounts), "remaining generation mount")
                device, source = _backing_path(target, mounts)
                require(not any(dev == device and root.is_relative_to(source)
                                for roots in mounts.values() for dev, root in roots),
                        "remaining generation bind mount")
                # _read_prepared verified each sealed prefix tree, including link text.
                prefixes = [ready / layer["path"] for layer in record.get("layers", [])]
                inventory[name] = _contents(target)
                for rel in inventory[name]:
                    link = target / rel
                    if link.is_symlink():
                        require(any(root in link.parents and root.resolve(strict=True) == root
                                    and link.resolve(strict=True).is_relative_to(root)
                                    for root in prefixes), "unexpected symlink in owned tree")
            policy, keep = self._retention(protected, code)
            decision = dict(self.binding(state), policy=policy, protected=protected, evidence=evidence,
                            targets=state["targets"], owner_exit=code, action="retain" if keep else "discard")
            state.update(phase="retaining" if keep else "reclaiming", protected=protected)
            state["decision"] = decision
            self.save(state)
            receipt = base / ("release-" + uuid.uuid4().hex + ".json")
            if not keep:
                self._targets(state)
                for name in state["targets"]:
                    require(_contents(base / name) == inventory[name], "changed owned target contents")
                for name, expected in state["targets"].items():
                    _reclaim(base / name, expected)
            decision["outcome"] = "held" if keep else "consumed"
            atomic_json(receipt, decision)
            sync_dir(base)
            del state["decision"]
            state.update(phase=decision["outcome"], owner=None, receipt=receipt.name,
                         receipt_sha256=sha256(receipt))
            self.save(state)
            return dict(decision, receipt=str(receipt), receipt_sha256=sha256(receipt))
