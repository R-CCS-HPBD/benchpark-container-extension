# SPDX-License-Identifier: Apache-2.0
"""Plan-local ownership of prepared benchmark software (lifecycle B only)."""
from contextlib import contextmanager
import json
import os
from pathlib import Path
import re
import shutil
import uuid

from .contracts import BENCHMARK_GENERATION
from .resource_acquisition import resource_lock
from .util import ValidationError, atomic_json, identity, sha256


def managed(spec):
    return spec.get("preparation_lifecycle") == BENCHMARK_GENERATION


def require(ok, message):
    if not ok:
        raise ValidationError("Benchmark generation: " + message)


def read(path):
    require(not path.is_symlink(), "symlink at " + str(path))
    return json.loads(path.read_text())


def inode(path):
    s = path.lstat()
    return [s.st_dev, s.st_ino]


def sync_dir(path):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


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
        digest = state.pop("state_sha256")
        require(identity(state) == digest and state["plan"] == self.key, "state identity changed")
        self.base(state)
        return state

    def save(self, state):
        atomic_json(self.path, dict(state, state_sha256=identity(state)), replace=True)
        sync_dir(self.root)

    def base(self, state):
        gen = state["generation"]
        require(isinstance(gen, str) and re.fullmatch("[0-9a-f]{32}", gen), "invalid generation")
        path = self.root / "generations" / gen
        require(path.resolve() == path and inode(path) == state["inode"], "generation directory changed")
        return path

    def verify_release(self, state):
        base = self.base(state)
        name = state.get("receipt", "")
        require(re.fullmatch(r"release-[0-9a-f]{32}\.json", name), "invalid release receipt")
        path = base / name
        receipt = read(path)
        require(sha256(path) == state.get("receipt_sha256")
                and receipt["generation"] == state["generation"]
                and receipt["outcome"] == state["phase"], "release receipt mismatch")
        for name, original in state["targets"].items():
            target = base / name
            if state["phase"] == "consumed":
                require(not os.path.lexists(target), "consumed target still present")
            else:
                require(target.resolve(strict=True) == target and inode(target) == original,
                        "held dependency changed")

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
                    ready = self.base(state) / "ready"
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
            base = self.base(state)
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
                    and not (group/"closed.json").exists(), "rank not admitted")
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
                require(state["members"] == {str(p): "done" for p,_ in cases}
                        and len(cases) == self.spec["parallel"]["tasks"], "incomplete group release")
            else:
                require(len(cases) == 1 and cases[0][0] == owner, "unexpected serial attempt")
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
                    require(sha256(attempt/("prepared-"+name)) == sha256(ready/name), "missing retained " + name)
                for rel, meta in record["files"].items():
                    copy = attempt/"source-evidence/prepared-environment"/rel
                    require(copy.resolve() == copy and sha256(copy) == meta["sha256"], "retained evidence changed")
                events = obs["runtime_invocations"]
                require(events and all(e.get("cleanup") in ("removed","retained") for e in events),
                        "invocation release incomplete")
                for e in events:
                    if e["cleanup"] == "retained":
                        protected.append(dict(attempt=str(attempt), invocation=e["invocation_id"],
                                              dependencies=list(state["targets"]), image=record["image"]["identity"],
                                              retained_state=e.get("retained_state")))
                evidence.append({"attempt": str(attempt), "record": state["record"]})
            expected_targets = {"ready/layers"}
            if "benchmark_image_build" in self.spec:
                expected_targets.add("benchmark-images")
                build = record["builder"]["benchmark_image_build"]
                sif = base / "benchmark-images/objects" / build["key"] / "image.sif"
                require(Path(record["image"]["reference"]) == sif and sif.resolve() == sif
                        and sha256(sif) == build["output_sha256"], "owned child SIF mismatch")
            require(set(state["targets"]) == expected_targets, "invalid collection targets")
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
                for link in target.rglob("*"):
                    if link.is_symlink():
                        require(any(root in link.parents and root.resolve(strict=True) == root
                                    and link.resolve(strict=True).is_relative_to(root)
                                    for root in prefixes), "unexpected symlink in owned tree")
            policy = self.spec["runtime"]["backend_options"]["rootfs"].get("retention","discard")
            keep = bool(protected or policy == "retain" or (policy == "retain-on-failure" and code))
            decision = dict(self.binding(state), policy=policy, protected=protected, evidence=evidence,
                            targets=state["targets"], owner_exit=code, action="retain" if keep else "discard")
            state.update(phase="retaining" if keep else "reclaiming", protected=protected)
            state["decision"] = decision
            self.save(state)
            receipt = base / ("release-" + uuid.uuid4().hex + ".json")
            if not keep:
                for name in state["targets"]:
                    target = base/name
                    for _, _, _, dir_fd in os.fwalk(target, follow_symlinks=False):
                        os.fchmod(dir_fd, 0o700)
                    target.parent.chmod(0o700)
                    shutil.rmtree(target)
                    require(not os.path.lexists(target), "incomplete deletion")
                    sync_dir(target.parent)
            decision["outcome"] = "held" if keep else "consumed"
            atomic_json(receipt, decision)
            sync_dir(base)
            del state["decision"]
            state.update(phase=decision["outcome"], owner=None, receipt=receipt.name,
                         receipt_sha256=sha256(receipt))
            self.save(state)
            return dict(decision, receipt=str(receipt), receipt_sha256=sha256(receipt))
