#!/usr/bin/python3 -IB
# SPDX-License-Identifier: Apache-2.0
"""SingularityCE site: CE PRoot builds, native CE validation and execution."""
import contextlib
import hashlib
import json
import os
import platform
import re
import stat
import shlex
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import singularity_site as native

PROOT = "19f44283f5c0e73091c60195f5fcd4f4c1165505e44410d434e2ab1b677c1a09"
ARCH = platform.machine()
POLICY = "singularity-ce-proot-amd64"
if ARCH == "aarch64":
    PROOT = "94e1cdbc6ad99bde1e4af96a0b6bc57c603375e0e52805c6f1bc5673c2e94a7c"
    POLICY = "singularity-ce-proot-arm64-static"
POLICY_SHA = native.PROFILE["build_policy_sha256"]
require = native.require


def digest(path):
    with path.open("rb") as f:
        h = hashlib.sha256()
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
        return h.hexdigest()


def private_dir(path):
    st = path.lstat()
    require(stat.S_ISDIR(st.st_mode) and st.st_uid == os.getuid() and
            not st.st_mode & 0o077, "expected a private directory: " + path.name)


def pinned_tool():
    tools = native.PROFILE["proot"]
    require(ARCH in tools, "No pinned PRoot installed for " + ARCH + ". See the RCloud install guide.")
    target = Path(tools[ARCH])
    require(target.is_absolute() and target.resolve(strict=True) == target and
            target.name == "proot", "unexpected site PRoot path")
    private_dir(target.parent)
    st = target.lstat()
    require(stat.S_ISREG(st.st_mode) and st.st_uid == os.getuid() and
            stat.S_IMODE(st.st_mode) == 0o500 and digest(target) == PROOT,
            "unexpected site PRoot binary")
    return target


def build_policy(root, text, machine):
    raw = (HERE / "build-policy.json").read_bytes()
    require(hashlib.sha256(raw).hexdigest() == POLICY_SHA, "site build policy changed")
    header, body = text.split("\n%post\n", 1)
    key = hashlib.sha256(body.encode()).hexdigest()
    policy = json.loads(raw).get(machine, {}).get(key)
    require(policy is not None, "unapproved build commands for this architecture")
    files = policy["files"]
    rows = [shlex.split(row) for row in header.split("\n%files\n", 1)[1].splitlines() if row.strip()]
    expected = ["/bpce-build/context/" + f for f in sorted(files)]
    expected += ["/bpce-build/inputs/" + f for f in sorted(policy["inputs"])]
    require(all(len(row) == 2 for row in rows) and [r[1] for r in rows] == expected,
            "unexpected build file destinations")
    for (source, _), name in zip(rows, sorted(files)):
        p = root / "context" / name
        require(source == str(p) and p.resolve(strict=True) == p, "unexpected build context source")
        st = p.lstat()
        require(stat.S_ISREG(st.st_mode) and st.st_nlink == 1 and st.st_uid == os.getuid()
                and digest(p) == files[name], "unexpected build context bytes or ownership")
    # Extension verifies the actual bytes. Bind the approved source identity
    # to the precise cache object; never change permissions on shared inputs.
    for (source, _), name in zip(rows[len(files):], sorted(policy["inputs"])):
        p = Path(source)
        require(p.parts[-4:] == ("bpce-inputs-v1", "objects", policy["inputs"][name], "payload")
                and p.resolve(strict=True) == p and p.is_file(), "unexpected acquisition source")
    return policy


@contextlib.contextmanager
def context_modes(root, policy):
    # Only private, verified copies needed by the final check change mode.
    context = root / "context"
    with contextlib.ExitStack() as restore:
        dirs = set()
        for name in policy["readable"]:
            rel = Path(name)
            for parent in reversed(rel.parents):
                p = context / parent
                if p in dirs:
                    continue
                st = p.lstat()
                require(stat.S_ISDIR(st.st_mode) and st.st_uid == os.getuid(), "unsafe context directory")
                restore.callback(p.chmod, stat.S_IMODE(st.st_mode))
                p.chmod(0o755)
                dirs.add(p)
            p = context / rel
            st = p.lstat()
            require(stat.S_ISREG(st.st_mode) and st.st_nlink == 1 and st.st_uid == os.getuid()
                    and digest(p) == policy["files"][name], "unexpected check input")
            restore.callback(p.chmod, stat.S_IMODE(st.st_mode))
            p.chmod(0o644)
        yield


def build(args):
    require(ARCH in ("x86_64", "aarch64"), "no pinned PRoot for this architecture")
    require(len(args) == 13 and args[:3] == ["build", "--fakeroot", "--notest"]
            and args[3:11:2] == ["--build-arg", "--build-arg", "--bind", "--bind"],
            "expected isolated CE build")
    out, definition = map(Path, args[-2:])
    root = out.parent
    require(root.is_absolute() and root.resolve() == root and root.name.startswith(".building-")
            and out.name == "image.sif" and not os.path.lexists(out) and
            definition == root/"image.def" and not definition.is_symlink(), "unexpected build paths")
    private_dir(root)
    cwd = Path.cwd()
    private_dir(cwd)
    for index, name, target in ((0, "tmp", "/tmp"), (1, "var-tmp", "/var/tmp")):
        p = cwd/name
        st = p.lstat()
        expected = "bpce_" + name.replace("-", "_") + f"={st.st_dev}:{st.st_ino}"
        require(stat.S_ISDIR(st.st_mode) and st.st_uid == os.getuid() and
                args[4+2*index] == expected and args[8+2*index] == f"{p}:{target}:rw",
                "unexpected temporary bind")
    text = definition.read_text()
    require(text.startswith("Bootstrap: localimage\nFrom: /") and
            re.findall(r"(?m)^%([a-zA-Z]+)", text) == ["files", "post", "test"] and
            'validation-test /bin/true' in text, "unexpected build definition")
    rule = build_policy(root, text, ARCH)
    # Only one explicitly selected build policy, no retry by relaxing CE checks.
    env = {k: os.environ[k] for k in ("HOME", "TMPDIR", "TMP", "TEMP", "XDG_CACHE_HOME",
           "XDG_CONFIG_HOME", "SINGULARITY_CACHEDIR", "SINGULARITY_TMPDIR")}
    env["PATH"] = "/usr/bin:/bin"
    proot = pinned_tool()
    env.update(PROOT_TMP_DIR=env["TMPDIR"], PATH=str(proot.parent)+":"+env["PATH"])
    actual = [native.CE, "build", *args[2:]]
    info = {"policy": POLICY, "requested": [str(HERE/Path(__file__).name), *args],
            "effective": actual, "definition_sha256": digest(definition), "proot_sha256": PROOT,
            "builder_sha256": digest(Path(__file__)), "sif_adapter_sha256": digest(HERE/"singularity_site.py"),
            "proot": str(proot), "child_umask": "0022", "site_policy_sha256": POLICY_SHA, "stage": rule["stage"],
            "temporary_context_modes": {k: rule["files"][k] for k in rule["readable"]}}
    with (root / "site-build.json").open("x") as f:
        json.dump(info, f, sort_keys=True, indent=2)
    print("SITE_BUILD="+POLICY+" PROOT_SHA256="+PROOT, flush=True)
    seen = False
    with context_modes(root, rule):
        with subprocess.Popen(actual, env=env, umask=0o022, stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT) as proc:
            for line in proc.stdout:
                if b"using proot to build unprivileged" in line.lower():
                    seen = True
                sys.stdout.buffer.write(line)
                sys.stdout.buffer.flush()
            rc = proc.wait()
    if rc:
        return rc if rc > 0 else 128 - rc
    require(seen, "PRoot build was not confirmed by CE")
    require(digest(definition) == info["definition_sha256"], "definition changed")
    native.align_new(out)
    out.chmod(0o600)
    return 0


if __name__ == "__main__":
    try:
        args = sys.argv[1:]
        sys.exit(build(args) if args[:1] == ["build"] else native.main(args))
    except (ValueError, OSError, subprocess.CalledProcessError) as exc:
        sys.exit("SITE_BUILD_ERROR " + str(exc))
