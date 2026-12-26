# SPDX-License-Identifier: Apache-2.0
"""Materialize the example System's CE deployment inside a fresh private prefix."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
from urllib.request import urlopen

CE = Path("/usr/bin/singularity")
PROOT_URL = "https://github.com/proot-me/proot/releases/download/v5.4.1/proot"
PROOT = {
    "x86_64": "19f44283f5c0e73091c60195f5fcd4f4c1165505e44410d434e2ab1b677c1a09",
    "aarch64": "94e1cdbc6ad99bde1e4af96a0b6bc57c603375e0e52805c6f1bc5673c2e94a7c",
}


def checksum(path):
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"Expected a regular RCloud file: {path.name}")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def publish(path, data):
    with path.open("x") as stream:
        json.dump(data, stream, sort_keys=True, indent=2)
        stream.write("\n")
    path.chmod(0o400)


def install_tool(root, arch, data):
    if hashlib.sha256(data).hexdigest() != PROOT[arch]:
        raise ValueError(f"Unexpected PRoot 5.4.1 binary for {arch}")
    target = root / arch / "proot"
    target.parent.mkdir(mode=0o700)
    with target.open("xb") as stream:
        stream.write(data)
    target.chmod(0o500)
    return str(target)


def deploy(root):
    # Fixed release approvals. Never derive permission from a local experiment.
    approvals = checksum(root / "approvals.json")
    policy = checksum(root / "build-policy.json")
    if (approvals != "e7f7ab0d56ade82e5ab672378ca82933ff615dba93167837b4912dca481e959c"
            or policy != "99c5396127ad7bb7bc6b6382a5a58dd08a69cfd2443ee4571ec5ec31a3c40d28"):
        raise ValueError("Unexpected RCloud example build permissions")
    launcher = root / "singularity_proot.py"
    manifest = dict(executable=str(CE), launcher_sha256=checksum(launcher),
                    adapter_sha256=checksum(root / "singularity_site.py"),
                    approvals_sha256=approvals, build_policy_sha256=policy, proot={})
    launcher.chmod(0o500)
    for arch in PROOT:
        source = os.environ.get("RCLOUD_PROOT_" + arch.upper())
        if source:
            manifest["proot"][arch] = install_tool(root, arch, Path(source).read_bytes())
    # The upstream release supplies a static x86-64 executable. Do not fetch
    # Linux tooling on machines without the matching SingularityCE runtime.
    if "x86_64" not in manifest["proot"] and CE.is_file() and os.access(CE, os.X_OK):
        result = subprocess.run([str(CE), "--version"], capture_output=True, text=True, timeout=15)
        if result.returncode == 0 and result.stdout.strip() == "singularity-ce version 4.1.1":
            with urlopen(PROOT_URL, timeout=60) as response:
                manifest["proot"]["x86_64"] = install_tool(root, "x86_64", response.read(16 << 20))
    options = root / "backend-singularity.json"
    publish(options, {"singularity": {
        "rootfs": {"driver": "tmpfs", "mode": "disposable"},
        "singularity_mount_policy": "ce-session-v2",
        "sif_build_policy": {"path": str(root / "approvals.json"), "sha256": approvals},
    }})
    manifest["options_sha256"] = checksum(options)
    publish(root / "ce.json", manifest)
    print("Installed RCloud System runtime. PRoot build targets:",
          ", ".join(sorted(manifest["proot"])) or "none")


if __name__ == "__main__":
    deploy(Path(__file__).resolve().parent / "runtime")
