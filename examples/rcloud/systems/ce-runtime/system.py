# SPDX-License-Identifier: Apache-2.0
"""Bind a site-maintained SingularityCE deployment to an RCloud queue."""
import hashlib
import json
from pathlib import Path
import re

from benchpark.directives import variant
from benchpark.spec import SystemSpec

Base = SystemSpec("rcloud.ce-slurm").system_class


def _deployment_object(path):
    # A repeated field must not silently select the last executable or policy.
    def unique(pairs):
        data = dict(pairs)
        if len(data) != len(pairs):
            raise ValueError("Duplicate RCloud field")
        return data

    try:
        data = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=unique)
        if not isinstance(data, dict):
            raise ValueError("expected an object")
        # This also rejects overflowing numbers such as 1e999.
        json.dumps(data, allow_nan=False)
        return data
    except (ValueError, RecursionError) as exc:
        raise ValueError(f"Invalid RCloud JSON in {path.name}: {exc}") from exc


class CeRuntime(Base):
    time_limit_minutes = 1440
    variant("site_runtime", default="auto", description="Installed RCloud runtime or an absolute site deployment path")

    def __init__(self, spec):
        values = spec.variants
        # The Core queue assertion may be disabled under Python optimization.
        # Only positive, bounded minute counts can be written to a Slurm script.
        minutes = str(values["timeout"][0])
        if not re.fullmatch(r"[0-9]+", minutes) or not 1 <= int(minutes) <= self.time_limit_minutes:
            raise ValueError(
                f"RCloud timeout must be an integer from 1 to {self.time_limit_minutes} minutes"
            )
        if "bank" in values:
            bank = values["bank"][0]
            if bank == "none" or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", bank):
                raise ValueError("Provide the assigned Slurm account with bank=ACCOUNT")
        selected = values["site_runtime"][0]
        if selected == "auto":
            root = CeRuntime.resource_location.parents[1] / "runtime"
            if not (root / "ce.json").is_file():
                raise ValueError("Missing installed RCloud runtime. Run install.sh in a fresh prefix "
                                 "or specify site_runtime=/absolute/site/deployment")
        else:
            root = Path(selected)
        if not root.is_absolute() or not root.is_dir() or root.is_symlink():
            raise ValueError("site_runtime must point to the approved RCloud deployment")
        manifest = root / "ce.json"
        if manifest.is_symlink() or not manifest.is_file():
            raise ValueError("Unexpected site manifest symlink")
        config = _deployment_object(manifest)
        command = config.get("executable")
        if not isinstance(command, str) or not Path(command).is_absolute() or "\x00" in command:
            raise ValueError("Expected an absolute RCloud runtime executable")
        if selected == "auto" and command != "/usr/bin/singularity":
            raise ValueError("Unexpected installed SingularityCE executable")
        for name, field in (("singularity_proot.py", "launcher_sha256"),
                            ("singularity_site.py", "adapter_sha256"),
                            ("backend-singularity.json", "options_sha256"),
                            ("approvals.json", "approvals_sha256"),
                            ("build-policy.json", "build_policy_sha256")):
            path = root / name
            if path.is_symlink() or not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != config.get(field):
                raise ValueError("Site deployment mismatch: " + name)
        exe = root / "singularity_proot.py"
        options = root / "backend-singularity.json"
        if (values["singularity_executable"][0] not in ("singularity", str(exe))
                or values["backend_options_file"][0] not in ("none", str(options))):
            raise ValueError("Site runtime is fixed by the System deployment")
        backend = _deployment_object(options).get("singularity")
        if not isinstance(backend, dict) or not exe.stat().st_mode & 0o100:
            raise ValueError("Incomplete RCloud runtime deployment")
        if selected == "auto":
            expected = {"path": str(root / "approvals.json"), "sha256": config["approvals_sha256"]}
            if backend.get("sif_build_policy") != expected:
                raise ValueError("Installed RCloud runtime is incomplete or has moved")
        super().__init__(spec)
        runtime = self.extension_settings["container"]["runtimes"]["singularity"]
        runtime.update(executable=str(exe), backend_options=backend)
