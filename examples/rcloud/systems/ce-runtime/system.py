# SPDX-License-Identifier: Apache-2.0
"""Bind a site-maintained SingularityCE deployment to an RCloud queue."""
import hashlib
import json
from pathlib import Path
import re

from benchpark.directives import variant
from benchpark.spec import SystemSpec

Base = SystemSpec("rcloud.ce-slurm").system_class


class CeRuntime(Base):
    time_limit_minutes = 1440
    variant("site_runtime", default="none", description="Absolute path to the approved RCloud runtime directory")

    def __init__(self, spec):
        values = spec.variants
        if "bank" in values:
            bank = values["bank"][0]
            if bank == "none" or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", bank):
                raise ValueError("Provide the assigned Slurm account with bank=ACCOUNT")
        root = Path(values["site_runtime"][0])
        if not root.is_absolute() or not root.is_dir() or root.is_symlink():
            raise ValueError("site_runtime must point to the approved RCloud deployment")
        manifest = root / "ce.json"
        if manifest.is_symlink():
            raise ValueError("Unexpected site manifest symlink")
        config = json.loads(manifest.read_bytes())
        for name, field in (("singularity_proot.py", "launcher_sha256"),
                            ("singularity_site.py", "adapter_sha256"),
                            ("backend-singularity.json", "options_sha256"),
                            ("approvals.json", "approvals_sha256"),
                            ("build-policy.json", "build_policy_sha256")):
            path = root / name
            if path.is_symlink() or hashlib.sha256(path.read_bytes()).hexdigest() != config[field]:
                raise ValueError("Site deployment mismatch: " + name)
        exe = root / "singularity_proot.py"
        options = root / "backend-singularity.json"
        if (values["singularity_executable"][0] not in ("singularity", str(exe))
                or values["backend_options_file"][0] not in ("none", str(options))):
            raise ValueError("Site runtime is fixed by the System deployment")
        super().__init__(spec)
        runtime = self.extension_settings["container"]["runtimes"]["singularity"]
        runtime.update(executable=str(exe), backend_options=json.loads(options.read_bytes())["singularity"])
