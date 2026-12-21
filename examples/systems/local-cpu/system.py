# SPDX-License-Identifier: Apache-2.0
"""One CPU process on Linux with a local Apptainer installation."""
from pathlib import Path
import platform
import sys

from benchpark.directives import variant
from benchpark.system import System


class LocalCpu(System):
    variant("image_cache", default="auto", description="Shared local cache directory")
    variant("runtime_executable", default="apptainer", description="Apptainer executable")
    id_to_resources = {"default": {"sys_cores_per_node": 1, "scheduler": "mpi"}}

    def __init__(self, spec):
        super().__init__(spec)
        self.sys_cores_per_node = 1
        self.scheduler = "mpi"
        if platform.system() != "Linux" or platform.machine() != "x86_64":
            raise ValueError("These CPU examples require Linux x86_64")
        execution = {"worker_python": sys.executable, "gpu": "none"}
        cache = spec.variants["image_cache"][0]
        if cache != "auto":
            execution["image_cache"] = str(Path(cache).expanduser().resolve())
        self.extension_settings = {"container": {
            "schema_version": 3, "platform": "linux/amd64", "default_runtime": "apptainer",
            "runtimes": {"apptainer": {"executable": spec.variants["runtime_executable"][0]}},
            "execution": execution, "artifact_roots": {},
        }}

    def compute_software_section(self):
        return {"software": {"packages": {}}}
