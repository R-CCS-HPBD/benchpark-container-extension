# SPDX-License-Identifier: Apache-2.0
"""Shared site System for NVIDIA Slurm queues using SingularityCE."""
import hashlib
from pathlib import Path

from benchpark.spec import SystemSpec
from benchpark.system import JobQueue

Parent = SystemSpec("rcloud.rcloud-runtime").system_class


class CeSlurm(Parent):
    """A concrete site declares a queue, its inventory and its runtime binding."""

    provided_runtimes = ("singularity",)
    # A request is distinct from the number of GPUs physically present.
    requested_gpus = None
    # Opt in only on dedicated single-worker Systems with whole-node allocation.
    single_gpu_step = False

    def __init__(self, spec):
        if "queue" not in spec.variants or not hasattr(self, "inventory"):
            raise ValueError("Select a concrete site queue")
        queue = spec.variants["queue"][0]
        hw = self.inventory
        platform = {"x86_64": "linux/amd64", "aarch64": "linux/arm64"}[hw["arch"]]
        if (spec.variants["container_platform"][0] != platform
                or spec.variants["gpu_passthrough"][0] != "nvidia"):
            raise ValueError("System platform or GPU passthrough does not match inventory")
        if self.requested_gpus is not None and not (
            type(self.requested_gpus) is int and 1 <= self.requested_gpus <= hw["gpus"]
        ):
            raise ValueError("Invalid single-node GPU request")

        expected = CeSlurm.resource_location.parent / "rcloud-runtime/system.py"
        parent = Parent.resource_location / "system.py"
        if (expected.is_symlink() or expected.parent.is_symlink()
                or parent.resolve(strict=True) != expected.resolve(strict=True)
                or hashlib.sha256(parent.read_bytes()).hexdigest() != "7aa258b1e91f1bc16dee5dee4da5d984bc8d57c61a0407d1c59254ac1628b8d5"):
            raise ValueError("Unexpected RCloud runtime provider")
        super().__init__(spec)
        settings = self.extension_settings["container"]
        if (set(settings["runtimes"]) != {"singularity"}
                or settings["default_runtime"] != "singularity"
                or settings.get("setup_timeout_floor_seconds") != self.setup_timeout_floor_seconds):
            raise ValueError("Unexpected System runtime declaration")

        self.scheduler = "slurm"
        self.cpu_arch = hw["arch"]
        self.sys_cores_per_node = hw["cores"]
        self.sys_gpus_per_node = hw["gpus"]
        self.sys_mem_per_node_GB = hw["memory_gb"]
        self.queues = [JobQueue(queue, self.time_limit_minutes, 1)]

    def system_specific_variables(self):
        variables = super().system_specific_variables()
        if self.requested_gpus is not None:
            variables["n_gpus"] = self.requested_gpus
        return variables

    def write_system_dict(self, destdir):
        super().write_system_dict(destdir)
        if not self.single_gpu_step:
            return
        if self.requested_gpus != 1 or self.spec.variants["slurm_node_access"][0] == "shared":
            raise ValueError("A single GPU step needs one requested GPU on an exclusive node")

        from benchpark.paths import paths

        # Preserve Benchpark's scheduler directives, cleanup and result handling.
        source = paths.benchpark_root / "common-resources" / "execute_experiment.tpl"
        template = source.read_text()
        marker = "\n{pre_exec}\n{command}\n{post_exec}\n"
        if template.count(marker) != 1 or template.count("{command}") != 1:
            raise ValueError("Unexpected Benchpark execution template")
        step = (
            "\n{pre_exec}\n"
            "{single_rank_mpi_command} /bin/bash -s <<\\BPCE_STEP\n"
            "{command}\nBPCE_STEP\n"
            "rc=$?\n"
            'if [ "$rc" -ne 0 ]; then exit "$rc"; fi\n'
            "{post_exec}\n"
        )
        with (Path(destdir) / "execute_experiment.tpl").open("x") as out:
            out.write(template.replace(marker, step))
