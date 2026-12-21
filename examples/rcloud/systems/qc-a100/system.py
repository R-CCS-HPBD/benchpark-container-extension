# SPDX-License-Identifier: Apache-2.0
"""RCloud qc-a100 single-worker profile."""
from benchpark.directives import variant
from benchpark.spec import SystemSpec

CeRuntime = SystemSpec("rcloud.ce-runtime").system_class


class QcA100(CeRuntime):
    variant("queue", default="qc-a100", values=("qc-a100",))
    inventory = dict(arch="x86_64", cores=128, gpus=8, memory_gb=3900)
    requested_gpus = 1

    def system_specific_variables(self):
        opts = super().system_specific_variables()
        opts["extra_batch_opts"] = f"--gres=gpu:{self.requested_gpus}"
        return opts
