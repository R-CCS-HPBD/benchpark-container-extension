# SPDX-License-Identifier: Apache-2.0
"""RCloud ai-h100l single-worker profile."""
from benchpark.directives import variant
from benchpark.spec import SystemSpec

CeRuntime = SystemSpec("rcloud.ce-runtime").system_class


class AiH100l(CeRuntime):
    variant("queue", default="ai-h100l", values=("ai-h100l",))
    inventory = dict(arch="x86_64", cores=16, gpus=1, memory_gb=251)
    variant("bank", default="none", description="Required Slurm account")
