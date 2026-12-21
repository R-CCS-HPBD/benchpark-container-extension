# SPDX-License-Identifier: Apache-2.0
"""RCloud qc-h100 single-worker profile."""
from benchpark.directives import variant
from benchpark.spec import SystemSpec

CeRuntime = SystemSpec("rcloud.ce-runtime").system_class


class QcH100(CeRuntime):
    variant("queue", default="qc-h100", values=("qc-h100",))
    inventory = dict(arch="x86_64", cores=128, gpus=3, memory_gb=1510)
    requested_gpus = 1
    single_gpu_step = True
