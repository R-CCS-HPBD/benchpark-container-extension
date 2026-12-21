# SPDX-License-Identifier: Apache-2.0
"""RCloud fs-h100 single-worker profile."""
from benchpark.directives import variant
from benchpark.spec import SystemSpec

CeRuntime = SystemSpec("rcloud.ce-runtime").system_class


class FsH100(CeRuntime):
    variant("queue", default="fs-h100", values=("fs-h100",))
    inventory = dict(arch="x86_64", cores=96, gpus=1, memory_gb=251)
    requested_gpus = 1
