# SPDX-License-Identifier: Apache-2.0
"""RCloud b300 single-worker profile."""
from benchpark.directives import variant
from benchpark.spec import SystemSpec

CeRuntime = SystemSpec("rcloud.ce-runtime").system_class


class B300(CeRuntime):
    variant("queue", default="b300", values=("b300",))
    inventory = dict(arch="x86_64", cores=128, gpus=8, memory_gb=2015)
    requested_gpus = 1
