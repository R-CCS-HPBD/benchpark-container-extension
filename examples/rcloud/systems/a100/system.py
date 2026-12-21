# SPDX-License-Identifier: Apache-2.0
"""RCloud a100 single-worker profile."""
from benchpark.directives import variant
from benchpark.spec import SystemSpec

CeRuntime = SystemSpec("rcloud.ce-runtime").system_class


class A100(CeRuntime):
    variant("queue", default="a100", values=("a100",))
    inventory = dict(arch="x86_64", cores=128, gpus=8, memory_gb=1996)
