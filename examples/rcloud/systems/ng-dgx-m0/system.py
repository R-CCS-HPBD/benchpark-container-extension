# SPDX-License-Identifier: Apache-2.0
"""RCloud ng-dgx-m0 single-worker profile."""
from benchpark.directives import variant
from benchpark.spec import SystemSpec

CeRuntime = SystemSpec("rcloud.ce-runtime").system_class


class NgDgxM0(CeRuntime):
    variant("queue", default="ng-dgx-m0", values=("ng-dgx-m0",))
    inventory = dict(arch="aarch64", cores=20, gpus=1, memory_gb=121)
    requested_gpus = 1
