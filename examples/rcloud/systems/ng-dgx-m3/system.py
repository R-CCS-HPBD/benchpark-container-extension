# SPDX-License-Identifier: Apache-2.0
"""RCloud ng-dgx-m3 single-worker profile."""
from benchpark.directives import variant
from benchpark.spec import SystemSpec

CeRuntime = SystemSpec("rcloud.ce-runtime").system_class


class NgDgxM3(CeRuntime):
    variant("queue", default="ng-dgx-m3", values=("ng-dgx-m3",))
    inventory = dict(arch="aarch64", cores=20, gpus=1, memory_gb=121)
    requested_gpus = 1
