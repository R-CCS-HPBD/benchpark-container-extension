# SPDX-License-Identifier: Apache-2.0
"""RCloud qc-gh200 single-worker profile."""
from benchpark.directives import variant
from benchpark.spec import SystemSpec

CeRuntime = SystemSpec("rcloud.ce-runtime").system_class


class QcGh200(CeRuntime):
    variant("queue", default="qc-gh200", values=("qc-gh200",))
    inventory = dict(arch="aarch64", cores=72, gpus=1, memory_gb=478)
    requested_gpus = 1
