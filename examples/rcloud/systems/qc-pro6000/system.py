# SPDX-License-Identifier: Apache-2.0
"""RCloud qc-pro6000 single-worker profile."""
from benchpark.directives import variant
from benchpark.spec import SystemSpec

CeRuntime = SystemSpec("rcloud.ce-runtime").system_class


class QcPro6000(CeRuntime):
    variant("queue", default="qc-pro6000", values=("qc-pro6000",))
    inventory = dict(arch="x86_64", cores=44, gpus=2, memory_gb=503)
    requested_gpus = 1
    setup_timeout_floor_seconds = 10800
