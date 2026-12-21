# SPDX-License-Identifier: Apache-2.0
from ramble.appkit import *


class Mobilenetv3Small(ExecutableApplication):
    name = "mobilenetv3-small"
    executable("run", "{bpce_python} /bench/run.py {repeats}", use_mpi=False)
    workload("cpu", executables=["run"])
    workload_variable("repeats", default="10", description="Measured iterations, 1 to 100", workloads=["cpu"])
    success_criteria("completed", mode="string", match=r"(?m)^MOBILENET_OK$", file="{log_file}")
    for metric, unit in (('images_per_second', 'images/s'), ('median_ms', 'ms')):
        figure_of_merit(metric, log_file="{log_file}", units=unit, group_name="value",
                        fom_regex=rf"^MOBILENET_{metric.upper()} (?P<value>[-+0-9.eE]+)$")
