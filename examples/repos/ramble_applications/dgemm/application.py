# SPDX-License-Identifier: Apache-2.0
from ramble.appkit import *


class Dgemm(ExecutableApplication):
    name = "dgemm"
    executable("run", "{bpce_python} /bench/run.py {size} {repeats}", use_mpi=False)
    workload("cpu", executables=["run"])
    workload_variable("size", default="512", description="Square matrix dimension, 32 to 4096", workloads=["cpu"])
    workload_variable("repeats", default="5", description="Measured iterations, 1 to 100", workloads=["cpu"])
    success_criteria("completed", mode="string", match=r"(?m)^DGEMM_OK$", file="{log_file}")
    for metric, unit in (('gflops', 'GFLOP/s'), ('median_seconds', 's')):
        figure_of_merit(metric, log_file="{log_file}", units=unit, group_name="value",
                        fom_regex=rf"^DGEMM_{metric.upper()} (?P<value>[-+0-9.eE]+)$")
