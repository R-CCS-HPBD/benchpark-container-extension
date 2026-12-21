# SPDX-License-Identifier: Apache-2.0
from ramble.appkit import *


class MlperfInferenceEdgeV61Llama318b(ExecutableApplication):
    name = "mlperf-inference-edge-v6-1-llama3-1-8b"
    tags("mlperf", "inference-edge")
    executable("offline", "{bpce_python} /bench/edge/performance.py {edge_mode}", use_mpi=False)
    workload("offline", executables=["offline"])
    workload_variable("edge_mode", default="test", description="Measurement mode", workloads=["offline"])
    success_criteria("measured", mode="string", match=r"(?m)^BP_MLPERF_STAGE_COMPLETE=measure$",
                     file="{log_file}")
    figure_of_merit_context("mlperf_measurement", regex=r"^BP_MLPERF_METRIC (?P<context>Offline) ",
                            output_format="{context}")
    for metric, unit in (("samples_completed", "samples"), ("tokens_per_second", "tokens/s"), ("samples_per_second", "samples/s")):
        figure_of_merit(metric, log_file="{log_file}", units=unit, group_name="value",
                        fom_regex=rf"^BP_MLPERF_METRIC Offline {metric} (?P<value>[-+0-9.eE]+) {unit}$",
                        contexts=["mlperf_measurement"])
