# SPDX-License-Identifier: Apache-2.0
"""Ramble application for NVIDIA HPL Container execution."""

from ramble.appkit import *


class Hpl(ExecutableApplication):
    name = "hpl"

    tags(
        "synthetic",
        "blas",
        "solver",
        "dense-linear-algebra",
        "gpu",
        "container",
    )

    executable(
        "hpl",
        "/bin/bash /bench/run_hpl.sh "
        "--n {n} "
        "--nb {nb} "
        "--p {p} "
        "--q {q} "
        "--gpu-affinity {gpu_affinity}",
        use_mpi=False,
    )

    workload(
        "smoke",
        executables=["hpl"],
    )

    workload_variable(
        "n",
        default="4096",
        description="HPL matrix dimension.",
        workloads=["smoke"],
    )

    workload_variable(
        "nb",
        default="256",
        description="HPL block size.",
        workloads=["smoke"],
    )

    workload_variable(
        "p",
        default="1",
        description="HPL process-grid rows.",
        workloads=["smoke"],
    )

    workload_variable(
        "q",
        default="1",
        description="HPL process-grid columns.",
        workloads=["smoke"],
    )

    workload_variable(
        "gpu_affinity",
        default="0",
        description="GPU affinity passed to NVIDIA hpl.sh.",
        workloads=["smoke"],
    )

    success_criteria(
        "completed",
        mode="string",
        match=r"BPCE_HPL_OK",
        file="{log_file}",
    )

    figure_of_merit(
        "hpl_gflops",
        log_file="{log_file}",
        fom_regex=r"BPCE_HPL_GFLOPS=(?P<value>[0-9.eE+-]+)",
        group_name="value",
        units="Gflop/s",
    )

    figure_of_merit(
        "hpl_time",
        log_file="{log_file}",
        fom_regex=r"BPCE_HPL_TIME_SECONDS=(?P<value>[0-9.eE+-]+)",
        group_name="value",
        units="s",
    )

    figure_of_merit(
        "hpl_n",
        log_file="{log_file}",
        fom_regex=r"BPCE_HPL_N=(?P<value>[0-9]+)",
        group_name="value",
        units="",
    )

    figure_of_merit(
        "hpl_nb",
        log_file="{log_file}",
        fom_regex=r"BPCE_HPL_NB=(?P<value>[0-9]+)",
        group_name="value",
        units="",
    )
