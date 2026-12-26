# SPDX-License-Identifier: Apache-2.0
"""Ramble application for NVIDIA HPL Container execution."""

import math
import re

from ramble.appkit import *


# Keep the HPL launcher's numeric grammar, including rounded zero times.
_NUMBER = r"[+]?[0-9]+(?:[.][0-9]*)?(?:[eE][+-]?[0-9]+)?"
_FIELDS = {
    "BPCE_HPL_GFLOPS": ("hpl_gflops", "Gflop/s", _NUMBER),
    "BPCE_HPL_TIME_SECONDS": ("hpl_time", "s", _NUMBER),
    "BPCE_HPL_N": ("hpl_n", "", r"[0-9]+"),
    "BPCE_HPL_NB": ("hpl_nb", "", r"[0-9]+"),
}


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

    success_criteria("completed", mode="string", match=r"^BPCE_HPL_OK$", file="{log_file}")

    for key, (metric, unit, number) in _FIELDS.items():
        figure_of_merit(metric, log_file="{log_file}", units=unit, group_name="value",
                        fom_regex=rf"^{key}=(?P<value>{number})$")

    def bpce_measurements(self, read, parameters):
        """Derive a single problem and residual verdict from the vendor log."""
        rows, summary = [], {}
        for line in read("outputs/result/hpl.log").decode(errors="replace").splitlines():
            parts = line.split()
            if not parts:
                continue
            if re.fullmatch(r"W[A-Z0-9]+", parts[0]) and (
                    re.match(r"W[RC][0-9]", parts[0]) or len(parts) > 1 and parts[1][:1].isdigit()):
                if len(parts) == 9 and parts[7] == "(" and re.fullmatch(_NUMBER + r"\)", parts[8]):
                    parts = parts[:7]
                if len(parts) != 7 or not all(re.fullmatch(_NUMBER, v) for v in parts[5:]):
                    raise ValueError("Malformed HPL measurement")
                rows.append(parts[1:])
            text = " ".join(parts)
            if "FAILED" in text:
                raise ValueError("Failed HPL measurement")
            if "residual checks" in text or "skipped because of illegal input" in text:
                match = re.fullmatch(r"([0-9]+) tests? (?:completed and (passed|failed) residual checks"
                                     r"|(skipped) because of illegal input values)[,.]?", text)
                if not match:
                    raise ValueError("Malformed HPL summary")
                field = match[2] or match[3]
                if field in summary or int(match[1]) != int(field == "passed"):
                    raise ValueError("Conflicting HPL residual summary")
                summary[field] = int(match[1])
        if len(rows) != 1 or "passed" not in summary:
            raise ValueError("Missing or ambiguous HPL measurement")
        n, nb, p, q, seconds, rate = rows[0]
        if (not all(v.isascii() and v.isdigit() and int(v) == int(parameters[k])
                    for k, v in zip(("n", "nb", "p", "q"), (n, nb, p, q)))
                or not math.isfinite(float(seconds)) or not 0 < float(rate) < math.inf):
            raise ValueError("HPL problem or result mismatch")
        return {"hpl_n": (n, ""), "hpl_nb": (nb, ""),
                "hpl_time": (seconds, "s"), "hpl_gflops": (rate, "Gflop/s")}

    def evaluate_success(self):
        # Ramble can succeed with one FoM and collapse repeated values. Check
        # the unaggregated fields from this single-result workload as well.
        values = {}
        trailer = []
        try:
            # This workload has exactly one executable. The aggregate alone
            # cannot identify the command or distinguish repeated attempts.
            with open(self.expander.expand_var("{exit_code_log}"), "rb") as status:
                if status.read(128).splitlines() != [b"Exit code for hpl: 0", b"Final exit code: 0"]:
                    return False
            with open(self.expander.expand_var("{log_file}"), encoding="utf-8", errors="replace") as log:
                for raw in log:
                    line = raw.rstrip("\n")
                    if line.lstrip().startswith(("BPCE_HPL_FAILED", "BPCE_HPL_RESIDUAL", "BPCE_HPL_OK")):
                        if len(trailer) == 2:
                            return False
                        trailer.append(line)
                        continue
                    match = re.match(r"\s*(BPCE_HPL_[A-Z_]+)\b", line)
                    if not match:
                        continue
                    key = match[1]
                    if key not in _FIELDS and key not in ("BPCE_HPL_P", "BPCE_HPL_Q"):
                        continue
                    name, _, value = line.partition("=")
                    pattern = _FIELDS[key][2] if key in _FIELDS else "1"
                    if trailer or name != key or key in values or not re.fullmatch(pattern, value):
                        return False
                    if not math.isfinite(float(value)):
                        return False
                    values[key] = value
        except OSError:
            return False
        return (trailer == ["BPCE_HPL_RESIDUAL=PASSED", "BPCE_HPL_OK"]
                and values.keys() == _FIELDS.keys() | {"BPCE_HPL_P", "BPCE_HPL_Q"}
                and values["BPCE_HPL_N"] == str(self.expander.expand_var("{n}"))
                and values["BPCE_HPL_NB"] == str(self.expander.expand_var("{nb}"))
                and float(values["BPCE_HPL_GFLOPS"]) > 0)
