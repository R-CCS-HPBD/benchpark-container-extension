# SPDX-License-Identifier: Apache-2.0
import math
import re

from ramble.appkit import *


_RATE = r"[+]?[0-9]+(?:[.][0-9]*)?(?:[eE][+-]?[0-9]+)?"
_FIELDS = {
    "samples_completed": ("samples", r"[0-9]+"),
    "tokens_per_second": ("tokens/s", _RATE),
    "samples_per_second": ("samples/s", _RATE),
}


def _measurement(name):
    unit, number = _FIELDS[name]
    return rf"^BP_MLPERF_METRIC Offline {name} (?P<value>{number}) {unit}$"


def _check_driver(argv, samples, full):
    # Compare the benchmark options, without binding to the host's Python or
    # output path. A dict alone would hide repeated command-line options.
    if (not isinstance(argv, list) or not all(isinstance(x, str) and x for x in argv)
            or argv[1:3] != ["-uB", "/bench/edge/main.py"] or argv[-1] != "--vllm"):
        raise ValueError("Unexpected Edge driver")
    options = argv[3:-1]
    flags = dict(zip(options[::2], options[1::2]))
    expected = {
        "--scenario": "Offline", "--lg-model-name": "llama3_1-8b-edge",
        "--model-path": "/assets/model", "--dataset-path": "/assets/sample_cnn_eval_5000.json",
        "--total-sample-count": str(samples), "--num-workers": "1", "--batch-size": "16",
        "--tensor-parallel-size": "1", "--dtype": "bfloat16",
        "--user-conf": "/bench/edge/measure.conf" if full else "/bench/edge/user.conf",
    }
    if "--output-log-dir" not in flags or len(options) != 2 * len(flags):
        raise ValueError("Missing or repeated Edge driver option")
    del flags["--output-log-dir"]
    if flags != expected:
        raise ValueError("Edge driver options differ from the planned profile")


def _check_settings(summary, fields, full):
    samples = 5000 if full else 64
    _check_driver(summary["argv"], samples, full)
    effective = fields["effective_samples_per_query"]
    padded = fields.get("effective_sample_concatenate_permutation", False)
    if (type(summary["dataset_size"]) is not int or summary["dataset_size"] != 5000
            or type(effective) is not int or effective < samples or type(padded) is not bool):
        raise ValueError("Invalid Offline target")
    # LoadGen can fill the final full-dataset permutation in perf mode.
    generated = effective
    if full and padded:
        generated = ((effective + samples - 1) // samples) * samples
    expected = {
        "effective_scenario": summary["scenario"], "effective_test_mode": summary["mode"],
        "effective_samples_per_query": effective, "effective_performance_sample_count": samples,
        "requested_min_query_count": samples, "requested_min_duration_ms": 600000 if full else 1000,
        "generated_query_count": 1, "generated_samples_per_query": generated, "result_query_count": 1,
    }
    if full:
        expected.update(result_validity="VALID", result_min_duration_met=True, result_min_queries_met=True)
    settings = summary["settings"]
    for key, wanted in expected.items():
        if any(type(x) is not type(wanted) or x != wanted for x in (fields[key], settings[key])):
            raise ValueError("LoadGen profile differs from the planned or reported settings")
    for key in ("scenario", "test_mode"):
        if "requested_" + key in fields and fields["requested_" + key] != expected["effective_" + key]:
            raise ValueError("LoadGen requested and effective modes disagree")
    seeds = {k: v for k, v in fields.items() if k.startswith("effective_") and k.endswith("_rng_seed")}
    version, latency = fields["loadgen_version"], fields["result_max_latency_ns"]
    if (not isinstance(version, str) or not version.strip() or version != summary["loadgen_version"]
            or type(latency) is not int or latency < 0 or type(summary["result_max_latency_ns"]) is not int
            or latency != summary["result_max_latency_ns"] or seeds != summary["rng_seeds"]
            or any(type(v) is not int or type(summary["rng_seeds"][k]) is not int for k, v in seeds.items())):
        raise ValueError("LoadGen detail differs from reporter")


class MlperfInferenceEdgeV61Llama318b(ExecutableApplication):
    name = "mlperf-inference-edge-v6-1-llama3-1-8b"
    bpce_measurement_context = {"name": "Offline", "context_vars": {"context": "Offline"}}
    tags("mlperf", "inference-edge")
    executable("offline", "{bpce_python} /bench/edge/performance.py {edge_mode}", use_mpi=False)
    workload("offline", executables=["offline"])
    workload_variable("edge_mode", default="test", description="Measurement mode", workloads=["offline"])
    success_criteria("measured", mode="string", match=r"(?m)^BP_MLPERF_STAGE_COMPLETE=measure$",
                     file="{log_file}")
    figure_of_merit_context("mlperf_measurement", regex=r"^BP_MLPERF_METRIC (?P<context>Offline) ",
                            output_format="{context}")
    for metric, (unit, _) in _FIELDS.items():
        figure_of_merit(metric, log_file="{log_file}", units=unit, group_name="value",
                        fom_regex=_measurement(metric), contexts=["mlperf_measurement"])

    def bpce_measurements(self, read, parameters):
        """Reconcile the child command, LoadGen settings, query and reported rates."""
        import json

        def unique(items):
            result = dict(items)
            if len(result) != len(items):
                raise ValueError("Duplicate measurement field")
            return result

        prefix = "outputs/result/"
        summary = json.loads(read(prefix + "performance.json"), object_pairs_hook=unique)
        mode = parameters["exec_mode"]
        full = mode == "perf"
        if (mode not in ("test", "perf") or parameters["edge_mode"] != mode
                or summary["profile"] != mode or summary["scenario"] != "Offline"
                or summary["precision"] != "BF16" or summary["mode"] != "PerformanceOnly"
                or type(summary["native_rc"]) is not int or summary["native_rc"] != 0
                or summary["loadgen_errors"] != []):
            raise ValueError("Unexpected Offline run")
        fields = {}
        for line in read(prefix + "mlperf_log_detail.txt").splitlines():
            if line.startswith(b":::MLLOG "):
                event = json.loads(line[len(b":::MLLOG "):], object_pairs_hook=unique)
                key = event["key"]
                if event["metadata"].get("is_error"):
                    raise ValueError("LoadGen reported an error")
                if key == "loadgen_version" or key.startswith(("result_", "generated_", "effective_", "requested_")):
                    if key in fields:
                        raise ValueError("Ambiguous LoadGen output")
                    fields[key] = event["value"]
        _check_settings(summary, fields, full)
        count = fields["generated_samples_per_query"]
        if (any(type(summary[k]) is not int or summary[k] != count for k in ("issued", "completed"))
                or fields["result_validity"] != summary["loadgen_validity"]
                or fields["result_validity"] not in ("VALID", "INVALID")):
            raise ValueError("LoadGen count or validity mismatch")
        for key in ("min_duration_met", "min_queries_met"):
            if type(summary[key]) is not bool or fields["result_" + key] is not summary[key]:
                raise ValueError("LoadGen completion mismatch")
        issued, progress = False, 0
        for line in read(prefix + "harness.log").decode(errors="replace").splitlines():
            if "IssueQuery started with" in line:
                if issued or line.count("IssueQuery started with") != 1 or not re.search(
                        rf"IssueQuery started with {count} samples\s*$", line):
                    raise ValueError("Unexpected query")
                issued = True
            if "Samples run:" in line:
                match = re.search(r"Samples run: ([0-9]+)\s*$", line)
                if not issued or line.count("Samples run:") != 1 or not match or not progress < int(match[1]) <= count:
                    raise ValueError("Unexpected query progress")
                progress = int(match[1])
        if progress != count:
            raise ValueError("Incomplete Offline run")
        rates = summary["foms"]
        result = {"samples_completed": (str(count), "samples")}
        for name, unit in (("samples_per_second", "samples/s"), ("tokens_per_second", "tokens/s")):
            value = fields["result_" + name]
            if (type(value) not in (float, int) or not 0 < value < math.inf
                    or type(rates[name]) is not type(value) or rates[name] != value):
                raise ValueError("Native throughput differs from reporter")
            result[name] = (str(value), unit)
        return result

    def evaluate_success(self):
        # Check the raw lines before relying on Ramble's per-name summaries:
        # duplicate values would otherwise collapse into one result.
        values = {}
        completed = False
        try:
            # This workload has exactly one executable. The aggregate alone
            # cannot identify the command or distinguish repeated attempts.
            with open(self.expander.expand_var("{exit_code_log}"), "rb") as status:
                if status.read(128).splitlines() != [b"Exit code for offline: 0", b"Final exit code: 0"]:
                    return False
            with open(self.expander.expand_var("{log_file}"), encoding="utf-8", errors="replace") as log:
                for raw in log:
                    line = raw.rstrip("\n")
                    if line.lstrip().startswith("BP_MLPERF_STAGE_COMPLETE"):
                        if completed or line != "BP_MLPERF_STAGE_COMPLETE=measure":
                            return False
                        completed = True
                        continue
                    # Identify known fields independently of their exact format;
                    # otherwise malformed duplicates look like unrelated text.
                    parts = line.split(None, 3)
                    if not parts or parts[0] != "BP_MLPERF_METRIC":
                        continue
                    if len(parts) < 3:
                        return False
                    name = parts[2]
                    if name not in _FIELDS:
                        continue
                    match = re.fullmatch(_measurement(name), line)
                    if completed or not match or name in values:
                        return False
                    value = float(match["value"])
                    if not math.isfinite(value) or value <= 0:
                        return False
                    values[name] = value
        except OSError:
            return False
        if not completed or values.keys() != _FIELDS.keys():
            return False
        # The full workload can include padded QSL permutations.
        mode = self.expander.expand_var("{edge_mode}")
        count = values["samples_completed"]
        return (mode == "test" and count == 64) or (mode == "perf" and count >= 5000)
