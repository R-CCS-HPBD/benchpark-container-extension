# SPDX-License-Identifier: Apache-2.0
"""Run the fixed official Offline workload and retain its native LoadGen output."""
import argparse
import importlib.metadata
import json
import math
from pathlib import Path
import re
import subprocess
import sys


FULL_COUNT = 5000


def summarize(directory, harness_log, full=False):
    events = []
    for line in (directory / "mlperf_log_detail.txt").read_text().splitlines():
        if line.startswith(":::MLLOG "):
            events.append(json.loads(line.removeprefix(":::MLLOG ")))
    detail = {event["key"]: event["value"] for event in events}
    count = FULL_COUNT if full else 64
    generated = detail.get("generated_samples_per_query")
    if not isinstance(generated, int) or (generated < count if full else generated != count):
        raise ValueError(f"Unexpected LoadGen sample count: {generated}")
    # LoadGen 6.0.17 test_settings_internal.cc sets the Offline target.
    # GenerateQueries in loadgen.cc pads whole QSL permutations separately.
    effective = detail.get("effective_samples_per_query")
    if type(effective) is not int or effective < count:
        raise ValueError(f"Unexpected effective sample count: {effective}")
    padded = detail.get("effective_sample_concatenate_permutation") is True
    actual_target = ((effective + count - 1) // count) * count if full and padded else effective
    if generated != actual_target:
        raise ValueError(f"Generated samples must equal {actual_target}, found {generated}")
    expected = {"effective_scenario": "Offline", "effective_test_mode": "PerformanceOnly",
                "effective_samples_per_query": effective, "effective_performance_sample_count": count,
                "requested_min_query_count": count, "requested_min_duration_ms": 600000 if full else 1000,
                "generated_query_count": 1, "generated_samples_per_query": generated, "result_query_count": 1}
    if full:
        expected.update(result_validity="VALID", result_min_duration_met=True, result_min_queries_met=True)
    for key, wanted in expected.items():
        if detail.get(key) != wanted:
            raise ValueError(f"LoadGen {key}: expected {wanted}, found {detail.get(key)}")
    log = harness_log.read_text(errors="replace")
    issued = sum(map(int, re.findall(r"IssueQuery started with (\d+) samples", log)))
    completed = re.findall(r"Samples run: (\d+)", log)
    errors = [e["key"] for e in events if e["metadata"].get("is_error")]
    warnings = [e["key"] for e in events if e["metadata"].get("is_warning")]
    if issued != generated or not completed or int(completed[-1]) != generated or errors:
        raise ValueError(f"Incomplete native workload: issued={issued}, completed={completed}, errors={errors}")
    foms = {key: detail["result_" + key] for key in ("samples_per_second", "tokens_per_second")}
    if not all(math.isfinite(value) and value > 0 for value in foms.values()):
        raise ValueError("LoadGen throughput must be positive and finite")
    return {"scenario": "Offline", "precision": "BF16", "mode": "PerformanceOnly", "issued": issued,
            "completed": int(completed[-1]), "loadgen_validity": detail["result_validity"],
            "min_duration_met": detail["result_min_duration_met"], "min_queries_met": detail["result_min_queries_met"],
            "foms": foms, "loadgen_version": detail["loadgen_version"],
            "result_max_latency_ns": detail["result_max_latency_ns"],
            "loadgen_errors": errors, "loadgen_warnings": warnings,
            "settings": {k: detail[k] for k in expected},
            "rng_seeds": {k: v for k, v in detail.items() if k.startswith("effective_") and k.endswith("_rng_seed")}}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["test", "perf"])
    args = parser.parse_args()
    full = args.mode == "perf"
    output = Path("/results")
    argv = [sys.executable, "-uB", "/bench/edge/main.py", "--scenario", "Offline", "--lg-model-name", "llama3_1-8b-edge",
            "--model-path", "/assets/model", "--dataset-path", "/assets/sample_cnn_eval_5000.json", "--total-sample-count", str(FULL_COUNT if full else 64),
            "--num-workers", "1", "--batch-size", "16", "--tensor-parallel-size", "1", "--dtype", "bfloat16",
            "--user-conf", "/bench/edge/measure.conf" if full else "/bench/edge/user.conf", "--output-log-dir", str(output), "--vllm"]
    log = output / "harness.log"
    with log.open("x") as stream:
        rc = subprocess.run(argv, stdout=stream, stderr=subprocess.STDOUT).returncode
    if rc:
        print(log.read_text(errors="replace")[-2500:], file=sys.stderr)
        raise SystemExit(rc)
    result = summarize(output, log, full)
    result.update(dataset_size=FULL_COUNT, profile=args.mode, quality="PENDING")
    result.update(argv=argv, vllm_version=importlib.metadata.version("vllm"), native_rc=rc)
    with (output / "performance.json").open("x") as out:
        json.dump(result, out, indent=2)
        out.write("\n")
    for name, unit in (("samples_per_second", "samples/s"), ("tokens_per_second", "tokens/s")):
        print(f"BP_MLPERF_METRIC Offline {name} {result['foms'][name]} {unit}")
    print(f"BP_MLPERF_METRIC Offline samples_completed {result['completed']} samples")
    print("BP_MLPERF_STAGE_COMPLETE=measure")


if __name__ == "__main__":
    main()
