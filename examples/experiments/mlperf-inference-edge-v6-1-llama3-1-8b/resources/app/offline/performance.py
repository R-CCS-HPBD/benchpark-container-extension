# SPDX-License-Identifier: Apache-2.0
"""Run the fixed official Offline workload and retain its native LoadGen output."""
import argparse
import importlib.metadata
import json
import math
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time


FULL_COUNT = 5000


def _unique(pairs):
    obj = {}
    for name, value in pairs:
        if name in obj:
            raise ValueError(f"Duplicate LoadGen JSON member: {name}")
        obj[name] = value
    return obj


def _detail(directory):
    # A fixed Offline run has one set of settings and one result. LoadGen
    # also emits repeatable informational events such as generic_message.
    detail, errors, warnings = {}, [], []
    with (directory / "mlperf_log_detail.txt").open() as stream:
        for line in stream:
            if not line.startswith(":::MLLOG "):
                continue
            event = json.loads(line.removeprefix(":::MLLOG "), object_pairs_hook=_unique)
            key, meta = event["key"], event["metadata"]
            if meta.get("is_error"):
                errors.append(key)
            if meta.get("is_warning"):
                warnings.append(key)
            if key == "loadgen_version" or key.startswith(("effective_", "requested_", "generated_", "result_")):
                if key in detail:
                    raise ValueError(f"Duplicate LoadGen field: {key}")
                detail[key] = event["value"]
    return detail, errors, warnings


def _counts(harness_log, generated, errors):
    # The SUT receives one query and emits cumulative counts under a lock.
    issued, completed = [], 0
    with harness_log.open(errors="replace") as stream:
        for line in stream:
            if "IssueQuery started with " in line:
                match = re.search(r"IssueQuery started with ([0-9]+) samples\s*$", line)
                if not match:
                    raise ValueError("Incomplete native workload: invalid query count")
                issued.append(int(match[1]))
            if "Samples run:" in line:
                match = re.search(r"Samples run: ([0-9]+)\s*$", line)
                if not match or not issued or not completed < int(match[1]) <= generated:
                    raise ValueError("Incomplete native workload: invalid progress")
                completed = int(match[1])
    if issued != [generated] or completed != generated or errors:
        raise ValueError(f"Incomplete native workload: issued={issued}, completed={completed}, errors={errors}")
    return issued[0], completed


def summarize(directory, harness_log, full=False):
    detail, errors, warnings = _detail(directory)
    count = FULL_COUNT if full else 64
    generated = detail.get("generated_samples_per_query")
    if type(generated) is not int or (generated < count if full else generated != count):
        raise ValueError(f"Unexpected LoadGen sample count: {generated}")
    # LoadGen 6.0.17 test_settings_internal.cc sets the Offline target.
    # GenerateQueries in loadgen.cc pads whole QSL permutations separately.
    effective = detail.get("effective_samples_per_query")
    if type(effective) is not int or effective < count:
        raise ValueError(f"Unexpected LoadGen effective sample count: {effective}")
    padded = detail.get("effective_sample_concatenate_permutation", False)
    if type(padded) is not bool:
        raise ValueError("Invalid LoadGen padding flag")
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
        value = detail.get(key)
        if type(value) is not type(wanted) or value != wanted:
            raise ValueError(f"LoadGen {key}: expected {wanted}, found {value}")
    if (detail.get("result_validity") not in ("VALID", "INVALID")
            or any(type(detail.get(k)) is not bool for k in ("result_min_duration_met", "result_min_queries_met"))):
        raise ValueError("Invalid LoadGen verdict or flags")
    latency = detail.get("result_max_latency_ns")
    version = detail.get("loadgen_version")
    if type(latency) is not int or latency < 0 or not isinstance(version, str) or not version.strip():
        raise ValueError("Invalid LoadGen latency or version")
    issued, completed = _counts(harness_log, generated, errors)
    foms = {key: detail.get("result_" + key) for key in ("samples_per_second", "tokens_per_second")}
    if not all(type(value) in (int, float) and math.isfinite(value) and value > 0 for value in foms.values()):
        raise ValueError("LoadGen throughput must be positive and finite")
    return {"scenario": "Offline", "precision": "BF16", "mode": "PerformanceOnly", "issued": issued,
            "completed": completed, "loadgen_validity": detail["result_validity"],
            "min_duration_met": detail["result_min_duration_met"], "min_queries_met": detail["result_min_queries_met"],
            "foms": foms, "loadgen_version": detail["loadgen_version"],
            "result_max_latency_ns": detail["result_max_latency_ns"],
            "loadgen_errors": errors, "loadgen_warnings": warnings,
            "settings": {k: detail[k] for k in expected},
            "rng_seeds": {k: v for k, v in detail.items() if k.startswith("effective_") and k.endswith("_rng_seed")}}


def _stop_group(proc):
    """Stop only this driver's session, including surviving engine processes."""
    try:
        os.killpg(proc.pid, signal.SIGTERM)
        deadline = time.monotonic() + 1
        while time.monotonic() < deadline:
            proc.poll()
            os.killpg(proc.pid, 0)
            time.sleep(0.05)
        os.killpg(proc.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    finally:
        proc.wait()


def _run_driver(argv, stream):
    # The driver can be stuck in a native LoadGen call when a worker fails.
    # Wait on its process, and keep cancellation scoped to its own group.
    waiting = False
    cancelled = None

    def cancel(signum, frame):
        nonlocal cancelled
        cancelled = signum
        if waiting:
            raise SystemExit(128 + signum)

    previous = {sig: signal.signal(sig, cancel)
                for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP)}
    try:
        proc = subprocess.Popen(argv, stdout=stream, stderr=subprocess.STDOUT,
                                start_new_session=True)
        try:
            waiting = True
            if cancelled is not None:
                raise SystemExit(128 + cancelled)
            return proc.wait()
        finally:
            waiting = False
            if proc.returncode != 0:
                _stop_group(proc)
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)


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
        rc = _run_driver(argv, stream)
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
