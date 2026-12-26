# ED-06 · Llama 3.1 8B Instruct, MLPerf Inference Edge 6.1

One GPU, BF16, Offline PerformanceOnly. Use a recipe-enabled system and an
authorized model cache or the setup-only HF_TOKEN for the gated model.
Workspace setup downloads the separate 5,000-example Edge CNN/DailyMail
file and verifies it and the model against fixed digests. Keep credentials
out of command lines, configuration and execution.

[MLCommons reference and data](https://github.com/mlcommons/inference/tree/a2d775dfc1a7a770f89ad32a179c4f7645e1f7e8/language/llama3.1-8b)
provides main.py and the Edge LoadGen name. The vLLM 0.22.0 adapter, dataset
reader, model manifest and LoadGen build inputs are snapshots from the Datacenter Llama 3.1 8B implementation.
The Edge reporter checks LoadGen counts, errors and throughput against the
native log. The test uses 64 samples. The perf profile uses the full Edge
QSL, the target in measure.conf and LoadGen validity requirements. This
profile has no accuracy scorer and does not establish submission eligibility.

The reporter reconciles one Offline query with monotone cumulative progress and
the final sample count. Repeated informational messages are allowed. Conflicting
or repeated settings or results invalidate the measurement. The short test
retains LoadGen's verdict even when it is INVALID. The perf profile requires
VALID, both minimums met and finite positive throughput.

Use `exec_mode` to select the profile. A matching single `edge_mode` is
accepted for compatibility. A conflicting value or a sweep of this derived
variable is rejected before saving the experiment.

| exec_mode | Configuration | Execution limit | Completed samples |
| --- | --- | --- | --- |
| test | user.conf | 1,800 s | 64 |
| perf | measure.conf | 14,400 s | At least 5,000 with valid padding |

Set SYSTEM to an absolute path, BACKEND to cuda or rocm, and MODE
to test or perf. Use a new directory for each run. Start with test.
The first setup can take substantially longer than measurement. It builds
the pinned stack and LoadGen and verifies the model shards. Plan for large
downloads and sufficient space.

## Failed Offline inference

The bundled MLCommons driver passes a failure handler to the Offline vLLM
worker. The Python binding shipped with LoadGen 6.0.17 can block waiting for
outstanding queries and exposes no cancellation entry point. An uncaught
worker exception logs its traceback and terminates this dedicated driver with
exit code 1. The reporter waits for that process and terminates any surviving
members of the private driver process group on failure or cancellation.
It retains the harness log and skips the performance report and completion
marker. An incomplete batch gets no synthetic acknowledgements. A failed
driver cannot safely call DestroySUT while the native call is still active.

The successful path still issues one Offline query, batches 16 samples per
generation, returns the real responses and releases SUT and QSL after LoadGen
returns. This local adaptation changes failure handling and process isolation.
The model, sampling parameters, measured interval and LoadGen settings are
unchanged. CPU test doubles check control flow. They cannot establish GPU
performance equivalence or official MLPerf compliance.

## Select a System

The System chooses the runtime and the GPU resources requested from the
scheduler. The experiment selects CUDA or ROCm and the recipe matches a
stack by platform and accelerator. The CUDA and ROCm stacks use schema 4
and leave the SIF engine to the System. The site must support the selected
engine, device passthrough, driver libraries and build method. Set the AMD
target architecture through the site's build environment when required.

The supplied RCloud examples describe NVIDIA queues. The AMD configuration
has been checked for recipe resolution with both SIF engines. Running on AMD
with SingularityCE still requires site validation. Recheck site approvals
when the recipe digest changes, even if the chosen stack is unchanged.

## RCloud example

Run `install.sh` from the repository root into a fresh prefix and activate it.
The [RCloud Systems](../../rcloud/README.md) are registered automatically.
Check that the installer reports x86_64 as a PRoot build target. The bundled
profile covers this specific Edge recipe and stack.
On a shared B300 node the System requests a single GPU.

```bash
SYSTEM="$PWD/system"
BACKEND=cuda
MODE=test
benchpark system init --dest="$SYSTEM" rcloud.b300 \
  slurm_node_access=shared timeout=30
```

For Apptainer, initialize a site GPU System with the corresponding accelerator,
a disposable writable tmpfs root and the required driver libraries instead.
The recipe and commands are shared. Use an authorized GPU allocation.
Run the setup step on a suitable compute node when required by the site.
Supply setup credentials only to that step through the site's secret mechanism.
Wait for a successful setup before submitting the benchmark. Check the scheduler
exit code before analyzing.

## Run and inspect

```bash
benchpark experiment init --dest=llama "$SYSTEM" \
  bp_examples.mlperf-inference-edge-v6-1-llama3-1-8b +container "+$BACKEND" \
  scenario=Offline workload=offline provisioning=recipe exec_mode="$MODE" measurement=PerformanceOnly
benchpark setup "$SYSTEM/llama" "$PWD/runs"
cd runs
source setup.sh
ws="$PWD/$(basename "$SYSTEM")/llama/workspace"
ramble --workspace-dir "$ws" workspace setup
unset HF_TOKEN
ramble --workspace-dir "$ws" on
# After the job completes
ramble --workspace-dir "$ws" workspace analyze -f json
cer=$(sed -n 's/^BPCE_CER=//p' "$ws"/experiments/*/*/*/*.out)
benchpark cer validate "$cer"
```

An existing authorized model may be selected in the standard external
BPCE_ARTIFACT_CONFIG mapping under `models:llama3-1-8b-instruct` with
kind `model`, its absolute path and revision
`0e9e39f249a16976918f6564b8830bc894c89659`. Set the mapping before
experiment init. Workspace Setup checks the read-only model against the
same file manifest used for acquisition. Without this entry the normal
Hugging Face acquisition path remains in effect.
