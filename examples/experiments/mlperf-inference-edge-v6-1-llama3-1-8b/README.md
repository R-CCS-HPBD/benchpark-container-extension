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

Set CONFIG and SYSTEM to absolute paths, BACKEND to cuda or rocm, and MODE
to test or perf. Use a new directory for each run. Start with test.
The first setup can take substantially longer than measurement. It builds
the pinned stack and LoadGen and verifies the model shards. Plan for large
downloads and sufficient space. The CPU example System cannot run this test.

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

Install with [install.sh](../../../install.sh) into a fresh prefix, activate it
and [register the RCloud System directory](../../rcloud/README.md) in the
private configuration. For the installed copy, the relative directory from
the prefix config directory is `../examples/rcloud/systems`. Use a site
deployment that admits the exact Edge recipe and the target stack.
Set SITE_RUNTIME, WORKER and CACHE as described in the RCloud guide.
On a shared B300 node the System requests a single GPU.

```bash
CONFIG="$BP_CONFIG"
SYSTEM="$PWD/system"
BACKEND=cuda
MODE=test
benchpark -C "$CONFIG" system init --dest="$SYSTEM" rcloud.b300 \
  container_platform=linux/amd64 gpu_passthrough=nvidia slurm_node_access=shared \
  site_runtime="$SITE_RUNTIME" worker_python="$WORKER" image_cache="$CACHE" timeout=30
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
benchpark -C "$CONFIG" experiment init --dest=llama "$SYSTEM" \
  bp_examples.mlperf-inference-edge-v6-1-llama3-1-8b +container "+$BACKEND" \
  scenario=Offline workload=offline provisioning=recipe exec_mode="$MODE" measurement=PerformanceOnly
benchpark -C "$CONFIG" setup "$SYSTEM/llama" "$PWD/runs"
cd runs
source setup.sh
ws="$PWD/$(basename "$SYSTEM")/llama/workspace"
ramble --workspace-dir "$ws" workspace setup
unset HF_TOKEN
ramble --workspace-dir "$ws" on
# After the job completes
ramble --workspace-dir "$ws" workspace analyze -f json
cer=$(sed -n 's/^BPCE_CER=//p' "$ws"/experiments/*/*/*/*.out)
benchpark -C "$CONFIG" cer validate "$cer"
```

An existing authorized model may be selected in the standard external
BPCE_ARTIFACT_CONFIG mapping under `models:llama3-1-8b-instruct` with
kind `model`, its absolute path and revision
`0e9e39f249a16976918f6564b8830bc894c89659`. Set the mapping before
experiment init. Workspace Setup checks the read-only model against the
same file manifest used for acquisition. Without this entry the normal
Hugging Face acquisition path remains in effect.
