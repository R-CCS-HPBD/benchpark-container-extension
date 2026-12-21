# Run a single-GPU example

[HPL](experiments/hpl) solves a small double-precision linear system on
one NVIDIA GPU. It checks the residual and reports elapsed seconds and
GFLOP/s. Use it to verify the execution path. The default problem is too
small to estimate peak throughput. For inference see
[Llama 3.1 8B Instruct](experiments/mlperf-inference-edge-v6-1-llama3-1-8b/README.md).

## Install once

On Linux x86-64 use Python 3.12 with venv and pip, Git and Bash. From the
release checkout choose a new private prefix without spaces or colons.

```bash
./install.sh --prefix "$HOME/benchpark-110"
source "$HOME/benchpark-110/activate.sh"
command -v benchpark
mkdir "$HOME/bp-hpl-trial"
cd "$HOME/bp-hpl-trial"
```

Use Bash for this walkthrough. In a new shell, run
`source "$HOME/benchpark-110/activate.sh"` to reuse this installation.

The installer checks out Benchpark at
`103a8dfb95ceacd4a184f4216a4e24ebde932157` in the prefix and applies the
integration and Slurm patches there. It checks Ramble, Spack and spack-packages
against the Core lock. Keep the prefix and work directory separate.
Use a new prefix after a failed installation.

## Choose one System

For local Apptainer use an allocation with one visible NVIDIA GPU and a
site supporting disposable tmpfs roots.

```bash
benchpark system init --dest=system bp_examples.local-gpu \
  gpu_passthrough=nvidia image_cache="$PWD/images"
```

The installer creates a private Apptainer configuration with mount slave
disabled only for the recognized, verified host profile. Other installations
keep their normal configuration. An approved absolute profile can be
selected with `apptainer_config="$PROFILE" config_sha256="$PROFILE_SHA256"`.
Keep all mount checks enabled.

For RCloud Slurm and SingularityCE, set SITE_RUNTIME and WORKER as described
in the [RCloud guide](rcloud/README.md). The installer registers the Systems.
Use an empty shared directory for the first image cache.

```bash
mkdir images
benchpark system init --dest=system rcloud.b300 \
  container_platform=linux/amd64 gpu_passthrough=nvidia slurm_node_access=shared \
  site_runtime="$SITE_RUNTIME" worker_python="$WORKER" image_cache="$PWD/images" timeout=30
```

## Run HPL

The [recipe](experiments/hpl/resources/container/recipes/smoke.yaml) pins
the wrapper and the [Stack](shared/container/software-stacks/amd64-nvidia-hpc-benchmarks-26.11.yaml).
Workspace Setup needs network access to nvcr.io and permission to use
NVIDIA HPC Benchmarks 26.11. The Stack fixes the OCI digest and declares
`image_build: {mode: none}`. Setup obtains and verifies the input image,
including conversion to SIF. There is no derived software build, preinstalled
SIF requirement or local image override. The first download may take minutes.

```bash
benchpark experiment init --dest=trial system \
  bp_examples.hpl +container +cuda provisioning=recipe workload=smoke n=4096 nb=256 p=1 q=1
benchpark setup system/trial "$PWD/run"
cd run
source setup.sh
ws="$PWD/system/trial/workspace"
ramble --workspace-dir "$ws" workspace setup
```

On Slurm, run the workspace setup command on a compute node as required
by site policy. Wait for setup to succeed, then submit the generated job.

```bash
ramble --workspace-dir "$ws" on
```

Wait for successful completion before analysis.

```bash
ramble --workspace-dir "$ws" workspace analyze -f json
cat "$ws/results.latest.json"
cer=$(sed -n 's/^BPCE_CER=//p' "$ws"/experiments/*/*/*/*.out)
benchpark cer validate "$cer"
ls "$(dirname "$cer")/outputs/result"
```

The [Ramble application](repos/ramble_applications/hpl/application.py) runs
one MPI rank within the image. Check hpl.log, HPL.dat, BPCE_HPL_RESIDUAL=PASSED,
hpl_gflops, hpl_time, hpl_n and hpl_nb. CER validation checks recorded files.
Scientific equivalence is unassessed. For AMD use a compatible ROCm inference
Stack and System, specifying the hardware ISA with rocm_target on local-gpu.
