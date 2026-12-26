# Run a single-GPU example

[HPL](experiments/hpl) solves a small double-precision linear system on
one NVIDIA GPU. It checks the residual and reports elapsed seconds and
GFLOP/s. Use it to verify the execution path. The default problem is too
small to estimate peak throughput. For inference see
[Llama 3.1 8B Instruct](experiments/mlperf-inference-edge-v6-1-llama3-1-8b/README.md).

## Install once

On Linux x86-64 use Python 3.12 with venv and pip, Git and Bash. From the
repository root choose a new private prefix without spaces or colons.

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

The installer registers the [RCloud Systems](rcloud/README.md) and prepares
the SingularityCE profile in the same prefix.
Use an empty shared directory for the first image cache.

```bash
mkdir images
benchpark system init --dest=system rcloud.b300 \
  slurm_node_access=shared image_cache="$PWD/images" timeout=30
```

RCloud accepts a whole number of minutes from 1 through 1440 for `timeout`.
Check the generated `#SBATCH --time` before submitting a run.

## Run HPL

The example runs one rank. Choose positive `n` and `nb` with `p=1 q=1`.
Invalid dimensions and multi-rank grids fail during experiment initialization.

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

Wait for successful completion before analysis. In `results.latest.json`,
both examples report `n_nodes`, `n_ranks`, `n_accelerators` and
`accelerators_per_node` as 1. The experiment declares the GPU count in
these results. Check actual placement against the allocation and CER.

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

## Interpreting sample results

Check each experiment's status in Ramble's JSON results. The analyzer can exit
successfully even when individual experiments fail. Both samples require one
complete set of measurements followed by the expected completion marker.
Wait for the job to finish. Each of these two examples runs one command.
In its `exit_codes.out`, check for one `Exit code for hpl: 0` or
`Exit code for offline: 0`, followed by `Final exit code: 0` after analysis.
Analyzing a still-empty exit log can leave a stale zero in that file.
Preserve ambiguous logs and keep the affected attempt out of reported results.

- HPL checks N, NB and the 1 × 1 grid, nonnegative seconds, positive GFLOP/s
  and a passing residual check. A very short solve can display 0.00 seconds.
  The wrapper accepts one result row and one pass summary. Malformed rows,
  mismatched dimensions and nonzero failure or skip counts invalidate it.
- Llama Offline requires positive rates in samples/s and tokens/s. The test
  completes 64 samples. The performance workload completes at least 5,000
  samples and may include padded permutations.

Keep separate logs for separate attempts. Missing or duplicate measurements,
malformed numbers and conflicting completion markers invalidate the result.
Check the native output and the corresponding CER before reporting a measurement.
