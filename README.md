# Benchpark Container Extension

This project extends [Benchpark](https://github.com/LLNL/benchpark) so you can
run benchmarks in containers using the standard Benchpark and Ramble commands.
Select `+container` to use the extension. Experiments without it keep their
native software manager. A **Container Execution Record (CER)**
lets you inspect the inputs, execution conditions and outcome of a container
attempt.

**Get started** · [Prerequisites](#prerequisites) · [Install](#install) · [Choose a system](#choose-a-system) · [Choose an example](#choose-an-example) · [Prepare and run](#prepare-and-run) · [Check results](#check-results)

**Reference** · [Execution records](#execution-records) · [External inputs](#external-inputs) · [Additional benchmarks](#additional-benchmarks) · [Image catalog](#image-catalog) · [Integration](#integration) · [License](#license) · [Acknowledgments](#acknowledgments)

[install.sh](install.sh) installs Benchpark, the extension, Systems and
[both examples](examples/benchmarks.yaml). You can install and list them
on a CPU-only Linux host. For a first GPU run, choose one row below.
Workspace setup prepares the images. Neither example needs a separate
Apps checkout, a prebuilt local image or manual Core integration.

| Example | Hardware for a run | What to check |
|---|---|---|
| [HPL](examples/README.md#run-hpl) | Linux x86-64, one NVIDIA GPU | One rank, a 4096 × 4096 solve and a passing residual check |
| [Llama 3.1 8B Instruct](examples/experiments/mlperf-inference-edge-v6-1-llama3-1-8b/README.md) | One BF16-capable GPU on a supported stack. NVIDIA on Linux x86-64 or Arm64, AMD on Linux x86-64 | 64 Offline samples in the short inference test |

## Prerequisites

Use **Bash on Linux**. Paste one block at a time in the same shell and stop
if a command fails. The examples below use `$HOME` for private storage.
On a cluster, use a filesystem mounted at the same path on setup and
compute nodes. If needed, replace `$HOME` in the `mktemp` commands with
your private shared directory.

| Before installation | Requirement |
|---|---|
| Tools | Git, Bash and standard Linux utilities, including `mktemp` |
| Python | [Python 3.10 or later](pyproject.toml) with `venv` and `ensurepip`. We recommend 3.12. To choose another interpreter, export `PYTHON` with its absolute path before the check below. |
| Downloads | Git access to this repository and the pinned Benchpark, Ramble, Spack and spack-packages revisions on GitHub or a mirror. pip needs a package index or local wheels for the build and runtime dependencies. |
| Storage | An existing writable parent directory with execution and symlinks enabled. Use absolute paths without whitespace or colons. Leave room for images, build files and inputs before a real run. |

**SingularityCE 4.1.1** hosts need one extra check before installation.
If `/usr/bin/singularity` reports this version, the installer downloads and
verifies x86-64 PRoot 5.4.1 from GitHub Releases unless you supply it via
`RCLOUD_PROOT_X86_64`. See [RCloud build requirements](examples/rcloud/README.md#what-installation-provides)
for offline installs and Arm builds.

```bash
git --version &&
"${PYTHON:-python3}" -IB -c '
import ensurepip, sys, venv
print(sys.executable, sys.version.split()[0])
if sys.version_info < (3, 10):
    sys.exit("Python 3.10 or later required")
'
```

## Install

### Get this version

Clone the distribution branch shown below. If you already have this revision,
start at [Install and activate](#install-and-activate) in its root directory.
Keep the Git commit with your results. This snapshot retains the bundled
worker's package version, so the version alone cannot identify your checkout.

```bash
src=$(mktemp -d "$HOME/benchpark-src.XXXXXXXX") &&
git clone --single-branch --branch dev/sync-container-distribution-20261226 \
  https://github.com/R-CCS-HPBD/benchpark-container-extension.git "$src" &&
cd "$src" &&
git rev-parse HEAD
```

### Install and activate

Run this block from the repository root. `mktemp` creates a fresh parent
so the installer can create `install` and its Python environment inside it.
An existing prefix is rejected. After a failed install, keep the logs and
rerun the block with a new parent.

```bash
base=$(mktemp -d "$HOME/benchpark.XXXXXXXX") &&
PREFIX="$base/install" &&
./install.sh --prefix "$PREFIX" &&
source "$PREFIX/activate.sh"
```

Save the `source` command printed by the installer. Run it in each new Bash
shell to reuse this installation. Keep the prefix at its original path.

```bash
command -v benchpark &&
benchpark list systems &&
benchpark list benchmarks &&
benchpark list experiments
```

The command should resolve to `$PREFIX/core/bin/benchpark`. If activation
reports a shadowed command, check `type -a benchpark` for an alias or
function. Look for both names under **Container Experiments**.

- `bp_examples.hpl`
- `bp_examples.mlperf-inference-edge-v6-1-llama3-1-8b`

Keep the `bp_examples.` prefix to distinguish these experiments from
native HPL and other providers. **For an installation check, you can stop here.**
To preview a script without a GPU, [start a fresh work directory](#choose-a-system),
choose Local NVIDIA and one example, then stop after [the dry run](#preview-without-running).

## Choose a system

Start a **fresh working directory** outside the installation for each example.
Then run **one** of the three System blocks. Each creates `system` and sets
the backend used by Llama.

```bash
work=$(mktemp -d "$HOME/benchpark-example.XXXXXXXX") && cd "$work"
```

### Local NVIDIA GPU

Use this for HPL or Llama. The [local System](examples/systems/local-gpu/system.py)
requires Linux with `uname -m` reporting `x86_64`. A real run needs one
visible GPU, compatible drivers and Apptainer with support for a disposable
writable tmpfs root.

```bash
backend=cuda
benchpark system init --dest=system bp_examples.local-gpu \
  gpu_passthrough=nvidia image_cache="$PWD/images"
```

### Local AMD GPU

Choose Llama. The local OS and Apptainer requirements above also apply.
The example uses `gfx950`. Change `rocm_target` to match your GPU and
check that the [ROCm stack](examples/shared/container/software-stacks/ubuntu2404-amd64-rocm722-vllm0.22.0-r1.yaml)
supports it.

```bash
backend=rocm
benchpark system init --dest=system bp_examples.local-gpu \
  gpu_passthrough=amd rocm_target=gfx950 image_cache="$PWD/images"
```

### RCloud Slurm

This example uses the shared B300 queue and SingularityCE. Keep the
installation, working directory and image cache on shared storage. For other
queues, check the [account and build requirements](examples/rcloud/README.md)
and keep `--dest=system`. HPL requires an x86-64 compute node.

```bash
backend=cuda
mkdir images &&
benchpark system init --dest=system rcloud.b300 \
  slurm_node_access=shared image_cache="$PWD/images"
```

## Choose an example

Run **one** block. Both create `system/trial`. To try the other example,
activate the same installation in a fresh shell and
[create a new working directory](#choose-a-system).

### HPL

The [HPL recipe](examples/experiments/hpl/resources/container/recipes/smoke.yaml)
uses NVIDIA HPC Benchmarks 26.11. Real setup needs permission and network
access to `nvcr.io` to obtain the pinned image and convert it to SIF.
This small problem checks the execution path. Use a tuned problem to
measure throughput.

```bash
benchpark experiment init --dest=trial system \
  bp_examples.hpl +container +cuda provisioning=recipe workload=smoke \
  n=4096 nb=256 p=1 q=1
```

### Llama 3.1 8B Instruct

Read the [model and dataset instructions](examples/experiments/mlperf-inference-edge-v6-1-llama3-1-8b/README.md)
first. You need authorized access to the model. For an existing local copy,
[configure the model path](#external-inputs) **before** this command.
For a download, supply `HF_TOKEN` only at the real workspace setup step.
The test profile checks inference. It does not establish accuracy or
MLPerf submission eligibility.

```bash
benchpark experiment init --dest=trial system \
  bp_examples.mlperf-inference-edge-v6-1-llama3-1-8b +container "+$backend" \
  scenario=Offline workload=offline provisioning=recipe exec_mode=test measurement=PerformanceOnly
```

## Prepare and run

Create the workspace and load its Ramble environment.

```bash
benchpark setup system/trial "$PWD/run" &&
cd run &&
source ./setup.sh &&
ws="$PWD/system/trial/workspace"
```

### Preview without running

For a CPU-only check on Linux x86-64, use the local NVIDIA definition
and either example. To generate the script and print its path without
preparing images or running the benchmark, run this block and **stop here**.
For a real run, skip this block or start in a fresh work directory.

```bash
ramble --workspace-dir "$ws" workspace setup --dry-run &&
ls "$ws"/experiments/*/*/*/execute_experiment
```

### Prepare the image and inputs

Use an authorized setup node. The first setup downloads and verifies
inputs and can take substantial time and disk space. Llama also builds
the stack and LoadGen. If the model needs authentication, use your site's
secret mechanism for this step only. Keep credentials out of commands
and configuration. Unset `HF_TOKEN` after setup, even if it fails.

```bash
ramble --workspace-dir "$ws" workspace setup
```

### Run or submit the job

Continue **only after a successful real setup**. The next command runs
locally or submits a Slurm job, depending on your System.

```bash
unset HF_TOKEN &&
ramble --workspace-dir "$ws" on
```

On Slurm, **wait for the job and its steps to finish successfully**.
Check the scheduler exit codes for the submitted job ID before analysis.
A successful submission confirms receipt only.

For Systems with `resource_limits`, setup checks the generated script and
`ramble on` checks it again before submission. The checks cover the standard
worker line, its failure handling and supported output forms. If setup fails,
a script and `SETUP` status may remain. Inspect the diagnostic and recreate
the workspace from corrected inputs. Never submit a leftover script directly.
Existing workspaces keep their pinned worker.

## Check results

After the run finishes, analyze it in the same shell. Check the individual
experiment even when the analysis command succeeds.

```bash
ramble --workspace-dir "$ws" workspace analyze -f json &&
cat "$ws/results.latest.json" &&
benchpark cer list "$ws/.benchpark-extensions/runs"
```

The next block validates the single finished attempt in this walkthrough.
If there are multiple records, pass the intended `path` from the list to
`benchpark cer validate` instead.

```bash
records=("$ws"/.benchpark-extensions/runs/*/*/cer.json)
if (( ${#records[@]} == 1 )) && [[ -f "${records[0]}" ]]; then
  benchpark cer validate "${records[0]}"
else
  echo 'Expected one finished attempt. Check the paths from benchpark cer list.' >&2
fi
```

| Question | What to inspect |
|---|---|
| Did the run finish? | Check the command or scheduler exit status, the [example exit log](examples/README.md#interpreting-sample-results) and `execution_status` from validation. |
| Is the record intact? | Check `valid_record_structure` and `recorded_files_verified`. A valid record can describe a failed run. |
| Did analysis succeed? | Check the individual `RAMBLE_STATUS` and `EXPERIMENT_STATUS` in `results.latest.json` for `SUCCESS`. |
| Which values can I use? | Match the attempt ID. Check `BPCE_MEASUREMENT` in the result row and `measurement_adoption` in the validation output. |

- **HPL** reports `hpl_n` (4096), `hpl_nb` (256), `hpl_time` and
  `hpl_gflops`. Check `BPCE_HPL_RESIDUAL=PASSED` and the [HPL output](examples/README.md#run-hpl).
- **Llama** reports `samples_completed` (64 in test mode),
  `samples_per_second` and `tokens_per_second`.

`ADOPTED` applies to one attempt under the application's checks. Use the
values and units from that attempt. `REJECTED` indicates a conflict or failure.
`UNVERIFIABLE` can mean missing evidence or an application without
a measurement contract. CER validation alone cannot establish measurement
quality or scientific equivalence.

Ramble's raw mean can include rejected repeats. Check each repeat before
reporting an aggregate. If a text analysis leaves JSON from an earlier
attempt, repeat the JSON analysis above without rerunning the benchmark.

## Execution records

The extension keeps successful and failed attempts separately. A CER ties
a finished attempt to its inputs, selected benchmark sources, revision
and local changes, frozen plan, observations and file hashes. An interrupted
attempt may have only `started.json`. In that case `benchpark cer list`
reports `INCOMPLETE`.

### Inspect, export and compare

After [checking a single attempt](#check-results), use its path to inspect
or export the record. An export writes the record only. Keep the original
attempt and its evidence files together for validation.

```bash
if (( ${#records[@]} == 1 )) && [[ -f "${records[0]}" ]]; then
  benchpark cer show "${records[0]}" &&
  out=$(mktemp -d "$HOME/benchpark-cer.XXXXXXXX") &&
  benchpark cer export "${records[0]}" --output "$out/cer.json"
fi
```

For a workspace with exactly two finished attempts, list them and compare
the files in the order shown by `printf`. The glob orders paths by name,
which can differ from execution order. With more attempts, pass the two
chosen paths to `benchpark cer diff`.

```bash
records=("$ws"/.benchpark-extensions/runs/*/*/cer.json)
if (( ${#records[@]} == 2 )); then
  printf '%s\n' "${records[@]}"
  benchpark cer diff "${records[0]}" "${records[1]}"
else
  benchpark cer list "$ws/.benchpark-extensions/runs"
fi
```

### What the record covers

| Evidence | Meaning |
|---|---|
| `condition_id`, `plan_sha256` | Identity of the condition and frozen execution plan. Collectors leave both unchanged. |
| `record_sha256` | Digest of the finalized record. Validation also checks the referenced evidence files. |
| Host and hardware | OS name, kernel release, CPU architecture, memory, device visibility and available accelerator observations. |
| Container | Runtime and executable identity, image, catalog selection when applicable, GPU passthrough, mounts and declared environment names. |
| Inputs | Logical artifact IDs, resolved paths and mount targets, mapping source and digest, pinned and observed content identities where available. |

On NVIDIA, `nvidia-smi` can report UUIDs, PCI bus IDs, names, driver versions,
memory, P-states, power limits and clocks. On AMD, the collector uses
`amd-smi` JSON when available and can fall back to `rocminfo` for identity.
Dynamic readings are post-execution snapshots. Collector errors can leave
partial observations without changing the benchmark exit result. The
record includes hashes of retained collector outputs under `cer-evidence/`.

For older Edge results that lack a context declaration, validation checks
[known Application versions](examples/legacy-measurement-contexts.json).
Agreement between result views alone cannot verify an unknown version.

## External inputs

**Optional for Llama.** To use an authorized local model, save the following
as `artifact-mapping.yaml` in your fresh working directory. Replace the
sample path with the absolute directory containing the required revision.
Skip this section to use the normal download path.

```yaml
schema_version: 1
artifacts:
  models:llama3-1-8b-instruct:
    path: /shared/models/llama3-1-8b-instruct
    kind: model
    revision: 0e9e39f249a16976918f6564b8830bc894c89659
```

Select the file from that directory **before** `benchpark experiment init`,
then return to [Llama](#llama-31-8b-instruct). Setup verifies the model
against the same manifest and still obtains the separate dataset.

```bash
export BPCE_ARTIFACT_CONFIG="$PWD/artifact-mapping.yaml"
```

The experiment names logical inputs, such as `datasets:{workload}`.
The mapping supplies user or site paths independently of the System.
Mapped inputs are mounted read-only. The extension checks declared kinds
and required revisions. Existing Systems with `artifact_roots` remain supported.
Unset `BPCE_ARTIFACT_CONFIG` in shells where the mapping should no longer apply.

## Additional benchmarks

**Optional.** If you have a compatible Apps checkout, activate this
installation and run the following once **from the Apps checkout root**.
The first command installs a locator in the installer's virtual environment.
Keep the Apps checkout at its registered path. The next Benchpark command
discovers new standard benchmark directories.

```bash
python tools/benchpark_apps.py register --benchpark-root "$(dirname "$VIRTUAL_ENV")/core" &&
benchpark list benchmarks &&
benchpark list experiments
```

When names overlap, use the qualified experiment name in the list.
Choose a compatible System, runtime and image. GPU experiments select
`+cuda` for NVIDIA or `+rocm` for AMD. The System and image must agree
on the runtime (Apptainer, SingularityCE or Docker) and accelerator.
An MPI launcher alone does not define an MPI experiment. Use the ordinary
`benchpark setup` command.

## Image catalog

Use a catalog for experiments that select a registered SIF or OCI release.
The bundled recipes already select their images. Within a catalog, an
image name and release identify immutable content.

### Create a catalog

The default registration file is `~/benchpark-containers/catalogs.yaml`.
This walkthrough creates a separate catalog with its own configuration.
Keep `BPCE_CONFIG` set while using it. Save the printed path to select
it again in a new shell.

```bash
catalog_dir=$(mktemp -d "$HOME/benchpark-catalog.XXXXXXXX") &&
export BPCE_CONFIG="$catalog_dir/catalogs.yaml" &&
benchpark container catalog init "$catalog_dir/personal" --name personal &&
benchpark container catalog add "$catalog_dir/personal" --name personal &&
benchpark container catalog list &&
printf 'export BPCE_CONFIG=%q\n' "$BPCE_CONFIG"
```

### Register a SIF release

Run this example in a directory containing a trusted, regular file named
`common-base.sif`. It assumes a Linux x86-64 NVIDIA image with Python 3
and Bash for Apptainer. Adjust the platform, accelerator, runtime and
tools to match the actual image. Verify the image source separately.

```bash
benchpark container register \
  --catalog personal --name common-base --release r1 \
  --kind sif --source "$PWD/common-base.sif" \
  --platform linux/amd64 --accelerator nvidia --runtime apptainer \
  --python python3 --shell bash
```

Registration computes the SIF digest, copies the image into managed
storage and verifies it. Supply `--sha256` with a trusted SHA-256 digest
to check against an independent value. You can now validate the
retained image independently of the original file.

```bash
benchpark container list &&
benchpark container show personal:common-base --release r1 &&
benchpark container validate personal:common-base --release r1
```

### OCI and run-local software

Importing OCI content requires `skopeo`. Use a digest or an explicit
tag that can be resolved and pinned during registration. Avoid implicit
`latest`. The original reference and `source_digest` identify the source.
The managed identity and `stored_digest` identify the retained content.
Execution uses the retained release without resolving the tag again.

Run-specific requirements, setup scripts and helper tools are prepared
separately under paths such as `/bpce/python` and `/bpce/tools`. They use
the declared base tools and leave the managed image unchanged.

## Integration

The installer fetches Benchpark Core at
`103a8dfb95ceacd4a184f4216a4e24ebde932157`, applies the integration and
Slurm patches inside the prefix and checks Ramble, Spack and spack-packages
against Core's pinned revisions. Host drivers and scheduler configuration
remain the site's responsibility.

| Path | Role |
|---|---|
| [install.sh](install.sh) and [examples](examples/README.md) | Private installation, local GPU and RCloud Systems, HPL and Llama |
| [core/files](core/files) and [tools](tools) | Core integration files, patch generator, audit tool and Slurm patch. Core itself is fetched during installation. |
| [benchpark_integration](src/benchpark_integration) | Benchpark integration API and repository discovery |
| [benchpark_container](src/benchpark_container) | Container execution, [node worker](src/benchpark_container/resources/runtime.pyz) and execution records |
| [benchpark_tuning](src/benchpark_tuning) | Tuning integration |

### Reviewing the Core patch

For developers only. Installing the Python package alone leaves Core
unpatched and the examples unregistered. The following optional check
uses a fresh Core checkout and writes the generic patch outside it.
Run it from the extension repository root. It does not modify your
installed Core or apply the separate Slurm patch.

```bash
review=$(mktemp -d "$HOME/benchpark-patch.XXXXXXXX") &&
git init -q "$review/core" &&
git -C "$review/core" fetch --depth 1 --no-tags https://github.com/LLNL/benchpark.git \
  103a8dfb95ceacd4a184f4216a4e24ebde932157 &&
git -C "$review/core" checkout -q --detach FETCH_HEAD &&
"${PYTHON:-python3}" -B tools/patch_core.py "$review/core" --output "$review/integration.patch" &&
git -C "$review/core" apply --check "$review/integration.patch"
```

Inspect `$review/integration.patch` before applying it. To review an existing
Core checkout instead, give `tools/patch_core.py` the path of an isolated
copy and choose a new patch filename outside that copy. The generator
supports `--upgrade-repositories` for known earlier integrations, including v1.2.
Use [the installer](#install) for the full example environment.

### Reproducibility boundaries

The extension preserves managed inputs, runtime and image selection,
recorded conditions and attempt evidence. Comparing records can reveal
differences. It cannot establish identical performance across machines or
images, scientific equivalence or the state of every dynamic dependency.
Package and registry availability, third-party licenses, image signature
verification, managed storage backups, site scheduling, continuous telemetry
and automatic tuning are outside these checks.

## License

Licensed under the Apache License, Version 2.0. See [LICENSE](LICENSE)
and [NOTICE](NOTICE).

-----

# Acknowledgments

This work is based on results obtained from the project, “Research and Development Project of the Enhanced Infrastructures for Post-5G Information and Communication Systems” (JPNP25013), commissioned by the New Energy and Industrial Technology Development Organization (NEDO).

---

*First made public on October 8, 2026.*
