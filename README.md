# Benchpark Container Extension

Run container benchmarks with the usual Benchpark and Ramble commands.
Select `+container` for a container run. Experiments without it keep the
native software manager. Each container attempt records its inputs,
execution environment and outcome in a Container Execution Record (CER).

[install.sh](install.sh) installs Benchpark, the extension, Systems and
[two runnable examples](examples/benchmarks.yaml). Choose HPL
for a quick GPU check or Llama for inference. Neither requires a separate
Apps checkout, a `-C` option or a prebuilt local image. Workspace setup
prepares the image and inputs for the example you choose.

| Installed experiment | Hardware | First check |
|---|---|---|
| [`bp_examples.hpl`](examples/README.md) | Linux x86-64, one NVIDIA GPU | A small linear solve and a passing residual check |
| [`bp_examples.mlperf-inference-edge-v6-1-llama3-1-8b`](examples/experiments/mlperf-inference-edge-v6-1-llama3-1-8b/README.md) | One compatible NVIDIA or AMD GPU | 64 Offline samples with Llama 3.1 8B Instruct |

## Install

### Prerequisites

Use the source checkout for the revision you intend to install. Record
its commit with `git rev-parse HEAD` before installing. This development
snapshot retains the package version embedded in the bundled worker.

A CPU-only Linux host is enough to install and list the examples. The
installer creates its own Python environment and registers both examples.
See [Run an installed example](#run-an-installed-example) for the GPU,
container runtime and input requirements that apply after installation.

| Check | Before running `./install.sh` |
|---|---|
| Shell and tools | Use Bash, Git and standard Linux utilities. Start in the root of this checkout. |
| Python | [Python 3.10 or newer](pyproject.toml) with `venv` able to install pip. We recommend 3.12. The installer uses `python3` unless you export `PYTHON` with the absolute path to another interpreter. |
| Downloads | Git needs the pinned commits of Benchpark, Ramble, Spack and spack-packages from GitHub or a mirror. Provide pip with an index or local wheels for the build and runtime dependencies. |
| Installation directory | Use a **new absolute path** without whitespace or colons under an existing writable directory. Allow symlinks and execution. On a cluster, use a private directory visible at the same path on the compute nodes. |

**SingularityCE 4.1.1 hosts.** If `/usr/bin/singularity` reports this
version, the installer downloads x86-64 PRoot 5.4.1 from GitHub Releases
unless you supply the approved binary via `RCLOUD_PROOT_X86_64`. This
happens before you choose a System. For Arm builds and offline options,
see the [RCloud build requirements](examples/rcloud/README.md#what-installation-provides).

### Install and activate

This optional check shows the Git and Python versions and checks that
Python can import `venv` and `ensurepip`.

```bash
git --version
"${PYTHON:-python3}" -IB -c 'import sys, venv, ensurepip; print(sys.executable, sys.version.split()[0])'
```

Stop if a command fails. The installer creates the prefix itself.
Use a fresh path if a previous install left a partial directory.

```bash
PREFIX="$HOME/benchpark-110"
./install.sh --prefix "$PREFIX"
```

After installation succeeds, activate this prefix in the current shell.
In each new shell, set `PREFIX` to the same directory before activation.

```bash
source "$PREFIX/activate.sh"
command -v benchpark
benchpark list systems
benchpark list benchmarks
benchpark list experiments
```

Check that `benchpark` resolves to `$PREFIX/core/bin/benchpark`
and both experiment names appear under `Container Experiments`. If an alias
or function shadows the command, inspect `type -a benchpark` in that shell.
Keep the `bp_examples.` prefix when selecting an experiment. In particular,
`bp_examples.hpl` selects the bundled GPU example even when native HPL or
an external HPL is also available.

## Run an installed example

### 1. Initialize a System

Use a fresh work directory outside the installation. The local commands
below assume Linux x86-64, one visible NVIDIA GPU and Apptainer with
support for a disposable writable tmpfs root.

```bash
work=$(mktemp -d "$HOME/benchpark-example.XXXXXXXX") && cd "$work"
benchpark system init --dest=system bp_examples.local-gpu \
  gpu_passthrough=nvidia image_cache="$PWD/images"
```

For **RCloud**, use a new directory on shared storage and replace the local
System command with the [RCloud setup for your queue](examples/rcloud/README.md).
Keep the destination named `system`.

For **local AMD GPUs**, use the Llama example
with `gpu_passthrough=amd`, the correct `rocm_target` for your GPU and
`+rocm` in place of `+cuda`.

### 2. Choose one installed example

Run **one** of the following commands. Both use the destination `trial`.
To try the other example, activate the same installation in a fresh shell
and start at step 1 in a new directory.

**HPL** is the shortest check. Setup needs access to NVIDIA HPC Benchmarks
26.11 on `nvcr.io`. This small, single-rank problem tests the execution
path. Use a larger, suitably tuned problem for throughput measurements.

```bash
benchpark experiment init --dest=trial system \
  bp_examples.hpl +container +cuda provisioning=recipe workload=smoke \
  n=4096 nb=256 p=1 q=1
```

**Llama 3.1 8B Instruct** requires authorized model access and a supported
image build environment. Follow the [model and dataset instructions](examples/experiments/mlperf-inference-edge-v6-1-llama3-1-8b/README.md)
before initialization if you use a local model. Otherwise supply credentials
only during workspace setup. The test profile checks the inference path.
It does not establish accuracy or MLPerf submission eligibility.

```bash
benchpark experiment init --dest=trial system \
  bp_examples.mlperf-inference-edge-v6-1-llama3-1-8b +container +cuda \
  scenario=Offline workload=offline provisioning=recipe exec_mode=test measurement=PerformanceOnly
```

### 3. Prepare the workspace and run

The first setup can take time and disk space for downloads and image
preparation. Follow site policy for the setup node.

```bash
benchpark setup system/trial "$PWD/run"
cd run
source setup.sh
ws="$PWD/system/trial/workspace"
ramble --workspace-dir "$ws" workspace setup
```

After setup succeeds, remove setup-only credentials before execution.
If you set `HF_TOKEN`, run `unset HF_TOKEN`.

```bash
ramble --workspace-dir "$ws" on
```

**On Slurm, wait for the job and its steps to finish successfully before
analysis.** Check the scheduler exit codes for the submitted job ID.
A successful submission only confirms that the scheduler accepted the script.

For Systems with `resource_limits`, setup checks the generated script and
`ramble on` checks it again before submission. If setup fails, a script and
a `SETUP` status may remain. Inspect the diagnostic and recreate the workspace
from the corrected inputs. Never submit the leftover script directly.
Existing workspaces keep their pinned worker. These checks cover the
standard generated worker line, its failure handling and supported output
forms. Check the final job status separately.

### 4. Inspect the result and the execution record

For a fresh workspace with one completed attempt, run the following in
the same shell. If you ran multiple attempts, use the path for the intended
attempt from `benchpark cer list` in place of the wildcard.

```bash
ramble --workspace-dir "$ws" workspace analyze -f json
cat "$ws/results.latest.json"
benchpark cer list "$ws/.benchpark-extensions/runs"
benchpark cer validate "$ws"/.benchpark-extensions/runs/*/*/cer.json
```

| Question | Where to check |
|---|---|
| Did execution finish? | Check the command or scheduler exit status, the [example exit log](examples/README.md#interpreting-sample-results) and CER `execution_status`. |
| What ran? | The CER records the attempt, software, inputs and observed host information. Validation checks the recorded evidence. Use `benchpark cer diff` to compare two records. |
| Did analysis succeed? | Check the individual experiment for `RAMBLE_STATUS` and `EXPERIMENT_STATUS` equal to `SUCCESS`. |
| Are the measurements usable under the application's rules? | Match the attempt and check `BPCE_MEASUREMENT` in the Ramble row and `measurement_adoption` from validation. |

In `results.latest.json`, look for the following measurements.

- **HPL** reports `hpl_n` (4096), `hpl_nb` (256), `hpl_time` and
  `hpl_gflops`. Check the residual in the [HPL output](examples/README.md#run-hpl).
- **Llama** reports `samples_completed` (64 in test mode),
  `samples_per_second` and `tokens_per_second`.

Use the matching `ADOPTED` values and units for that attempt. `REJECTED`
indicates a conflict or failure. `UNVERIFIABLE` can mean missing evidence
or an external application without a measurement contract. A valid CER can
still describe a failed run or an unverifiable measurement.

Ramble's raw mean can include rejected repeats. Check each repeat before
reporting an aggregate. If a text analysis leaves JSON from an earlier
attempt, repeat the JSON analysis above without rerunning the benchmark.
For archived Edge records without a context declaration, validation uses
the known Application versions supplied by Apps. An unknown version is
unverifiable even if both result views agree.

## Connect external benchmark sources once

This step is optional. Use it to add definitions beyond the two installed
examples. The matching Apps registration tool installs a small locator
provider. Keep the Apps checkout available at its registered path. Run
these commands in the activated environment with `PREFIX` set to the
installation directory.

```bash
python /path/to/apps/tools/benchpark_apps.py register --benchpark-root "$PREFIX/core"
benchpark list benchmarks
benchpark list experiments
```

The next ordinary Benchpark command discovers new standard
benchmark directories. When names overlap, use the qualified name
shown by the list command to select the intended provider.

For experiments that select a Catalog image, choose a compatible release and
runtime (Apptainer, SingularityCE or Docker) for the System. GPU experiments
select exactly one backend, `+cuda` for NVIDIA or `+rocm` for AMD. The
experiment, System and artifact must agree. The extension will not silently
substitute a runtime or accelerator. There is no separate `benchpark container setup`
command. An MPI launcher alone does not define an MPI experiment.

## External artifact mapping

A Benchpark System describes machine and execution capability. It does not own
user/site-specific physical locations for datasets, model weights, or similar
external inputs.

Here is an example of an experiment's logical artifact declaration.

```python
{
    "name": "dataset",
    "kind": "workload",
    "artifact": "datasets:{workload}",
    "target": "/workload/cifar10",
}
```

An Artifact Mapping file supplies physical locations independently.

```yaml
schema_version: 1
artifacts:
  datasets:cifar10:
    path: /data/artifacts/datasets/cifar10
    kind: workload

  models:qwen3-0.6b:
    path: /shared/models/qwen3-0.6b
    kind: model
    revision: e6de...
```

Select the file before experiment initialization.

```bash
export BPCE_ARTIFACT_CONFIG=/absolute/path/to/artifact-mapping.yaml
```

Artifact paths must be absolute and logical external inputs are mounted
read-only. Optional `kind` and `revision` declarations are checked and
incompatible declarations fail closed.

Existing Systems using `artifact_roots` remain supported as a legacy
compatibility path. New Systems should not encode user/site-specific dataset or
model locations.

The resolved plan and CER retain the logical artifact ID, Artifact Mapping
source and SHA256, resolved path, mount target, and pinned/observed content
identity.

## CER and source retention

The record retains the selected benchmark sources, revision and local changes,
file hashes, managed input identities and available host observations.
Clock and power readings are post-execution snapshots. Collector errors are
reported separately from the benchmark exit result. Validation cannot establish
equal performance or capture all dynamic dependencies.

For example, set `first` and `second` to the absolute paths of two CER files.
Use the differences to investigate changes in recorded conditions.

```bash
benchpark cer show "$first"
benchpark cer diff "$first" "$second"
```

## Integration and repository layout

The installer fetches Benchpark Core at
`103a8dfb95ceacd4a184f4216a4e24ebde932157`, applies the integration and
Slurm patches inside the prefix and installs this checkout's extension,
Systems and examples. It leaves host drivers and scheduler configuration
to the site.

### Integrating with an existing Core checkout

The package can also be installed into a dedicated venv for development.
A package install alone leaves Core unpatched and the examples unregistered.
The commands below cover the generic integration patch only. Use the installer
above for the complete example environment, including Slurm support.
Apply changes only to an isolated development checkout. The patch generator
checks supported Core layouts before writing the patch.

```bash
python -m pip install .
python tools/patch_core.py "$CORE" --output "$PWD/integration.patch"
git -C "$CORE" apply --check "$PWD/integration.patch"
git -C "$CORE" apply "$PWD/integration.patch"
```

For a known earlier generic seam, including v1.2, use
`--upgrade-repositories` when generating a fresh patch. The generic patch
leaves Apps paths and machine settings out of Benchpark configuration.

## Repository layout

```text
benchpark-container-extension/
├── core/
│   └── files/                     # generic Benchpark plugin-seam payload
├── examples/                     # GPU walkthrough and optional RCloud Systems
├── install.sh                    # private installation in a fresh prefix
├── src/
│   ├── benchpark_container/       # container execution and CER
│   ├── benchpark_integration/     # Benchpark integration API
│   └── benchpark_tuning/          # tuning integration
├── tools/
│   ├── audit_additive_patch.py    # check Core integration changes
│   ├── slurm-node-access.patch    # shared-node policy
│   └── patch_core.py              # generate Benchpark integration patch
├── LICENSE
├── MANIFEST.in
├── NOTICE
├── pyproject.toml
└── README.md
```

`core/` is **not** a copy of Benchpark. It contains the small generic
integration seam consumed by `tools/patch_core.py`.

`src/benchpark_container/resources/runtime.pyz` is the portable node-side
worker shipped with the extension.

## Catalog walkthrough

The bundled examples prepare their own images. Use a Catalog for
experiments that select a registered SIF or OCI release. Importing OCI
images into managed storage requires `skopeo`.

### Create a Catalog

The default visible Catalog registration file is:

```text
~/benchpark-containers/catalogs.yaml
```

A different registration file can be selected with `BPCE_CONFIG`.
Set it before creating or registering Catalogs:

```bash
export BPCE_CONFIG="$HOME/benchpark-containers/catalogs.yaml"
```

Create and register a Catalog:

```bash
benchpark container catalog init \
  "$HOME/benchpark-containers/personal" \
  --name personal

benchpark container catalog add \
  "$HOME/benchpark-containers/personal" \
  --name personal

benchpark container catalog list
```

The Catalog alias must be visible before registering container releases.

### Register a SIF release

```bash
SIF=/absolute/path/to/common-base.sif
SIF_SHA256=$(sha256sum "$SIF" | awk '{print $1}')

benchpark container register \
  --catalog personal \
  --name common-base \
  --release r1 \
  --kind sif \
  --source "$SIF" \
  --sha256 "$SIF_SHA256" \
  --platform linux/arm64 \
  --accelerator nvidia \
  --runtime apptainer \
  --python python3 \
  --shell bash
```

Inspect and validate the retained artifact:

```bash
benchpark container list

benchpark container show \
  personal:common-base \
  --release r1

benchpark container validate \
  personal:common-base \
  --release r1
```

## Container Catalog and Managed Artifacts

A Catalog release is immutable: `name + release` identifies one logical retained base environment.

### SIF

Registered SIF content is copied into managed storage and verified by hash.

After successful registration, the original source path is provenance rather than an execution dependency.

### OCI

Managed OCI registration retains the required OCI content in filesystem-managed storage.

An explicit mutable tag may be accepted as registration input only when it is resolved and pinned during registration. Execution does not silently re-resolve the tag.

Do not rely on implicit `latest`.

For OCI artifacts, source identity and retained identity are intentionally separate:

```text
origin / source_digest    -> source provenance
identity / stored_digest  -> retained managed artifact
```

## Run-local software additions

The managed base artifact remains immutable.

Experiment-specific additions are prepared separately, including:

```text
/bpce/python
/bpce/tools
```

The base environment's declared Python, pip, and shell are used.

Typical additions include pinned requirements, setup scripts, and benchmark helper tools.

## Container Execution Record (CER)

A CER records one concrete container execution attempt.

Failed attempts are retained rather than overwritten.

### Identity

CER separates frozen execution identity from post-run observations:

- `condition_id` — experiment condition
- `plan_sha256` — frozen execution plan
- collector output — additive post-run observations/evidence
- `record_sha256` — finalized CER record hash

Collectors do not change `condition_id` or `plan_sha256`.

### Hardware provenance

At finalization, the hardware collector records available host and accelerator information.

For NVIDIA, `nvidia-smi` can provide:

- GPU UUID
- PCI bus ID
- GPU name
- driver version
- reported memory
- final P-state/power-limit/clock observations when available

For AMD, the collector uses `amd-smi` JSON commands when available and falls back to `rocminfo` for accelerator identity when needed.

Dynamic GPU values are **post-execution snapshots**, not time-series telemetry.

### Container provenance

The container collector summarizes the already-resolved/observed execution state, including:

- runtime name/version
- runtime executable identity
- image kind/identity
- logical Catalog image/release
- managed selection information
- GPU passthrough mode
- mounts
- declared execution-environment names
- logical external artifact IDs and resolved paths
- Artifact Mapping source and mapping-file SHA256
- pinned and observed external artifact file/tree hashes

### Collector failures

Collector failures do not rewrite the benchmark verdict.

A benchmark that completed successfully remains completed even if a provenance collector fails. The CER records the collection error and can report a partial collection state.

Collectors are additive and cannot overwrite an existing CER field.

### Evidence integrity

Raw collector outputs are retained under the CER evidence area and included in the recorded file inventory with hashes.

```text
cer-evidence/
└── hardware/
    ├── nvidia/
    └── amd/
```

Validate a CER and its recorded evidence with:

```bash
benchpark cer validate /path/to/cer.json
```

Other CER commands:

```bash
benchpark cer list /path/to/workspace
benchpark cer show /path/to/cer.json

benchpark cer diff \
  /path/to/left/cer.json \
  /path/to/right/cer.json

benchpark cer export \
  /path/to/cer.json \
  --output /path/to/exported-cer.json
```

CER validation establishes record/evidence integrity within the implemented scope. It does not claim scientific equivalence between benchmark runs.

## Reproducibility boundaries

Within its managed scope, the extension is designed to preserve:

- immutable Catalog releases
- retained managed container content
- explicit runtime selection
- selected runtime/image identity
- frozen condition/plan identity
- run-local additions without base-image mutation
- logical external artifact selection independently of System
- Artifact Mapping provenance
- pinned and observed external artifact content identity
- separate successful and failed attempts
- additive CER observations
- hashed evidence
- native Benchpark behavior when `+container` is absent

The extension does not by itself guarantee:

- identical performance across machines
- scientific equivalence between runs
- identical behavior across different container images
- external package/registry availability
- third-party licensing rights
- container signature verification
- managed-store backup
- site scheduler/GPU configuration
- continuous resource telemetry
- automatic benchmark tuning

## License

Licensed under the Apache License, Version 2.0.

See `LICENSE` and `NOTICE`.

-----

# Acknowledgments

This work is based on results obtained from the project, “Research and Development Project of the Enhanced Infrastructures for Post-5G Information and Communication Systems” (JPNP25013), commissioned by the New Energy and Industrial Technology Development Organization (NEDO).

---

*First made public on October 8, 2026.*
