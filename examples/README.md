# Run the examples

Choose [DGEMM](#install-once) for a quick CPU check. It measures double-precision
matrix multiplication and checks the result. For a one-GPU language model test
see [Llama 3.1 8B Instruct](experiments/mlperf-inference-edge-v6-1-llama3-1-8b/README.md).
The two examples have different System and stack requirements.

## Install once

From the release checkout on Linux x86-64, use Bash, Git, Python 3.12 with
venv and pip, and an Apptainer installation supporting unprivileged SIF
builds with fakeroot and writable tmpfs. The installer needs access to GitHub
and PyPI. Setup additionally needs Docker Hub, Hugging Face and raw GitHub.
Choose a new private installation directory outside the source checkout.
Use paths without spaces or colons.

```bash
./install.sh --prefix "$HOME/benchpark-110"
source "$HOME/benchpark-110/activate.sh"
```

The installer checks out Benchpark at
`103a8dfb95ceacd4a184f4216a4e24ebde932157`, installs the local package in
a new virtual environment, applies the audited integration patch and the
Slurm node access patch to that checkout and checks the Ramble, Spack and
spack-packages revisions against the Core lock. It writes a private
configuration and a copy of the examples. The host runtime and system
configuration remain unchanged. If setup fails, keep the failed prefix
for diagnostics and choose a fresh one for the next installation.

## Initialize a local System

From a fresh working directory with the environment activated, run

```bash
mkdir "$HOME/bp-cpu-trial"
cd "$HOME/bp-cpu-trial"
benchpark -C "$BP_CONFIG" system init --dest=system bp_examples.local-cpu \
  image_cache="$PWD/images"
```

The local System selects Apptainer with a disposable tmpfs root. On the
tested Apptainer 1.5.5 configuration the host mounts a private /dev.
The installer recognizes the exact reviewed /etc/apptainer/apptainer.conf
by SHA-256 and writes a checked private copy with `mount slave = no` under
the installed local System. Other installations keep their normal runtime
configuration. If your site requires a qualified profile, add
`apptainer_config="$PROFILE" config_sha256="$PROFILE_SHA256"` to system init,
using an approved absolute path and the digest supplied by the site.
If mount validation rejects a site, consult its administrator before retrying.
Keep the validation checks enabled.

## Select an experiment

Initialize DGEMM in the trial directory.

```bash
benchpark -C "$BP_CONFIG" experiment init --dest=trial system \
  bp_examples.dgemm +container workload=cpu size=512 repeats=5
```

## Prepare, run and inspect

```bash
benchpark -C "$BP_CONFIG" setup system/trial "$PWD/run"
cd run
source setup.sh
ws="$PWD/system/trial/workspace"
ramble --workspace-dir "$ws" workspace setup
ramble --workspace-dir "$ws" on
ramble --workspace-dir "$ws" workspace analyze -f json
cat "$ws/results.latest.json"
cer=$(sed -n 's/^BPCE_CER=//p' "$ws"/experiments/*/*/*/*.out)
benchpark -C "$BP_CONFIG" cer validate "$cer"
ls "$(dirname "$cer")/outputs/result"
```

Inspect `dgemm.json` for each iteration. DGEMM reports the median time and
GFLOP/s using 2N³ operations. The correctness check compares Cx with A(Bx)
for a deterministic random vector. Use size 32–4096 and 1–100 measured
iterations. To change a parameter use fresh experiment and run directories.
An unchanged Stack can reuse the image in the System cache. The first build
takes place during workspace setup.

The [local CPU System](systems/local-cpu/system.py) selects Apptainer.
The [experiment](experiments/dgemm) fixes inputs and references the
[CPU stack](shared/container/software-stacks/cpu-python312.yaml).
The [Ramble application](repos/ramble_applications/dgemm) defines commands,
completion markers and metrics. CER validation checks the record and referenced
files. Scientific equivalence remains unassessed.

See the [RCloud Systems](rcloud/README.md) for Slurm and SingularityCE.
