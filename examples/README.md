# Run the CPU examples

Try one workload first. DGEMM measures matrix multiplication and checks the
result. MobileNetV3-Small classifies a single photograph with ONNX Runtime.
Neither requires a GPU, a model account or the development Apps repository.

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

Run one of the following commands from the trial directory.
For DGEMM use

```bash
benchpark -C "$BP_CONFIG" experiment init --dest=trial system \
  bp_examples.dgemm +container workload=cpu size=512 repeats=5
```

For MobileNet use

```bash
benchpark -C "$BP_CONFIG" experiment init --dest=trial system \
  bp_examples.mobilenetv3-small +container workload=cpu repeats=10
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

To compare another parameter or run the other example, return to the trial
directory and use fresh names in place of `trial` and `run` throughout the
commands. Reuse the System and its cache. An unchanged Stack can reuse the
same image. The first build and input acquisition take place during workspace
setup. Neither benchmark downloads anything during measurement.

| Example | What to look for |
|---|---|
| DGEMM | Median seconds for square FP64 matrix multiplication and GFLOP/s using 2N³ operations. Vary size from 32 to 4096. The check compares Cx with A(Bx) for a deterministic random vector. |
| MobileNetV3-Small | Class 258 (Samoyed), median inference time in ms and images per second. The timer excludes loading, preprocessing and one warm-up. A single image checks the pipeline only. |

Both examples use one process, one BLAS or inference thread and 1–100 measured
iterations. Inspect `dgemm.json` or `mobilenet.json` for each iteration.
CER validation checks the record and referenced files. It does not establish
scientific equivalence.

## How the examples fit together

The [System](systems/local-cpu/system.py) selects the runtime. The two
[experiments](experiments) describe arguments and pinned assets. Their
recipes reference the same [CPU stack](shared/container/software-stacks/cpu-python312.yaml).
The [Ramble applications](repos/ramble_applications) define commands, completion
markers and metrics. The Stack fixes direct dependencies and resolves
transitive wheels during setup. Retain the resolution evidence for comparisons.

MobileNet fetches the [ONNX Community checkpoint](https://huggingface.co/onnx-community/mobilenetv3_small_100.lamb_in1k/tree/b1a19675d33130739e56503b5bfd6534a0f9e01d)
and [PyTorch Hub sample photograph](https://github.com/pytorch/hub/blob/3b54eaafd931b0c0f3ee2df391bb4be7ba6f1ca3/images/dog.jpg).
Their revisions and SHA-256 values are in [inputs.json](experiments/mobilenetv3-small/resources/app/inputs.json).
These third-party assets remain at their respective sources.

For a site-managed GPU workflow see [RCloud Systems](rcloud/README.md).
