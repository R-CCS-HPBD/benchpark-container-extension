#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Use the extension, System definitions and examples from this checkout together.
if [ -z "${BASH_VERSION:-}" ]; then
    echo "Please run or source install.sh in Bash." >&2
    return 2 2>/dev/null || exit 2
fi

# Keep installation (including its exit paths, cwd, umask and shell options)
# in a child Bash. Only a successful sourced install activates the caller.
if (return 0 2>/dev/null); then
    BP_INSTALL_ACTIVATE=1 "$BASH" "${BASH_SOURCE[0]}" "$@" || return $?
    source "$2/activate.sh" || return $?
    printf 'Active Benchpark: %s\n' "$(command -v benchpark)"
    return 0
fi

set -euo pipefail
umask 077
[[ $# == 2 && $1 == --prefix && $2 == /* ]] || {
    echo "Usage: ./install.sh --prefix /absolute/new/directory" >&2
    exit 2
}
unset CDPATH
src=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)
python=${PYTHON:-python3}
"$python" -I -c 'import sys; assert sys.version_info >= (3,10), "Python 3.10 or newer required"'
if [[ $2 == *[[:space:]]* || $2 == *:* ]]; then
    echo "Choose a prefix without whitespace or colons for the tool paths" >&2
    exit 2
fi
previous=$(type -P benchpark || true)
mkdir -- "$2"
prefix=$(cd "$2" && pwd -P)
cd "$prefix"
mkdir tmp cache
export TMPDIR="$prefix/tmp" PIP_CACHE_DIR="$prefix/cache/pip" PYTHONNOUSERSITE=1
unset PYTHONHOME PYTHONPATH
pin=103a8dfb95ceacd4a184f4216a4e24ebde932157
git init -q core
git -C core remote add origin https://github.com/LLNL/benchpark.git
git -C core fetch --depth 1 --no-tags origin "$pin"
git -C core checkout -q --detach FETCH_HEAD
test "$(git -C core rev-parse HEAD)" = "$pin"
"$python" -I -m venv venv
py="$prefix/venv/bin/python"
# Build in the prefix. Developer fixtures and acceptance tools are separate.
mkdir -p package/tools package/core/files/lib/benchpark
cp "$src"/{LICENSE,NOTICE,README.md,MANIFEST.in,pyproject.toml} package/
cp "$src"/tools/{patch_core.py,audit_additive_patch.py,slurm-node-access.patch} package/tools/
cp "$src/core/files/lib/benchpark/plugins.py" package/core/files/lib/benchpark/
"$py" -IB - "$src" <<'PY'
from pathlib import Path
from shutil import copytree, ignore_patterns
import sys

src = Path(sys.argv[1])
ignore = ignore_patterns("__pycache__", "*.pyc", "*.pyo", ".DS_Store", ".pytest_cache")
for name in ("benchpark_container", "benchpark_integration", "benchpark_tuning"):
    copytree(src / "src" / name, Path("package/src") / name, ignore=ignore)
copytree(src / "examples", "examples", ignore=ignore)
PY
"$py" -I -m pip install -r core/requirements.txt ./package
"$py" -B package/tools/patch_core.py "$prefix/core" --output "$prefix/integration.patch"
for patch in integration.patch package/tools/slurm-node-access.patch; do
    git -C core apply --check "$prefix/$patch"
    git -C core apply "$prefix/$patch"
done
"$py" -IB examples/rcloud/install_runtime.py
# Core discovers user-config before its bundled config. Keep the original
# relative repository layout and let installed providers add their own paths.
mkdir core/user-config
cp core/config/repos.yaml core/user-config/repos.yaml
ln -s core/user-config config
"$py" -I - <<'PY'
from pathlib import Path
import hashlib
import yaml
from benchpark_integration.repository_install import build_locator, build_system_locator

p = Path.cwd()
# Reproduce only the reviewed local example profile. Never edit the host.
source = Path("/etc/apptainer/apptainer.conf")
if source.is_file() and not source.is_symlink():
    raw = source.read_bytes()
    if hashlib.sha256(raw).hexdigest() == "1bab9e5b82d16c26f4281e2c348239a39ae64b9385a6c6e98ff552110e1548f4":
        profile = raw.replace(b"\nmount slave = yes\n", b"\nmount slave = no\n")
        if hashlib.sha256(profile).hexdigest() != "0590721a12e4be63345d693691ed5371c12d95a72c8b531dde0f4e1f24bb91e3":
            raise RuntimeError("Local Apptainer example configuration mismatch")
        dest = Path("examples/systems/local-gpu/apptainer.conf")
        with dest.open("xb") as stream:
            stream.write(profile)
        dest.chmod(0o400)
        print("Installed the verified private Apptainer profile for local GPU examples.")
Path("core/user-config/bootstrap.yaml").write_text(
    yaml.safe_dump({"bootstrap": {"location": str(p / "bootstrap")}})
)
wheels = p / "tmp" / "locators"
build_locator(p / "examples", "bp-examples", wheels,
              display_name="Container", features=("container",))
build_system_locator(p / "examples/rcloud", "rcloud", wheels, display_name="Container",
                     base_classes=("ce-runtime", "ce-slurm", "rcloud-runtime"))
PY
"$py" -I -m pip install --no-index --no-deps tmp/locators/*.whl
"$py" -I -m pip check
cat > activate.sh <<'ACTIVATE'
# A shell alias or function takes precedence over PATH. Leave it untouched.
case "$(type -t benchpark || true)" in
    alias|function)
        echo "A shell alias or function shadows benchpark. Check 'type -a benchpark' before activating." >&2
        return 1
        ;;
esac
_BP_ROOT="$(CDPATH= cd -- "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)" || return 1
source "$_BP_ROOT/venv/bin/activate" || return 1
export BP_CONFIG="$_BP_ROOT/core/user-config"
export PYTHONPATH="$_BP_ROOT/core/lib" PYTHONNOUSERSITE=1
export RAMBLE_ROOT="$_BP_ROOT/bootstrap/ramble" SPACK_ROOT="$_BP_ROOT/bootstrap/spack"
# A previous workspace's setup.sh exported this higher-priority override.
unset _RAMBLE_PYTHON || return 1
export RAMBLE_PYTHON="$VIRTUAL_ENV/bin/python" SPACK_PYTHON="$VIRTUAL_ENV/bin/python"
export PATH="$VIRTUAL_ENV/bin:$_BP_ROOT/core/bin:$RAMBLE_ROOT/bin:$SPACK_ROOT/bin:$PATH"
export SPACK_DISABLE_LOCAL_CONFIG=1
hash -r 2>/dev/null || true
if [[ $VIRTUAL_ENV != "$_BP_ROOT/venv" || $(command -v benchpark) != "$_BP_ROOT/core/bin/benchpark" ]]; then
    echo "Benchpark activation failed for $_BP_ROOT. Check 'type -a benchpark'." >&2
    unset _BP_ROOT
    return 1
fi
unset _BP_ROOT
ACTIVATE
source ./activate.sh
# Exercise the same unqualified CLI users get after activation.
for kind in systems benchmarks experiments; do
    benchpark list "$kind" > "installed-$kind.txt"
done
"$py" -I - <<'PY'
import subprocess
from pathlib import Path
import yaml
from benchpark_integration.repository_provider import installed_providers, repository_names


def listed(kind, title=None):
    lines = Path(f"installed-{kind}.txt").read_text().splitlines()
    title = title or f"Container {kind.capitalize()}:"
    if lines.count(title) != 1:
        raise RuntimeError(f"Expected one {title} section")
    rows = []
    for line in lines[lines.index(title) + 1:]:
        if not line.startswith("    "):
            break
        rows.append(line.strip().split("+")[0])
    if len(rows) != len(set(rows)):
        raise RuntimeError(f"Duplicate entries under {title}")
    return set(rows)


def verify_section(kind, expected):
    actual = listed(kind)
    if actual != expected:
        raise RuntimeError(
            f"Installed container {kind} differ from the registered examples. "
            f"Missing {sorted(expected - actual)}, unexpected {sorted(actual - expected)}"
        )


cloud = installed_providers()["rcloud"]
queues = repository_names(cloud.paths()["systems"], "systems") - cloud.base_classes
verify_section("systems", {"local-gpu"} | {"rcloud." + name for name in queues})
benchmarks = set(yaml.safe_load(Path("examples/benchmarks.yaml").read_text())["benchmarks"])
native = listed("benchmarks", "Benchmarks:")
verify_section("benchmarks", {"bp_examples." + name if name in native else name for name in benchmarks})
verify_section("experiments", {"bp_examples." + name for name in benchmarks})

versions = yaml.safe_load(Path("core/checkout-versions.yaml").read_text())["versions"]
for name in ("ramble", "spack", "spack-packages"):
    actual = subprocess.check_output(["git", "-C", "bootstrap/" + name, "rev-parse", "HEAD"], text=True).strip()
    if actual != versions[name]:
        raise RuntimeError("Bootstrap revision mismatch for " + name)
PY
test -x "$RAMBLE_ROOT/bin/ramble" && test -x "$SPACK_ROOT/bin/spack" || exit 1
if [[ ${BP_INSTALL_ACTIVATE:-0} != 1 ]]; then
    printf 'Installed Benchpark in %s. Your current shell is unchanged.\n' "$prefix"
    if [[ -n $previous ]]; then
        printf 'The previous benchpark on PATH was %s.\n' "$previous"
    fi
    printf 'Run in your current shell:\n  source %q\n  command -v benchpark\n' "$prefix/activate.sh"
fi
