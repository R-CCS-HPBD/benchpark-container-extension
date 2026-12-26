#!/usr/bin/env bash
set -euo pipefail

N=4096
NB=256
P=1
Q=1
GPU_AFFINITY=0
RESULTS_DIR=/results

while [[ $# -gt 0 ]]; do
    case "$1" in
        --n)
            N="$2"
            shift 2
            ;;
        --nb)
            NB="$2"
            shift 2
            ;;
        --p)
            P="$2"
            shift 2
            ;;
        --q)
            Q="$2"
            shift 2
            ;;
        --gpu-affinity)
            GPU_AFFINITY="$2"
            shift 2
            ;;
        --results-dir)
            RESULTS_DIR="$2"
            shift 2
            ;;
        *)
            echo "BPCE_HPL_FAILED: unknown argument: $1" >&2
            exit 2
            ;;
    esac
done

for value in "$N" "$NB" "$P" "$Q"; do
    [[ "$value" =~ ^[0-9]+$ ]] || {
        echo "BPCE_HPL_FAILED: N/NB/P/Q must be integers" >&2
        exit 2
    }
done

if (( N <= 0 || NB <= 0 || P <= 0 || Q <= 0 )); then
    echo "BPCE_HPL_FAILED: N/NB/P/Q must be positive" >&2
    exit 2
fi

# Initial validation target is deliberately one process / one GPU.
if (( P * Q != 1 )); then
    echo "BPCE_HPL_FAILED: smoke workload requires P*Q=1" >&2
    exit 2
fi

HPL_SCRIPT="${BPCE_HPL_SCRIPT:-/workspace/hpl.sh}"

if [[ ! -x "$HPL_SCRIPT" ]]; then
    echo "BPCE_HPL_FAILED: NVIDIA HPL launcher not found: $HPL_SCRIPT" >&2
    exit 3
fi

# Even the one-GPU smoke needs an MPI launch context. Use the MPI
# installation inside the selected image; do not synthesize rank variables
# or launch host MPI around the Container Extension.
if ! MPIEXEC="$(type -P mpirun)"; then
    echo "BPCE_HPL_FAILED: image MPI launcher not found: mpirun" >&2
    exit 3
fi

mkdir -p "$RESULTS_DIR"

DAT="$RESULTS_DIR/HPL.dat"
LOG="$RESULTS_DIR/hpl.log"

# Each invocation has a private output mount; do not accept an old result.
if [[ -e "$DAT" || -e "$LOG" ]]; then
    echo "BPCE_HPL_FAILED: output already exists; use a fresh results directory" >&2
    exit 2
fi

cat > "$DAT" <<EOF
HPLinpack benchmark input file
Innovative Computing Laboratory, University of Tennessee
HPL.out      output file name (if any)
6            device out (6=stdout,7=stderr,file)
1            # of problems sizes (N)
$N           Ns
1            # of NBs
$NB          NBs
0            PMAP process mapping (0=Row-,1=Column-major)
1            # of process grids (P x Q)
$P           Ps
$Q           Qs
16.0         threshold
1            # of panel fact
2            PFACTs (0=left, 1=Crout, 2=Right)
1            # of recursive stopping criterium
4            NBMINs (>= 1)
1            # of panels in recursion
2            NDIVs
1            # of recursive panel fact.
1            RFACTs (0=left, 1=Crout, 2=Right)
1            # of broadcast
0            BCASTs
1            # of lookahead depth
1            DEPTHs
2            SWAP
64           swapping threshold
0            L1 in (0=transposed,1=no-transposed)
0            U  in (0=transposed,1=no-transposed)
1            Equilibration (0=no,1=yes)
8            memory alignment in double (>0)
EOF

echo "BPCE_HPL_N=$N"
echo "BPCE_HPL_NB=$NB"
echo "BPCE_HPL_P=$P"
echo "BPCE_HPL_Q=$Q"
echo "BPCE_HPL_GPU_AFFINITY=$GPU_AFFINITY"
echo "BPCE_HPL_SCRIPT=$HPL_SCRIPT"

# The vendor launcher may resolve resources relative to /workspace.
cd "$(dirname "$HPL_SCRIPT")"

HPL_COMMAND=(
    "$MPIEXEC" --host localhost -np 1 --bind-to none
    "$HPL_SCRIPT" --dat "$DAT" --no-multinode
    --gpu-affinity "$GPU_AFFINITY"
)
echo "BPCE_HPL_MPIEXEC=$MPIEXEC"
printf 'BPCE_HPL_LAUNCH='
printf '%q ' "${HPL_COMMAND[@]}"
printf '\n'

set +e

"${HPL_COMMAND[@]}" 2>&1 | tee "$LOG"

PIPE_RC=("${PIPESTATUS[@]}")
set -e

if (( PIPE_RC[0] != 0 || PIPE_RC[1] != 0 )); then
    echo "BPCE_HPL_FAILED: launcher=${PIPE_RC[0]} log-writer=${PIPE_RC[1]}" >&2
    (( PIPE_RC[0] != 0 )) && exit "${PIPE_RC[0]}"
    exit "${PIPE_RC[1]}"
fi

# A performance row alone is insufficient: require a residual-check pass.
if ! SUMMARY=$(LC_ALL=C awk -v n="$N" -v nb="$NB" -v p="$P" -v q="$Q" '
    function numeric(x) {
        return x ~ /^[+]?[0-9]+([.][0-9]*)?([eE][+-]?[0-9]+)?$/ &&
               tolower(sprintf("%.17g", x + 0)) !~ /inf|nan/
    }
    # Count all candidate rows. A matching row cannot cancel a malformed
    # row or a measurement for another problem size.
    $1 ~ /^W[A-Z0-9]+$/ && ($1 ~ /^W[RC][0-9]/ || $2 ~ /^[0-9]/) {
        rows++
        suffix = (NF == 9 && $8 == "(" && $9 ~ /[)]$/ && numeric(substr($9,1,length($9)-1)))
        if ((NF != 7 && !suffix) ||
            $2 !~ /^[0-9]+$/ || $3 !~ /^[0-9]+$/ || $4 !~ /^[0-9]+$/ || $5 !~ /^[0-9]+$/ ||
            $2 != n || $3 != nb || $4 != p || $5 != q ||
            !numeric($6) || !numeric($7) || ($7 + 0) <= 0)
            invalid = 1
        seconds = $6; gflops = $7
    }
    /tests? completed and passed residual checks/ {
        if (++passed != 1 || NF != 7 || $2 !~ /^tests?$/ || $1 !~ /^1$/ || $7 !~ /^checks[,.]?$/) invalid = 1
    }
    /tests? completed and failed residual checks/ {
        if (++failed != 1 || NF != 7 || $2 !~ /^tests?$/ || $1 !~ /^0$/ || $7 !~ /^checks[,.]?$/) invalid = 1
    }
    /tests? skipped because of illegal input values/ {
        if (++skipped != 1 || NF != 8 || $2 !~ /^tests?$/ || $1 !~ /^0$/ || $8 !~ /^values[,.]?$/) invalid = 1
    }
    /FAILED/ { invalid = 1 }
    END {
        if (rows == 1 && passed == 1 && !invalid)
            print seconds, gflops
        else
            exit 1
    }
' "$LOG"); then
    echo "BPCE_HPL_FAILED: missing/mismatched result or residual validation failure; see $LOG" >&2
    exit 4
fi

read -r HPL_TIME HPL_GFLOPS <<< "$SUMMARY"
echo "BPCE_HPL_TIME_SECONDS=$HPL_TIME"
echo "BPCE_HPL_GFLOPS=$HPL_GFLOPS"
echo "BPCE_HPL_RESIDUAL=PASSED"
echo "BPCE_HPL_OK"
