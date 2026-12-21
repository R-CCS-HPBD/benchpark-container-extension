# SPDX-License-Identifier: Apache-2.0
# Invoked as bash --noprofile --norc -p, immediately before the original argv.
# No user startup hook is evaluated by this shell. On success exec the payload.
# Keep all guard variables and shell options inside the check: experiments
# may already export names such as "engine", "source" or "token".
validate_mounts() (
set -eu
set -o pipefail
token=$1
engine=$2
shift 2
control=/bpce/.launch-admission
evidence=/bpce/.launch-evidence
case "$engine" in
    validation-test|validation-final|validation-preparation)
        control=/bpce-validation
        evidence=/bpce-validation-observed ;;
esac
die() { printf 'DISPOSABLE_MOUNT_REJECTED: %s\n' "$*" >&2; exit 125; }
[[ $token =~ ^[a-f0-9]{32}$ && $# -gt 0 ]] || die "invalid invocation"
declare -A modes=() classes=() identities=() filesystems=() suffixes=() seen=()
while IFS=$'\t' read -r dest mode kind id fs suffix extra; do
    [[ $dest == /* && -n $suffix && -z $extra && ! ${modes[$dest]+exists} ]] || die "invalid mount declaration"
    modes["$dest"]=$mode; classes["$dest"]=$kind; identities["$dest"]=$id
    filesystems["$dest"]=$fs; suffixes["$dest"]=$suffix
done < "$control/expected.tsv"

# Kernel escapes only these four characters, in particular backslash itself.
unescape() {
    decoded=${1//\\040/ }
    decoded=${decoded//\\011/$'\t'}
    decoded=${decoded//\\012/$'\n'}
    decoded=${decoded//\\134/\\}
}
file_id() { command -p stat -Lc '%d:%i' -- "$1"; }
# A covered mount can still appear in mountinfo. Attribute its flags to the
# visible object only if a descriptor opened at the target has that mount ID.
visible_mount() (
    local fd key value
    [[ -f $1 || -d $1 ]] || return 1
    exec {fd}< "$1" || return 1
    while read -r key value; do
        if [[ $key == mnt_id: ]]; then [[ $value == "$2" ]]; return; fi
    done < "/proc/self/fdinfo/$fd"
    return 1
)
# Accept an exposed device directory only if it cannot be used as a writable
# file tree by this UID. Nested mounts are evaluated separately from mountinfo.
device_tree() {
    local dir=$1 item link
    [[ -r $dir && -x $dir && ! -w $dir && ! -O $dir ]] || return 1
    for item in "$dir"/*; do
        if [[ -L $item ]]; then
            link=$(command -p readlink -f -- "$item") || return 1
            [[ -c $link ]] || return 1
        elif [[ -d $item ]]; then
            device_tree "$item" || return 1
        elif [[ ! -c $item ]]; then
            return 1
        fi
    done
}
# Private kernel tmpfs must have no backing visible in the worker's mount
# namespace. The native backend supplies a fresh mount namespace per launch.
private_tmpfs() {
    [[ $fs == tmpfs && ! ${host_devices[$device]+exists} &&
       " $propagation " != *" shared:"* && " $propagation " != *" master:"* ]]
}
# CE can create a session tmpfs in its own namespace, then attach one-way
# slave bindings of its subtrees. Only the host-selected profile accepts it.
ce_session=0
declare -A ce_groups=() ce_devices=() ce_filesystems=() ce_roots=() ce_parents=()
if [[ -f $control/ce-mount-policy ]]; then
    [[ $(< "$control/ce-mount-policy") == ce-session-v2 ]] || die "unknown CE mount policy"
    case "$engine" in singularity|validation-test|validation-final|validation-preparation) ;;
        *) die "incompatible CE mount policy" ;;
    esac
    ce_session=1
    : > "$evidence/ce-propagation.tsv"
    [[ -f $control/ce-host-groups && -f $control/ce-sources.tsv ]] || die "missing CE mount metadata"
    while read -r group; do
        [[ $group =~ ^[1-9][0-9]*$ ]] || die "invalid host propagation group"
        ce_groups["$group"]=1
    done < "$control/ce-host-groups"
    while IFS=$'\t' read -r dst dev typ origin group extra; do
        [[ $dst == /* && -z $extra && $origin == /* && $dev =~ ^[0-9]+:[0-9]+$ &&
           ( $group == - || ( $group =~ ^[1-9][0-9]*$ && ${ce_groups[$group]+exists} ) ) &&
           ${modes[$dst]+exists} &&
           ! ${ce_devices[$dst]+exists} ]] || die "invalid CE source metadata"
        ce_devices["$dst"]=$dev; ce_filesystems["$dst"]=$typ
        ce_roots["$dst"]=$origin; ce_parents["$dst"]=$group
    done < "$control/ce-sources.tsv"
fi
ce_session_entry() {
    [[ $fs == tmpfs && $device == "$session_dev" && ! ${host_devices[$device]+exists} &&
       $fsroot == "$dest" && $propagation == "$session_propagation" && ! -L $dest ]] || return 1
    if [[ -n $propagation ]]; then
        [[ $propagation =~ ^master:([1-9][0-9]*)$ ]] || return 1
        [[ ! ${ce_groups[${BASH_REMATCH[1]}]+exists} ]] || return 1
    fi
    case "$dest" in
        /dev) [[ -d $dest ]] || return 1 ;;
        /etc/passwd|/etc/group|/etc/resolv.conf) [[ -f $dest ]] || return 1 ;;
        *) return 1 ;;
    esac
    visible_mount "$dest" "$mid" || return 1
}
# Only a declared bind with its original file identity, effective mode and
# visible mount ID can use the CE trusted-host inbound-only policy. CE may
# create an intermediate propagation group, so equality to the host sender
# is not a valid identity test. Keep the source device/type/root checks.
ce_bound_source() {
    [[ $ce_session == 1 ]] || return 1
    [[ $propagation =~ ^master:([1-9][0-9]*)$ ]] || die "CE bind is not inbound-only at $dest ($propagation)"
    [[ ${ce_devices[$dest]+exists} ]] || die "CE bind source metadata missing at $dest"
    [[ ${classes[$dest]} == fixed || ${classes[$dest]} == private ||
       ${classes[$dest]} == output || ${classes[$dest]} == group ]] || die "CE bind class not eligible at $dest"
    [[ ${host_devices[$device]+exists} && $device == "${ce_devices[$dest]}" ]] || die "CE bind backing device mismatch at $dest"
    [[ $fs == "${ce_filesystems[$dest]}" ]] || die "CE bind filesystem mismatch at $dest"
    [[ $fsroot == "${ce_roots[$dest]}" ]] || die "CE bind root mismatch at $dest"
    printf 'CE_DECLARED_BIND target=%q host_sender=%s observed=%s\n' "$dest" "${ce_parents[$dest]}" "$propagation" >> "$evidence/ce-propagation.tsv"
}
check_ambient() {
    local managed
    for managed in "${!modes[@]}" /tmp /var/tmp /dev/shm; do
        [[ $dest != "$managed/"* ]] || die "undeclared mount within $managed at $dest"
    done
    case "$dest" in
        /tmp|/var/tmp)
            [[ $mode == rw ]] || die "temporary storage is read-only at $dest"
            if [[ $engine == docker ]]; then
                private_tmpfs && [[ $fsroot == / ]] || die "unconfirmed private temporary storage at $dest"
            else
                local receipt="$control/tmp.id"
                [[ $dest == /tmp ]] || receipt="$control/var_tmp.id"
                [[ -s $receipt && $(file_id "$dest") == "$(< "$receipt")" ]] || die "unexpected temporary storage at $dest"
            fi
            return ;;
        /dev/shm)
            private_tmpfs && [[ $fsroot == / && $mode == rw ]] || die "shared or invalid IPC storage at $dest"
            return ;;
    esac
    if [[ $ce_session == 1 ]]; then
        case "$dest" in
            /dev|/etc/passwd|/etc/group|/etc/resolv.conf)
                ce_session_entry || die "unverified CE session mount at $dest ($fs, $device, $propagation)"
                return 0 ;;
        esac
    fi
    if [[ $engine == validation-* ]]; then
        case "$dest:$fs" in
            /proc:proc|/dev/pts:devpts|/dev/mqueue:mqueue) return 0 ;;
            /etc/passwd:tmpfs|/etc/group:tmpfs)
                private_tmpfs && [[ $device == "$session_dev" && $fsroot == "$dest" ]] && return 0 ;;
            /dev:tmpfs) private_tmpfs && [[ $fsroot == /dev ]] && return 0 ;;
            /dev/null:devtmpfs|/dev/zero:devtmpfs|/dev/random:devtmpfs|/dev/urandom:devtmpfs|/dev/tty:devtmpfs)
                [[ -c $dest && $fsroot == "/${dest##*/}" ]] && return 0 ;;
        esac
        die "undeclared validation mount $dest ($fs)"
    fi
    [[ $mode != ro ]] || return 0
    # Each nested mount goes through this same decision. A disk or a shared
    # tmpfs bind under a kernel subtree does not inherit its parent's status.
    case "$dest:$fs" in
        /proc:proc|/proc/*:proc|/sys:sysfs|/sys/*:sysfs|/sys/fs/cgroup:cgroup2|/sys/fs/cgroup:cgroup|\
        /dev/pts:devpts|/dev/mqueue:mqueue) return 0 ;;
        /dev/*:devtmpfs|/dev/*:tmpfs)
            [[ -c $dest ]] && return 0
            if [[ $fs == devtmpfs && -d $dest ]]; then device_tree "$dest" && return 0; fi ;;
    esac
    if private_tmpfs; then
        if [[ -n $session_dev && $device == "$session_dev" ]]; then return 0; fi
        case "$dest" in
            /dev|/proc/*|/sys/*) [[ -d $dest && $fsroot == / ]] && return 0 ;;
        esac
    fi
    if [[ -S $dest ]]; then
        # A socket cannot be opened for reading. Inspect one O_PATH descriptor
        # without connecting; never follow a symlink to an endpoint.
        command -p -v python3 >/dev/null || die "cannot verify socket mount ID at $dest (python3 unavailable)"
        command -p python3 -I -B -S - "$dest" "$mid" <<'PY_SOCKET' || die "cannot verify socket mount at $dest (mount ID $mid)"
import os
import stat
import sys

path, expected = sys.argv[1:]
try:
    fd = os.open(path, os.O_PATH | os.O_NOFOLLOW | os.O_CLOEXEC)
    try:
        if not stat.S_ISSOCK(os.fstat(fd).st_mode):
            sys.exit("visible object is not a socket")
        with open("/proc/self/fdinfo/%d" % fd) as info:
            actual = next((row.split()[1] for row in info if row.startswith("mnt_id:")), None)
        if actual != expected:
            sys.exit("visible socket mount ID %s differs from expected %s" % (actual, expected))
    finally:
        os.close(fd)
except (AttributeError, OSError) as error:
    sys.exit("socket metadata unavailable: %s" % error)
PY_SOCKET
        printf 'DISPOSABLE_MOUNT_OBSERVED rule=ambient-unix-socket type=socket mount_id=%s path=%q\n' "$mid" "$dest" >&2
        return 0
    fi
    die "cannot establish private writable backing at $dest ($fs, $device, $fsroot)"
}
shopt -s nullglob dotglob
declare -A private_ns=() host_devices=()
while read -r number; do
    [[ $number =~ ^[0-9]+:[0-9]+$ ]] || die "invalid host backing device"
    host_devices["$number"]=1
done < "$control/host-devices"
(( ${#host_devices[@]} )) || die "missing host backing devices"
: > "$evidence/namespaces.tsv"
while IFS=$'\t' read -r name host_id; do
    case "$name" in mnt|pid|ipc) ;; *) die "unknown namespace" ;; esac
    actual=$(file_id "/proc/self/ns/$name") || die "missing $name namespace"
    [[ $actual != "$host_id" && ! ${private_ns[$name]+exists} ]] || die "shared $name namespace"
    private_ns["$name"]=$actual
    printf '%s\t%s\n' "$name" "$actual" >> "$evidence/namespaces.tsv"
done < "$control/host-namespaces.tsv"
(( ${#private_ns[@]} == 3 )) || die "incomplete namespace contract"
# Use the exact snapshot evaluated by the guard as the raw evidence.
command -p cat /proc/self/mountinfo > "$evidence/mountinfo" || die "mountinfo snapshot"
session_dev=''
session_propagation=''
while IFS= read -r line; do
    read -r mid parent device root point flags tags <<< "${line%%" - "*}"
    if [[ $point == /dev && $root == /dev && $line == *' - tmpfs '* ]]; then
        session_dev=$device
        session_propagation=$tags
    fi
done < "$evidence/mountinfo"
if [[ $ce_session == 1 && -z $session_dev ]]; then die "missing CE session /dev"; fi
while IFS= read -r line; do
    [[ $line == *" - "* ]] || die "invalid mountinfo"
    before=${line%%" - "*}
    after=${line#*" - "}
    read -r mid parent device root point flags propagation <<< "$before"
    read -r fs source super <<< "$after"
    unescape "$point"; dest=$decoded
    unescape "$root"; fsroot=$decoded
    [[ ! ${seen[$dest]+exists} ]] || die "stacked mount at $dest"
    seen["$dest"]=1
    case ",$flags," in *,ro,*) mode=ro ;; *,rw,*) mode=rw ;; *) die "missing mount access mode at $dest" ;; esac
    if [[ $mode == rw && ,$super, == *,ro,* ]]; then mode=ro; fi
    if [[ $dest == / ]]; then
        if [[ $engine == validation-preparation && $mode == ro ]]; then
            case "$fs" in squashfs|fuse.squashfuse*|overlay|fuse.*overlay*) continue ;; esac
            die "unexpected preparation root filesystem $fs"
        fi
        [[ $mode == rw ]] || die "read-only rootfs"
        case "$engine:$fs" in
            validation-*:overlay|validation-*:fuse.*overlay*) ;;
            docker:overlay|docker:fuse.overlayfs|docker:fuse.fuse-overlayfs|docker:btrfs|docker:zfs|docker:ext4|docker:xfs) ;;
            apptainer:overlay|singularity:overlay|apptainer:fuse.*overlay*|singularity:fuse.*overlay*) ;;
            *) die "unsupported disposable rootfs type $fs" ;;
        esac
    elif [[ ${modes[$dest]+exists} ]]; then
        visible_mount "$dest" "$mid" || die "declared mount is hidden at $dest"
        [[ $mode == "${modes[$dest]}" ]] || die "mode mismatch at $dest"
        [[ ${filesystems[$dest]} == - || ${filesystems[$dest]} == "$fs" ]] || die "filesystem mismatch at $dest"
        if [[ ${classes[$dest]} == engine ]]; then
            [[ $fsroot == *"${suffixes[$dest]}" ]] || die "unexpected Engine source at $dest"
        else
            [[ $(file_id "$dest") == "${identities[$dest]}" ]] || die "source mismatch at $dest"
        fi
        if [[ " $propagation " == *" shared:"* || " $propagation " == *" master:"* ]]; then
            ce_bound_source || die "externally propagated mount at $dest ($propagation)"
        fi
    else
        check_ambient
    fi
done < "$evidence/mountinfo"
[[ ${seen[/]+exists} ]] || die "missing rootfs"
if [[ -f $control/qualified-apptainer ]]; then
    [[ ${HOME:-} == /bpce/home && $(file_id "$HOME") == "$(< "$control/qualified-apptainer")" ]] || die "unexpected HOME or private directory"
fi
for dest in "${!modes[@]}"; do
    [[ ${seen[$dest]+exists} ]] || die "missing mount at $dest"
done
if [[ $engine == validation-* ]]; then
    while IFS=$'\t' read -r var dest id; do
        [[ ${!var:-} == "$dest" && -d $dest && -w $dest && $(file_id "$dest") == "$id" ]] ||
            die "unexpected validation $var at ${!var:-unset}"
        printf '%s\t%s\t%s\n' "$var" "$dest" "$id" >> "$evidence/environment.tsv"
    done < "$control/environment.tsv"
fi
digest=$(command -p sha256sum < "$evidence/mountinfo") || die "cannot digest mount snapshot"
printf '%s\n' "${digest%% *}" > "$evidence/mountinfo.sha256"
printf '%s\n' "$token" > "$evidence/accepted" || die "cannot retain admission"
)

validate_mounts "$@"
case $? in 0) ;; *) exit 125 ;; esac
shift 2
exec "$@"
