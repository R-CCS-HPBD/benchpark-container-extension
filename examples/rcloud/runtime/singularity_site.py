#!/usr/bin/python3 -I
# SPDX-License-Identifier: Apache-2.0
"""System-local SIF alignment for fresh, unsigned native CE outputs only."""
import os
import re
import shutil
import stat
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

import hashlib
import json

HERE = Path(__file__).resolve().parent
PROFILE = json.loads((HERE / "ce.json").read_text())
CE = PROFILE["executable"]

# SIF 01. Sylabs sif/v2 pkg/sif/{sif,descriptor,create}.go, little-endian.
HEADER = struct.Struct("<32x10s3s3s32x6q")
DESCRIPTOR = struct.Struct("<iBIIIqqq160x384s")
OBJECT_SIZE = struct.calcsize("<iBIIIq")
ALIGN = 4096


def require(ok, why):
    if not ok:
        raise ValueError(why)


def layout(f):
    eof = os.fstat(f.fileno()).st_size
    f.seek(0)
    magic, ver, arch, free, count, table, tsize, data, dsize = HEADER.unpack(f.read(HEADER.size))
    require((magic, ver) == (b"SIF_MAGIC\0", b"01\0") and arch in (b"02\0", b"04\0"),
            "expected a native amd64 or arm64 SIF v01")
    require(0 <= free < count <= 4096 and tsize == count * DESCRIPTOR.size and
            HEADER.size <= table <= 1048576 and table + tsize == data and
            data + dsize == eof, "unexpected descriptor table or trailing data")
    f.seek(table)
    live = []
    for i in range(count):
        kind, used, oid, group, link, pos, size, span, extra = DESCRIPTOR.unpack(f.read(DESCRIPTOR.size))
        if used:
            require(used == 1 and kind in (0x4001, 0x4002, 0x4003, 0x4004, 0x4006)
                    and link == 0, "signed, linked or unsupported SIF object")
            require(pos >= data and size >= 0 and pos + size <= eof, "invalid object boundaries")
            live.append((pos, size, span, kind, extra, table + i * DESCRIPTOR.size, oid))
    require(len(live) == count - free and sum(r[3] == 0x4004 for r in live) == 1,
            "expected one filesystem")
    cursor = data
    for pos, size, span, kind, extra, desc, oid in sorted(live):
        require(pos >= cursor and pos + size - cursor == span, "inconsistent SIF object extent")
        cursor = pos + size
    require(cursor == eof and kind == 0x4004 and pos % ALIGN == 0 and size >= 96
            and struct.unpack_from("<ii3s", extra) == (1, 2, arch),
            "expected a final aligned primary SquashFS partition")
    f.seek(pos)
    sb = f.read(96)
    used = struct.unpack_from("<Q", sb, 40)[0]
    require(sb[:4] == b"hsqs" and struct.unpack_from("<HH", sb, 28) == (4, 0)
            and 96 <= used <= size, "invalid or truncated SquashFS")
    return pos, size, span, desc, dsize, used, oid


def align_new(path):
    # Caller must supply a newly created file, never an accepted image or a cache hit.
    st = path.lstat()
    require(stat.S_ISREG(st.st_mode) and st.st_uid == os.getuid(), "unexpected output owner or type")
    with path.open("rb") as f:
        before = layout(f)
    pos, size, span, desc, dsize, used, oid = before
    pad = (-size) % ALIGN
    if not pad:
        return 0
    require(used == size, "unrecognized partial padding")
    # A pull may be hard-linked to CE's internal cache. Break that link before writing.
    mode = st.st_mode & 0o777
    if st.st_nlink != 1:
        with tempfile.TemporaryDirectory(dir=path.parent) as d:
            isolated = Path(d) / "copy"
            shutil.copyfile(path, isolated)
            isolated.chmod(mode)
            os.replace(isolated, path)
    path.chmod(mode | 0o200)
    try:
        with os.fdopen(os.open(path, os.O_RDWR | os.O_NOFOLLOW), "r+b") as f:
            require(os.fstat(f.fileno()).st_nlink == 1 and layout(f) == before, "output changed")
            f.seek(pos + size)
            f.write(bytes(pad))
            f.seek(desc + OBJECT_SIZE)
            f.write(struct.pack("<qq", size + pad, span + pad))
            f.seek(HEADER.size - 8)
            f.write(struct.pack("<q", dsize + pad))
            f.flush()
            require(layout(f) == (pos, size + pad, span + pad, desc, dsize + pad, used, oid),
                    "SIF metadata verification failed")
            f.seek(pos + size)
            require(f.read() == bytes(pad), "invalid trailing zeros")
    finally:
        path.chmod(mode)
    print(f"SITE_SIF object={oid} offset={pos} used={used} pad={pad} size={size+pad}",
          file=sys.stderr, flush=True)
    return pad


def runtime_home(args):
    # Preparation and validation already specify their native --home.
    if args[:1] != ["exec"] or "--env" not in args:
        return args
    index = args.index("--env")
    flags = args[:index]
    if "--home" in flags:
        return args
    import csv
    import io
    fields = next(csv.reader([args[index + 1]], strict=True))
    homes = [v for v in fields if v.startswith("HOME=")]
    if not homes:
        return args
    require(homes == ["HOME=/bpce/home"] or homes == ["HOME=/bpce/home"] * 2,
            "unexpected requested HOME")
    require("--containall" in flags and "--writable-tmpfs" in flags and
            "--no-mount" in flags and
            "home" in flags[flags.index("--no-mount") + 1].split(","),
            "expected contained disposable execution")
    binds = [flags[i + 1] for i, v in enumerate(flags) if v == "--bind"]
    scratch = [Path(v[:-len(":/bpce:rw")]) for v in binds if v.endswith(":/bpce:rw")]
    require(len(scratch) == 1, "expected one declared /bpce scratch bind")
    home = scratch[0] / "home"
    require(home.is_absolute() and home.resolve(strict=True) == home and
            home.is_dir() and home.stat().st_uid == os.getuid() and
            stat.S_IMODE(home.stat().st_mode) & 0o077 == 0,
            "expected the existing private scratch/home")
    # CE does not permit HOME via --env. The existing /bpce bind supplies
    # its directory; retain --no-mount home to avoid a host-home mount.
    remaining = [v for v in fields if not v.startswith("HOME=")]
    if remaining:
        if len(remaining) == 1:
            remaining *= 2
        stream = io.StringIO()
        csv.writer(stream, lineterminator="").writerow(remaining)
        env_args = ["--env", stream.getvalue()]
    else:
        env_args = []
    print("SITE_HOME=/bpce/home via native --home; original mount guard retained",
          file=sys.stderr, flush=True)
    return [*flags, "--home", str(home) + ":/bpce/home", *env_args, *args[index+2:]]

def runtime_linker(args):
    # Native CE --nv injects the actual driver libraries here. The dynamic
    # loader path is not GCC's link-time search path. Keep all existing flags.
    if args[:1] != ["exec"] or "--env" not in args:
        return args
    index = args.index("--env")
    if "--nv" not in args[:index]:
        return args
    import csv
    import io
    fields = next(csv.reader([args[index + 1]], strict=True))
    path = "/.singularity.d/libs"
    matches = [i for i, v in enumerate(fields) if v.startswith("LIBRARY_PATH=")]
    for i in matches:
        value = fields[i].split("=", 1)[1]
        if path not in value.split(":"):
            fields[i] = "LIBRARY_PATH=" + (value + ":" if value else "") + path
    if not matches:
        fields.append("LIBRARY_PATH=" + path)
    stream = io.StringIO()
    csv.writer(stream, lineterminator="").writerow(fields)
    print("SITE_CUDA_LINK=/.singularity.d/libs", file=sys.stderr, flush=True)
    return [*args[:index + 1], stream.getvalue(), *args[index + 2:]]


def main(args):
    args = runtime_linker(args)
    args = runtime_home(args)
    # Match only the pinned Extension's new, unpublished output paths.
    if args[:1] == ["pull"] and len(args) == 3 and re.fullmatch(
            r"docker://[^\s]+@sha256:[0-9a-f]{64}", args[2]) and re.fullmatch(
            r"\.pull-[a-zA-Z0-9_-]+\.sif", Path(args[1]).name):
        out = Path(args[1])
    elif args[:1] == ["build"] and len(args) >= 3 and Path(args[-2]).name == "image.sif" and (
            Path(args[-2]).parent.name.startswith(".building-") and
            Path(args[-1]) == Path(args[-2]).with_suffix(".def")):
        out = Path(args[-2])
    else:
        cmd = [CE]
        if args[:1] in (["exec"], ["test"]) and PROFILE.get("local_sha256"):
            local = HERE / "singularity.conf"
            require(PROFILE["suid_install"] == "0" and not local.is_symlink()
                    and hashlib.sha256(local.read_bytes()).hexdigest() == PROFILE["local_sha256"],
                    "CE profile mismatch")
            cmd += ["--config", str(local)]
        os.execv(CE, [*cmd, *args])
    require(out.is_absolute() and not os.path.lexists(out), "expected a fresh absolute SIF output")
    # A timed-out pull kills only the direct child of the Extension. Keep CE
    # tied to this process on Linux, including the fork-to-exec race.
    import ctypes
    import signal
    prctl = ctypes.CDLL(None).prctl
    parent = os.getpid()
    def child_setup():
        if prctl(1, signal.SIGKILL, 0, 0, 0) != 0 or os.getppid() != parent:
            os._exit(125)
    rc = subprocess.call([CE, *args], preexec_fn=child_setup if args[0] == "pull" else None)
    if rc:
        return rc if rc > 0 else 128 - rc
    align_new(out)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main(sys.argv[1:]))
    except (ValueError, OSError, struct.error) as exc:
        sys.exit("SITE_SIF_ERROR " + str(exc))
