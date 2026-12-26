# SPDX-License-Identifier: Apache-2.0
"""Runtime-independent preparation session transport."""
import os
import re
import stat
from pathlib import Path
import select
import time

WORKER = r'''
test -n "${BASH_VERSION:-}" || exit 90
set +e
set +u
set -m
# Bash 3 rejects fractional read timeouts and otherwise loops without ever
# consuming CANCEL. Use the same control channel with whole-second polling.
if (( BASH_VERSINFO[0] < 4 )); then poll_seconds=1; else poll_seconds=0.1; fi
root="$1"
job=
trap 'if [[ -n "$job" ]]; then kill -KILL -- "-$job" 2>/dev/null || :; wait "$job" 2>/dev/null || :; fi' EXIT
trap 'exit 143' TERM HUP INT
exec 3< "$root/request" 4> "$root/reply"
printf 'READY\n' >&4
while IFS= read -r -d '' id <&3; do
    [[ "$id" == END || "$id" == CANCEL ]] && exit 0
    [[ "$id" =~ ^[0-9]+$ ]] || exit 91
    IFS= read -r -d '' wd <&3 || exit 92
    IFS= read -r -d '' merge <&3 || exit 92
    [[ "$merge" == 0 || "$merge" == 1 ]] || exit 92
    IFS= read -r -d '' ne <&3 || exit 93
    vars=(); args=()
    for ((i=0;i<ne;i++)); do
        IFS= read -r -d '' v <&3 || exit 94
        vars+=("$v")
    done
    IFS= read -r -d '' na <&3 || exit 95
    for ((i=0;i<na;i++)); do
        IFS= read -r -d '' v <&3 || exit 96
        args+=("$v")
    done
    (trap - EXIT TERM HUP INT; set +m
     if [[ "$merge" == 1 ]]; then exec 2>&1; fi
     cd -- "$wd" || exit 97
     set -- "$ne" "${vars[@]}" "${args[@]}"
     unset id wd ne na vars args i v root job token chunk rc merge
     if (( $1 )); then export "${@:2:$1}" || exit 97; fi
     shift "$(($1 + 1))"
     exec -- "$@") 3<&- 4>&- </dev/null \
        >"$root/$id.stdout" 2>"$root/$id.stderr" &
    job=$!
    token=
    while kill -0 "$job" 2>/dev/null || [[ -n "$token" ]]; do
        chunk=
        if IFS= read -r -d '' -t "$poll_seconds" chunk <&3; then
            token+="$chunk"
            [[ "$token" == CANCEL ]] || exit 99
            kill -KILL -- "-$job" 2>/dev/null || :
            wait "$job" 2>/dev/null || :
            job=
            printf '%s\n' "$id" > "$root/cancelled"
            exit 0
        fi
        token+="$chunk"
    done
    wait "$job"
    rc=$?
    kill -KILL -- "-$job" 2>/dev/null || :
    job=
    printf '%s %s\n' "$id" "$rc" >&4
done
exit 98
'''


class SessionWire:
    """Private FIFO transport; process lifecycle is owned by the caller."""

    def __init__(self, root):
        self.root = Path(root)
        self.root.mkdir(mode=0o700)
        self.tx = self.rx = None
        try:
            for name in ("request", "reply"):
                os.mkfifo(self.root / name, 0o600)
            self.tx = os.open(self.root / "request", os.O_RDWR | os.O_NONBLOCK)
            self.rx = os.open(self.root / "reply", os.O_RDWR | os.O_NONBLOCK)
        except BaseException:
            self.close()
            raise

    @staticmethod
    def remaining(process, deadline):
        if process.poll() is not None:
            raise RuntimeError("Preparation worker exited")
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("Preparation session deadline exceeded")
        return min(remaining, 0.1)

    def send(self, process, fields, deadline):
        encoded = [os.fsencode(value) for value in fields]
        if any(b"\0" in value for value in encoded):
            raise ValueError("NUL in session request")
        pending = memoryview(b"\0".join(encoded) + b"\0")
        while pending:
            delay = self.remaining(process, deadline)
            if select.select([], [self.tx], [], delay)[1]:
                try:
                    pending = pending[os.write(self.tx, pending):]
                except BlockingIOError:
                    pass

    def receive(self, process, deadline, streams=None):
        streams = streams or {}
        data = b""
        while not data.endswith(b"\n"):
            delay = self.remaining(process, deadline)
            for fd in select.select([self.rx, *streams], [], [], delay)[0]:
                try:
                    chunk = os.read(fd, 128 if fd == self.rx else 65536)
                except BlockingIOError:
                    continue
                if fd == self.rx:
                    data += chunk
                    if len(data) > 128:
                        raise RuntimeError("Invalid session response length")
                else:
                    streams[fd].extend(chunk)
        for fd, buffer in streams.items():
            while True:
                self.remaining(process, deadline)
                try:
                    chunk = os.read(fd, 65536)
                except BlockingIOError:
                    break
                if not chunk:
                    break
                buffer.extend(chunk)
        return data.decode("ascii").rstrip("\n")

    def close(self):
        for name in ("tx", "rx"):
            fd = getattr(self, name)
            if fd is not None:
                os.close(fd)
                setattr(self, name, None)
        for name in ("request", "reply"):
            (self.root / name).unlink(missing_ok=True)

from contextlib import contextmanager
import signal
import subprocess
import uuid
from .base import ExecutionRequest, prepared_command
from ..util import atomic_json, strict_json
from ..contracts import validate_setup_timeout


def completed_session(path, *, observation_timeout=False):
    if path.is_symlink() or not path.is_file():
        return False
    shutdown = strict_json(path.read_bytes())
    # Only a private, terminal, optional probe may be cancelled. The live
    # session and its receipt must agree, including successful cleanup.
    return (isinstance(shutdown, dict)
            and shutdown.get("mode") == ("CANCEL" if observation_timeout else "END")
            and type(shutdown.get("exit_code")) is int and shutdown["exit_code"] == 0
            and shutdown.get("cleanup_error", "missing") is None
            and shutdown.get("terminal_observation_timeout", False) is observation_timeout)


def require_group_exit(process):
    """Native launchers start in a private process group."""
    try:
        os.killpg(process.pid, 0)
    except ProcessLookupError:
        return
    raise RuntimeError("Native process group release unconfirmed: " + str(process.pid))


def stop_process(process):
    if process.poll() is None:
        try:
            os.killpg(process.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.wait(timeout=30)


class SessionProcess:
    def __init__(self, wire, process, evidence, cleanup_timeout):
        self.wire, self.process, self.evidence = wire, process, evidence
        self.index, self.failed = 0, False
        self.cleanup_timeout = cleanup_timeout
        self.shutdown_mode = "NOT_REQUESTED"
        self.cleanup_error = None
        self.terminal_observation_timeout = False

    def shutdown(self, token):
        self.wire.send(self.process, [token],
                       time.monotonic()+self.cleanup_timeout)
        rc = self.process.wait(timeout=self.cleanup_timeout)
        if rc != 0:
            raise RuntimeError("Session shutdown failed: " + str(rc))
        self.shutdown_mode = token

    def outputs(self, ident):
        result = []
        for name in ("stdout", "stderr"):
            p = self.wire.root / (ident + "." + name)
            try:
                fd = os.open(p, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
            except OSError as error:
                if self.failed and isinstance(error, FileNotFoundError):
                    # A timeout may precede creation of the worker streams.
                    result.append(b"")
                    continue
                raise RuntimeError("Missing or invalid session output") from error
            try:
                info = os.fstat(fd)
                if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
                    raise RuntimeError("Invalid session output file")
                with os.fdopen(fd, "rb", closefd=False) as stream:
                    result.append(stream.read())
            finally:
                os.close(fd)
        for name, data in zip(("stdout", "stderr"), result):
            with (self.evidence / (ident + "." + name + ".log")).open("xb") as log:
                log.write(data)
        return result

    @contextmanager
    def private_streams(self, ident):
        paths, streams = [], {}
        try:
            for name in ("stdout", "stderr"):
                p = self.wire.root / (ident + "." + name)
                os.mkfifo(p, 0o600)
                paths.append(p)
                streams[os.open(p, os.O_RDWR | os.O_NONBLOCK)] = bytearray()
            yield streams
        finally:
            for fd in streams:
                os.close(fd)
            if not self.failed or self.shutdown_mode == "CANCEL":
                for p in paths:
                    p.unlink(missing_ok=True)

    def run(self, command, timeout, environment=None,
            pwd="/bpce/work", *, merge_output=False,
            private_output=False, terminal_observation=False):
        if self.failed:
            raise RuntimeError("Failed session cannot be reused")
        validate_setup_timeout(timeout)
        if terminal_observation and not private_output:
            raise ValueError("Terminal observation requires private output")
        if private_output:
            with self.private_streams(str(self.index+1)) as streams:
                return self._run(command, timeout, environment, pwd,
                                 merge_output, streams, terminal_observation)
        return self._run(command, timeout, environment, pwd, merge_output,
                         None, False)

    def _run(self, command, timeout, environment, pwd, merge_output,
             streams, terminal_observation):
        req = ExecutionRequest(None, (), {} if environment is None else environment, pwd, command)
        self.index += 1
        ident = str(self.index)
        record = dict(argv=list(req.command), environment=dict(req.environment),
                      cwd=pwd, session_launch="launch.json", exit_code=None,
                      execution_scope="container-session-command",
                      merged_output=bool(merge_output))
        if streams is not None:
            record.update(output_retention="private-memory",
                          terminal_observation=terminal_observation)
        path = self.evidence / (ident + ".command.json")
        fields = [ident, pwd, "1" if merge_output else "0",
                  str(len(req.environment)),
                  *[k+"="+v for k,v in req.environment.items()],
                  str(len(req.command)), *req.command]
        deadline = time.monotonic()+timeout
        sent = False
        try:
            self.wire.send(self.process, fields, deadline)
            sent = True
            reply = self.wire.receive(self.process, deadline, streams)
            status = re.fullmatch(ident + r" (0|[1-9][0-9]{0,2})", reply)
            if not status:
                raise RuntimeError("Invalid session response")
            rc = int(status.group(1))
            if not 0 <= rc <= 255:
                raise RuntimeError("Invalid session command exit code")
        except BaseException as error:
            self.failed = True
            try:
                if not sent:
                    raise RuntimeError("Incomplete session request")
                self.shutdown("CANCEL")
            except Exception as cleanup:
                self.cleanup_error = str(cleanup)
                self.shutdown_mode = "FORCED_UNVERIFIED"
                stop_process(self.process)
            record.update(session_shutdown=self.shutdown_mode,
                          cleanup_error=self.cleanup_error)
            if streams is None:
                stdout, stderr = self.outputs(ident)
            else:
                stdout = stderr = b""
            self.terminal_observation_timeout = (
                terminal_observation and isinstance(error, TimeoutError)
                and self.shutdown_mode == "CANCEL" and self.cleanup_error is None)
            record.update(state="failed", timed_out=isinstance(error, TimeoutError))
            atomic_json(path, record)
            if isinstance(error, TimeoutError):
                raise subprocess.TimeoutExpired(command, timeout, stdout, stderr) from error
            raise
        stdout, stderr = (self.outputs(ident) if streams is None else
                          [bytes(buffer) for buffer in streams.values()])
        record.update(state="completed", exit_code=rc)
        atomic_json(path, record)
        return subprocess.CompletedProcess(list(command), rc, stdout, stderr)


@contextmanager
def open_session(rt, image, scratch, inputs, mounts, shell, timeout, evidence):
    """One bounded container lifetime for sequential preparation commands."""
    validate_setup_timeout(timeout)
    evidence = Path(evidence)
    evidence.mkdir(mode=0o700)
    scratch = Path(scratch).resolve()
    name = ".session-" + uuid.uuid4().hex
    wire = SessionWire(scratch / name)
    try:
        command = [shell, "-c", WORKER, "bpce-session", "/bpce/"+name]
        argv = rt.argv(image, scratch, inputs, mounts, command, {})
        with prepared_command(rt, argv) as launch:
            atomic_json(evidence/"launch.json", {
                "schema_version": 1,
                "transport": "fifo-session-v1",
                "argv": list(launch.argv),
            })
            with (evidence/"runtime.log").open("wb") as log:
                process = subprocess.Popen(
                    launch.argv, env=launch.host_environment,
                    stdin=subprocess.DEVNULL, stdout=log,
                    stderr=log, start_new_session=True)
                try:
                    if wire.receive(process,time.monotonic()+timeout)!="READY":
                        raise RuntimeError("Invalid session handshake")
                    session = SessionProcess(wire,process,evidence,timeout)
                    try:
                        yield session
                    except BaseException:
                        if not session.failed:
                            try:
                                session.shutdown("END")
                            except Exception as cleanup:
                                session.cleanup_error = str(cleanup)
                        raise
                    else:
                        if session.failed:
                            if not session.terminal_observation_timeout:
                                raise RuntimeError("Preparation session failed")
                        else:
                            session.shutdown("END")
                finally:
                    try:
                        if process.poll() is None:
                            if "session" in locals():
                                session.shutdown_mode = "FORCED_UNVERIFIED"
                            stop_process(process)
                        if getattr(rt, "setup_private_root", None) is not None:
                            require_group_exit(process)
                    finally:
                        atomic_json(evidence/"shutdown.json", {
                            "exit_code": process.poll(),
                            "mode": getattr(locals().get("session"),
                                            "shutdown_mode","STARTUP_FAILURE"),
                            "cleanup_error": getattr(locals().get("session"),
                                                     "cleanup_error",None),
                            "terminal_observation_timeout": getattr(
                                locals().get("session"), "terminal_observation_timeout", False),
                        })
    finally:
        wire.close()
