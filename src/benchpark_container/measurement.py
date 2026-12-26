# SPDX-License-Identifier: Apache-2.0
"""Correlate one Ramble result with the executed command and its sealed CER.

The Application interprets raw measurements during analyze. The CLI can
compare the saved decision to the same evidence without importing an App.
"""
import hashlib
from pathlib import Path
import re
import shlex

from .cer.validation import validate_final, validate_record
from .planning import worker_argv
from .util import (ValidationError, atomic_json, atomic_json_verified, identity,
                   inside, sha256, strict_json)


class _Missing(ValidationError):
    pass


class _Conflict(ValidationError):
    pass


def _require(ok, message):
    if not ok:
        raise _Conflict(message)


def _path(root, relative):
    path = inside(root, relative)
    _require(path.resolve() == path, "linked measurement evidence")
    return path


def _file(root, relative):
    path = _path(root, relative)
    if not path.exists():
        raise FileNotFoundError(relative)
    _require(path.is_file(), "invalid measurement file")
    return path


def _json(root, relative):
    return strict_json(_file(root, relative).read_bytes())


def _directory(workspace, binding):
    folder = _path(workspace, binding["directory"])
    _require(workspace / "experiments" in folder.parents, "unexpected experiment directory")
    return folder


def bind_experiment(workspace, folder, expander, executable, exit_log):
    """Only local, unambiguous outputs participate. Never redirect Ramble."""
    try:
        return {"directory": str(folder.relative_to(workspace)),
                "namespace": expander.expand_var_name("experiment_namespace"),
                "executable": executable,
                "log": str(Path(expander.expand_var_name("log_file")).relative_to(folder)),
                "exits": str(Path(exit_log).relative_to(folder))}
    except (ValueError, TypeError):
        return None


def _receipt(record):
    return {"attempt_id": record["attempt_id"], "condition_id": record["condition_id"],
            "record_sha256": record["record_sha256"],
            "directory": record["resolved"]["measurement"]["directory"]}


def _saved_receipt(state, receipt):
    _require(re.fullmatch("[0-9a-f]{32}", receipt["attempt_id"]), "invalid attempt ID")
    return _path(state, "measurements/" + receipt["attempt_id"] + "/receipt.json")


def _current_receipt(state, folder):
    receipt = _json(folder, "bpce-attempt.json")
    saved = _saved_receipt(state, receipt)
    _require(_json(saved.parent, saved.name) == receipt
             and _directory(state.parent, receipt) == folder, "attempt receipt mismatch")
    return receipt


def record_attempt(resources, record):
    # Keep every binding outside the transient run directory. The local
    # pointer is independent of the combined log, including its BPCE_CER line.
    state = Path(resources).resolve().parent
    receipt = _receipt(record)
    folder = _directory(state.parent, receipt)
    _require(folder == Path.cwd(), "unexpected measurement working directory")
    atomic_json(_saved_receipt(state, receipt), receipt)
    current = _path(folder, "bpce-attempt.json")
    if current.exists():
        # Ramble may run the identical command again without removing prior
        # files. Replace only a pointer backed by our own immutable receipt.
        _current_receipt(state, folder)
        atomic_json(current, receipt, replace=True)
    else:
        atomic_json(current, receipt)


def _cer_path(state, receipt):
    attempt, condition = receipt["attempt_id"], receipt["condition_id"]
    _require(re.fullmatch("[0-9a-f]{32}", attempt) and re.fullmatch("[0-9a-f]{64}", condition),
             "invalid attempt identity")
    return _file(state, f"runs/{condition}/{attempt}/cer.json")


def _check_logs(folder, cer, record, binding):
    name = binding["executable"]
    status = _file(folder, binding["exits"])
    _require(status.read_bytes().splitlines() == [
        f"Exit code for {name}: 0".encode(), b"Final exit code: 0"], "command exit mismatch")
    # The worker tees its output verbatim, then prints exactly one CER line.
    # Consume precisely the sealed number of bytes, even for large logs.
    logged = record["files"]["benchmark.log"]
    digest = hashlib.sha256()
    with _file(folder, binding["log"]).open("rb") as stream:
        remaining = logged["bytes"]
        carry, marker = b"\n", b"\nBPCE_CER="
        while remaining > 0:
            chunk = stream.read(min(remaining, 1024 * 1024))
            _require(chunk, "truncated measurement output")
            digest.update(chunk)
            body = carry + chunk
            _require(marker not in body, "duplicate attempt pointer in command output")
            carry = body[1-len(marker):]
            remaining -= len(chunk)
        _require(digest.hexdigest() == logged["sha256"], "measurement output differs from attempt")
        _require(stream.readline() == f"BPCE_CER={cer}\n".encode(), "attempt pointer mismatch")
        for trailer in stream:
            _require(trailer.startswith((b"BPCE_PROFILER_LINK=", b"BPCE_PROFILER_LINK_PENDING=")),
                     "unexpected output or duplicate attempt pointer")
    return sha256(status)


def _application(state, spec):
    declaration = spec["benchmark_source"]["declaration"]
    name = "benchmark-source/repository/" + declaration["application"] + "/application.py"
    path = _file(state, "resources/" + name)
    _require(sha256(path) == spec["resources"][name], "measurement application changed")
    return path


def _check_command(state, folder, record):
    spec, observed = record["resolved"], record["observed"]
    concrete = _file(state, "concrete/" + identity(spec) + ".json")
    _require(identity(strict_json(concrete.read_bytes())) == identity(spec)
             and identity(_json(state, "plans/container.json")) == spec["plan_sha256"],
             "concrete command or parent plan mismatch")
    _require(spec["executables"] == [spec["measurement"]["executable"]],
             "ambiguous measurement command")
    helper = _file(state, "resources/runtime.pyz")
    _require(sha256(helper) == spec["resources"]["runtime.pyz"], "worker digest mismatch")
    argv = worker_argv(helper.parent, spec, concrete, sha256(concrete))
    script = _file(folder, "execute_experiment")
    _require(sha256(script) == observed["submission_sha256"]
             and script.read_text().count("{ " + shlex.join(argv) + " || {") == 1,
             "submitted command mismatch")
    expected = "set -euo pipefail\n" + "\n".join(spec["command"]) + "\n"
    _require(hashlib.sha256(expected.encode()).hexdigest() == observed["benchmark_script_sha256"]
             and isinstance(observed["command"], list) and observed["command"],
             "executed command mismatch")
    # Only consult built-in readers. Archived provider code must never run.
    from .backends.registry import BACKENDS
    backend = BACKENDS.get(spec["runtime"]["runtime"])
    if backend is not None:
        _require(backend.matches_measurement_launch(spec, observed), "runtime launch mismatch")


def _match(mapping, key, expected, label):
    if key not in mapping:
        raise _Missing(f"missing measurement {label}: {key}")
    actual = mapping[key]
    _require(type(actual) is type(expected) and actual == expected,
             f"measurement {label} mismatch: {key}")


def _fields(row, binding):
    fields, exits = {}, []
    for context in row["CONTEXTS"]:
        for item in context["foms"]:
            name = item["name"]
            if item["origin_type"] == "application":
                _require(item["origin"] == row["application_name"] and name not in fields,
                         "duplicate or foreign application FoM")
                if "fom_context" in binding:
                    expected = binding["fom_context"]
                    _match(context, "name", expected["name"], "context")
                    for key, value in expected["context_vars"].items():
                        _match(context.get("context_vars", {}), key, value, "context")
                fields[name] = {"value": item["value"], "units": item["units"]}
            elif item["origin"] == "exit-code":
                exits.append((context["context_vars"]["exec_name"], item["value"]))
    _require(exits == [(binding["executable"], "0")], "analyzed command exit mismatch")
    return fields


def _checked_row(folder, row, record):
    binding = record["resolved"]["measurement"]
    variables = row["RAMBLE_VARIABLES"]
    _require(row["name"] == row["experiment_namespace"] == binding["namespace"]
             and row["experiment_name"] == record["ramble_experiment"]
             and variables["repeat_index"] == record["repeat_index"]
             and Path(variables["experiment_run_dir"]).resolve() == folder,
             "attempt experiment or repeat mismatch")
    for key, value in (("log_file", binding["log"]), ("exit_code_log", binding["exits"])):
        _require(Path(variables[key]).resolve() == _file(folder, value), "analyzed output path mismatch")
    # The fixed Ramble Expander joins the versioned application, workload
    # and experiment. Do not split their names or compare simplified labels.
    workload = row["application_namespace"] + "." + row["workload_name"]
    _require(row["workload_namespace"] == workload
             and workload + "." + row["experiment_name"] == binding["namespace"],
             "workload namespace mismatch")
    _require(row["RAMBLE_STATUS"] == row["EXPERIMENT_STATUS"] == "SUCCESS", "Ramble analysis failed")
    # Apps export the measurement axes at experiment init. Leave unrelated
    # display variables free, including columns added after analysis.
    spec = record["resolved"]
    for key in spec["export_variables"]:
        _match(variables, key, spec["parameters"][key], "variable")
    return _fields(row, binding)


def _correspondence(state, folder, row, receipt, cer, record):
    spec = record["resolved"]
    binding = spec["measurement"]
    _require(_receipt(record) == receipt and _directory(state.parent, binding) == folder,
             "attempt receipt or directory mismatch")
    _require(record["status"] == "COMPLETED" and record["result"]["runtime_process_exit_code"] == 0,
             "attempt did not complete")
    _check_command(state, folder, record)
    exit_digest = _check_logs(folder, cer, record, binding)
    return dict(receipt, repeat_index=record["repeat_index"], experiment=binding["namespace"],
                executable=binding["executable"], plan_sha256=spec["plan_sha256"],
                concrete_sha256=identity(spec), command_sha256=identity(spec["command"]),
                launch_sha256=identity(record["observed"]["command"]), exit_sha256=exit_digest,
                foms=_checked_row(folder, row, record))


def _decision_path(state, decision):
    return _path(state, "measurements/" + decision["attempt_id"] + "/" + identity(decision) + ".json")


def _analyze(state, app, row):
    if not callable(getattr(app, "bpce_measurements", None)):
        return {"status": "UNVERIFIABLE", "reason": "no application measurement contract"}
    folder = Path(app.expander.expand_var_name("experiment_run_dir")).resolve()
    _require(state.parent / "experiments" in folder.parents, "foreign experiment folder")
    receipt = _current_receipt(state, folder)
    cer = _cer_path(state, receipt)
    record = validate_record(strict_json(cer.read_bytes()))
    validate_final(cer, record)
    decision = _correspondence(state, folder, row, receipt, cer, record)
    spec = record["resolved"]
    _require(_application(state, spec) == Path(app._file_path).resolve(),
             "measurement application origin mismatch")
    sources = {}

    def read(name):
        entry = record["files"][name]
        data = _file(cer.parent, name).read_bytes()
        digest = hashlib.sha256(data).hexdigest()
        _require(digest == entry["sha256"] and len(data) == entry["bytes"], "source output changed")
        sources[name] = digest
        return data

    _require(app.evaluate_success(), "application rejected measurement output")
    try:
        measurements = app.bpce_measurements(read, dict(spec["parameters"]))
        expected = {k: {"value": v, "units": u} for k, (v, u) in measurements.items()}
    except _Conflict:
        raise
    except (ValueError, TypeError, ArithmeticError) as error:
        raise _Conflict("inconsistent measurement evidence: application source output") from error
    _require(sources and expected and identity(expected) == identity(decision["foms"]),
             "source output and FoMs differ")
    sources["benchmark.log"] = record["files"]["benchmark.log"]["sha256"]
    decision.update(status="ADOPTED", source_sha256=sources)
    atomic_json_verified(_decision_path(state, decision), decision)
    return decision


def _legacy_context(cer, record):
    """Use the CLI installation's Apps data, never Python from a saved run."""
    catalog = Path(__file__).with_name("legacy-measurement-contexts.json")
    if catalog.is_symlink() or not catalog.is_file():
        raise _Missing("missing application context catalog")
    rules = strict_json(catalog.read_bytes())
    spec = record["resolved"]
    manifest = spec["benchmark_source"]
    application = manifest["declaration"]["application"]
    if not isinstance(rules, dict):
        raise _Missing("invalid application context catalog")
    if application not in rules:
        index = catalog.with_name("legacy-measurement-apps.json")
        if index.is_symlink() or not index.is_file():
            raise _Missing("missing application context index")
        required = strict_json(index.read_bytes())
        if not isinstance(required, list) or not required or not all(isinstance(p, str) for p in required):
            raise _Missing("invalid application context index")
        if application not in required:
            return None
    versions = rules.get(application)
    if not isinstance(versions, dict):
        raise _Missing("missing application context rules")
    relative = application + "/application.py"
    resource = "benchmark-source/repository/" + relative
    archived = "source-evidence/repository/" + relative
    entry = manifest["files"][relative]
    digest = spec["resources"][resource]
    _require(entry["resource"] == resource and entry["sha256"] == digest
             and record["files"][archived]["sha256"] == digest
             and sha256(_file(cer.parent, archived)) == digest,
             "archived measurement application mismatch")
    rule = versions.get(digest)
    if not isinstance(rule, dict):
        raise _Missing("no measurement context for this application version")
    # The Apps declaration is independent of both result views. Never
    # infer which fields are mandatory from the keys that survived.
    variables = rule.get("context_vars")
    if (not isinstance(rule.get("name"), str) or not rule["name"]
            or not isinstance(variables, dict)
            or rule.get("required_context_vars") != sorted(variables)
            or not all(k and isinstance(v, str) and v for k, v in variables.items())):
        raise _Missing("incomplete application context rule")
    return rule


def _check_contexts(cached, published):
    """Without a frozen context declaration, only compare the two accounts."""
    def by_metric(row):
        return {item["name"]: ctx for ctx in row["CONTEXTS"] for item in ctx["foms"]
                if item["origin_type"] == "application"}

    right = by_metric(published)
    for metric, left in by_metric(cached).items():
        other = right[metric]
        _match(other, "name", left["name"], "context")
        a, b = left.get("context_vars", {}), other.get("context_vars", {})
        if a.keys() != b.keys():
            raise _Missing("missing measurement context for " + metric)
        _require(identity(a) == identity(b), "measurement context mismatch for " + metric)


def _readback(cer, record):
    if record.get("schema") == "legacy" or "measurement" not in record["resolved"]:
        return {"status": "UNVERIFIABLE", "reason": "measurement evidence not recorded"}
    cer = Path(cer).resolve()
    if cer.is_dir():
        cer = cer / "cer.json"
    if len(cer.parents) < 5 or cer.parents[3].name != ".benchpark-extensions":
        return {"status": "UNVERIFIABLE", "reason": "no analysis workspace"}
    state = cer.parents[3]
    folder = _directory(state.parent, record["resolved"]["measurement"])
    receipt = _current_receipt(state, folder)
    _require(_cer_path(state, receipt) == cer, "different attempt selected")
    row = _json(folder, "ramble_results_cache.json")
    expected = _correspondence(state, folder, row, receipt, cer, record)
    _application(state, record["resolved"])
    decision = row["BPCE_MEASUREMENT"]
    if decision["status"] == "UNVERIFIABLE":
        return {"status": "UNVERIFIABLE", "reason": "analysis lacks measurement evidence"}
    _require(decision["status"] == "ADOPTED", "measurement was not adopted")
    _require(identity({key: decision[key] for key in expected}) == identity(expected),
             "analyzed FoMs or attempt mismatch")
    sources = decision["source_sha256"]
    _require("benchmark.log" in sources and all(
        record["files"][name]["sha256"] == digest for name, digest in sources.items()),
        "source output digest mismatch")
    proof = _decision_path(state, decision)
    _require(_json(proof.parent, proof.name) == decision,
             "archived measurement mismatch")
    # A compatibility rule can veto a saved decision, never create one.
    binding = record["resolved"]["measurement"]
    previous = None if "fom_context" in binding else _legacy_context(cer, record)
    if previous is not None:
        _fields(row, dict(binding, fom_context=previous))
    latest = state.parent / "results.latest.json"
    if latest.is_symlink() or latest.exists():
        target = latest.resolve(strict=True)
        _require(target.parent == state.parent / "results" and target.is_file(),
                 "foreign Ramble results file")
        rows = [r for r in strict_json(target.read_bytes())["experiments"] if r["name"] == row["name"]]
        _require(len(rows) == 1, "missing or ambiguous experiment in Ramble results")
        published_id = rows[0]["BPCE_MEASUREMENT"].get("attempt_id")
        if (isinstance(published_id, str) and re.fullmatch(r"[0-9a-f]{32}", published_id)
                and published_id != receipt["attempt_id"]):
            raise _Conflict(f"published attempt {published_id} differs from current attempt "
                            f"{receipt['attempt_id']}. Check the attempts and rerun "
                            "ramble workspace analyze -f json in this workspace.")
        checked = _checked_row(folder, rows[0], record)
        _require(identity(checked) == identity(expected["foms"])
                 and identity(rows[0]["BPCE_MEASUREMENT"]) == identity(decision),
                 "published FoMs or attempt mismatch")
        if previous is not None:
            _fields(rows[0], dict(binding, fom_context=previous))
        if "fom_context" not in binding:
            _check_contexts(row, rows[0])
    return decision


def _judge(check, *args):
    # A failed correspondence cannot promote a result, invalidate a correct
    # failure record or suppress independent Ramble results.
    try:
        return check(*args)
    except _Missing as error:
        return {"status": "UNVERIFIABLE", "reason": str(error)}
    except (FileNotFoundError, KeyError):
        return {"status": "UNVERIFIABLE", "reason": "missing measurement evidence"}
    except _Conflict as error:
        return {"status": "REJECTED", "reason": str(error)}
    except (ValueError, TypeError, IndexError, AttributeError, RecursionError, RuntimeError) as error:
        return {"status": "REJECTED", "reason": "inconsistent measurement evidence: " + type(error).__name__}
    except OSError:
        return {"status": "UNVERIFIABLE", "reason": "unavailable measurement evidence"}


def analyze(state, app):
    result = app.result
    result.keys["BPCE_MEASUREMENT"] = _judge(_analyze, state, app, result.to_dict())


def adoption(cer, record):
    if record.get("status") and record["status"] != "COMPLETED" and record.get("schema") != "legacy":
        return {"status": "REJECTED", "reason": "attempt did not complete"}
    return _judge(_readback, cer, record)
