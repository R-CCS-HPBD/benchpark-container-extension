# SPDX-License-Identifier: Apache-2.0
"""Read/export per-attempt CER. Never guess a missing run's actual conditions."""
import json
import os
from pathlib import Path
from .cer.validation import (decode_json as _decode_json, validate_record as _validate_record,
                             validate_final as _validate_final, verify_recorded_files)
from .util import ValidationError, atomic_json, json_bytes


def command_descriptor():
    from benchpark_integration.api import CommandDescriptor
    return CommandDescriptor(name="cer", api_version=2,
        help="Inspect recorded concrete container runs", setup_parser=setup_parser, handler=command)


def setup_parser(parser):
    sub = parser.add_subparsers(dest="cer_action", required=True)
    for verb in ("show", "validate"):
        p = sub.add_parser(verb); p.add_argument("record", type=Path)
    p = sub.add_parser("list"); p.add_argument("root", type=Path)
    p = sub.add_parser("diff"); p.add_argument("left", type=Path); p.add_argument("right", type=Path)
    p.add_argument("--require-same-effective-environment", action="store_true",
                   help="Require matching verified managed inputs and execution settings for two completed disposable runs")
    for verb in ("export", "write"):
        p = sub.add_parser(verb, help="Export an existing record; does not reconstruct unobserved runs")
        p.add_argument("record", type=Path); p.add_argument("--output", type=Path, required=True)


def load_record(path):
    path = Path(path)
    if path.is_dir():
        path = path / ("cer.json" if (path / "cer.json").is_file() else "started.json")
    text = path.read_text(encoding="utf-8")
    if path.suffix in (".yaml", ".yml"):
        # Preserve the original v1 fields. No promotion or v2 evidence claim.
        from .cer.legacy import read_legacy_yaml
        data, _ = read_legacy_yaml(text)
        return {"schema": "legacy", "record": data}
    return _validate_record(_decode_json(text))


def differences(left, right, path=""):
    if isinstance(left, dict) and isinstance(right, dict):
        result = []
        for key in sorted(set(left) | set(right)):
            if key not in left or key not in right:
                item = {"path": path + "/" + key, "left": left.get(key), "right": right.get(key)}
                if item["left"] is None and item["right"] is None:
                    item["missing"] = "left" if key not in left else "right"
                result.append(item)
            else:
                result += differences(left[key], right[key], path + "/" + key)
        return result
    return [] if json_bytes(left) == json_bytes(right) else [{"path": path, "left": left, "right": right}]


def _list_attempts(root):
    """A group owns containers, an attempt owns all of its application outputs."""
    def unreadable(error):
        raise error

    for base, dirs, files in os.walk(root, onerror=unreadable):
        dirs.sort()
        if "started.json" not in files and "started.json" not in dirs:
            continue
        # Use the same directory snapshot for selection, status and displayed path.
        final = "cer.json" in files or "cer.json" in dirs
        path = Path(base) / ("cer.json" if final else "started.json")
        try:
            if path.is_symlink():
                raise ValidationError("Symlink in CER path")
            if not path.is_file():
                raise ValidationError("Not a regular CER file")
            data = _decode_json(path.read_text(encoding="utf-8"))
            if (not final and isinstance(data, dict)
                    and data.get("kind") == "benchpark-execution-group"):
                if (type(data.get("schema_version")) is not int or data["schema_version"] != 1
                        or data.get("attempt_id") != path.parent.name or data.get("status") != "RUNNING"):
                    raise ValidationError("Invalid execution group start")
                dirs[:] = [d for d in dirs if d == "containers"]
                continue
            dirs.clear()
            record = _validate_record(data)
            if final == (record["status"] == "RUNNING"):
                raise ValidationError("CER status inconsistent with record path")
        except (OSError, ValueError, KeyError) as exc:
            raise ValidationError(f"{path}: {exc}") from exc
        yield {"path": str(path), "run_id": record["run_id"], "condition_id": record["condition_id"],
               "status": record["status"] if final else "INCOMPLETE"}


def command(args):
    try:
        action = args.cer_action
        if action == "list":
            result = list(_list_attempts(args.root))
        elif action == "diff":
            left, right = load_record(args.left), load_record(args.right)
            result = {"differences": differences(left, right), "equivalence": "not-classified"}
            if getattr(args, "require_same_effective_environment", False):
                from .disposable_inputs import require_completed_disposable, require_same_effective_environment
                for path, record in ((args.left, left), (args.right, right)):
                    require_completed_disposable(record)
                    _validate_final(path, record)
                result["managed_effective_environment_sha256"] = require_same_effective_environment(left, right)
        else:
            result = load_record(args.record)
            if action in ("export", "write"):
                atomic_json(args.output, result)
                result = {"exported": str(args.output), "source_unchanged": True}
            elif action == "validate":
                legacy = result.get("schema") == "legacy"
                checked, permission = _validate_final(args.record, result)
                from .measurement import adoption
                measurement = adoption(args.record, result)
                result = {"valid_record_structure": True, "scientific_equivalence": "not-assessed",
                          "measurement_adoption": measurement,
                          "legacy": legacy, "recorded_files_verified": checked,
                          "execution_status": result.get("status")}
                if permission is not None:
                    result["profiler_report_permission"] = permission
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return 0
    except (ValueError, OSError, KeyError) as e:
        import sys
        print("CER error: " + str(e), file=sys.stderr)
        return 2
