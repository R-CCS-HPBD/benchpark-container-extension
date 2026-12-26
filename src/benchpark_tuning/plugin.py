# SPDX-License-Identifier: Apache-2.0
"""Fixed Tune presets. No imports of Benchpark spec/repo/classes."""
from pathlib import Path
import hashlib
from decimal import Decimal, InvalidOperation
import math
from benchpark_integration.support.io import unique_yaml
from benchpark_integration.api import (PreparerDescriptor, PreparationResult, ExtensionError, plain)


def describe():
    return PreparerDescriptor(name="tune", api_version=2, prepare=prepare)


def _number(value, name):
    try:
        number = Decimal(str(value))
    except InvalidOperation as exc:
        raise ExtensionError("Tune requires a finite number: " + name) from exc
    if not number.is_finite():
        raise ExtensionError("Tune requires a finite number: " + name)
    return number


def _check_rule(name, value, rule):
    if not isinstance(rule, dict) or set(rule) - {"min", "max", "choices"}:
        raise ExtensionError("Invalid Tune rule: " + name)
    if type(value) not in (str, bool, int, float):
        raise ExtensionError("Fixed Tune presets require scalar values")
    if type(value) is float and not math.isfinite(value):
        raise ExtensionError("Tune requires a finite number: " + name)
    if "choices" in rule:
        choices = rule["choices"]
        if not isinstance(choices, list) or not choices:
            raise ExtensionError("Invalid Tune rule choices: " + name)
        if not any(value == x and isinstance(value, bool) == isinstance(x, bool) for x in choices):
            raise ExtensionError("Tune value outside choices: " + name)
    if "min" in rule and _number(value, name) < _number(rule["min"], name):
        raise ExtensionError("Tune value below range: " + name)
    if "max" in rule and _number(value, name) > _number(rule["max"], name):
        raise ExtensionError("Tune value above range: " + name)


def prepare(context):
    root = Path(context.source_root).resolve()
    path = (root / "tuning" / (context.selector + ".yaml")).resolve()
    if root not in path.parents:
        raise ExtensionError("Tune file escapes the experiment")
    if not path.is_file():
        raise ExtensionError("Tune preset missing: " + context.selector)
    body = path.read_bytes()
    data = unique_yaml(body, "Tune preset")
    if not isinstance(data, dict) or type(data.get("schema_version")) is not int or data["schema_version"] != 1:
        raise ExtensionError("Invalid Tune schema")
    if set(data) - {"schema_version", "overrides", "applies_to", "objective"}:
        raise ExtensionError("Initial implementation supports fixed Tune presets only")
    settings = plain(context.settings)
    if not isinstance(settings, dict) or not isinstance(settings.get("allowed", {}), dict):
        raise ExtensionError("Invalid Tune rule mapping")
    policy = settings.get("allowed", {})
    applicable = data.get("applies_to", {})
    if not isinstance(applicable, dict):
        raise ExtensionError("Invalid Tune applies_to mapping")
    for name, value in applicable.items():
        if name not in context.variants and name not in context.defaults:
            raise ExtensionError("Tune is not applicable: " + name)
        values = list(context.variants.get(name, (context.defaults.get(name),)))
        if [str(x) for x in values] != [str(value)]:
            raise ExtensionError("Tune is not applicable: " + name)
    overrides = data.get("overrides", {})
    if not isinstance(overrides, dict) or not overrides:
        raise ExtensionError("Tune needs nonempty overrides")
    for name, value in overrides.items():
        if name not in policy:
            raise ExtensionError("Tune may not change " + name)
        _check_rule(name, value, policy[name])
    return PreparationResult(overrides=overrides, provenance={
        "name": context.selector, "sha256": hashlib.sha256(body).hexdigest(),
        "source": "tuning/" + path.name, "overrides": overrides,
        "objective": data.get("objective", {})})
