# SPDX-License-Identifier: Apache-2.0
"""Optional setup publication through the existing Catalog implementation.

The runtime bundle only launches a separately frozen HOST helper. It neither
imports mutable installed Extension code nor brings YAML/pip into a container.
"""
from pathlib import Path
import sys

from .util import ValidationError, execution_environment, atomic_json, identity, safe_name, sha256, strict, strict_json


def freeze_publication(declaration):
    strict(declaration, ("catalog", "name", "release"), "image_publish",
                       ("catalog", "name", "release"))
    from .catalog.config import read_config
    from .catalog.manager import fixed_release
    for key in ("catalog", "name"):
        safe_name(declaration[key], "image_publish." + key)
    fixed_release(declaration["release"])
    config = read_config()
    alias = declaration["catalog"]
    if alias not in config["catalogs"]:
        raise ValidationError("image_publish needs a declared Catalog location in BPCE_CONFIG: " + alias)
    # The declared directory may be absent: only setup initializes it.
    settings = validate_publication(dict(declaration, root=config["catalogs"][alias]))
    root = Path(settings["root"])
    if root.is_symlink():
        raise ValidationError("Invalid publication root")
    return dict(settings, root=str(root.resolve()))


def validate_publication(value):
    strict(value, ("catalog", "root", "name", "release"), "frozen image_publish",
                  ("catalog", "root", "name", "release"))
    for key in ("catalog", "name", "release"):
        safe_name(value[key], "image_publish." + key)
    if value["release"].lower() in ("latest", "default", "none"):
        raise ValidationError("Fixed publication release required")
    root = value["root"]
    if (not isinstance(root, str) or not Path(root).is_absolute()
            or ".." in Path(root).parts or any(c in root for c in "\x00\r\n")):
        raise ValidationError("Publication root must be an absolute site path")
    return value


def publish(spec, resources, image, work, timeout):
    from .contracts import execution_tools
    from .image_build import run_logged
    if image.kind != "sif" or image.details.get("overlay"):
        raise ValidationError("Setup publication currently requires a plain SIF result")
    declaration = spec["image_publish"]
    helper = Path(resources) / "catalog_publish.pyz"
    if helper.is_symlink() or not helper.is_file() or spec["resources"].get(helper.name) != sha256(helper):
        raise ValidationError("Frozen Catalog host helper is missing/changed")
    payload = {"schema_version": 1, "publication": declaration,
               "source": image.reference, "sha256": image.details["sif_sha256"],
               "platform": spec["base"]["platform"], "accelerator": spec["runtime"]["gpu"],
               "runtime": spec["runtime"]["runtime"], "tools": execution_tools(spec)}
    request = Path(work) / "catalog-request.json"
    response = Path(work) / "catalog-response.json"
    atomic_json(request, payload)
    # A frozen host helper uses the already-required host PyYAML dependency.
    # No installed benchpark_container module is imported by that helper.
    env = execution_environment()
    env.pop("PYTHONPATH", None)
    env["PYTHONNOUSERSITE"] = "1"
    run_logged([spec["runtime"]["worker_python"], str(helper), str(request), str(response)],
               Path(work) / "catalog-publication.log", timeout, env)
    from .image_store import read_json, regular_path
    result = read_json(regular_path(work, response.name))
    return _published_base(payload, result), result


def _published_base(request, result):
    """Bind the helper response to the immutable release before publishing READY."""
    from .image_store import filesystem_sif, read_catalog_entry
    if (not isinstance(result, dict) or type(result.get("schema_version")) is not int
            or result["schema_version"] != 1 or result.get("status") not in ("REGISTERED", "ALREADY_REGISTERED")):
        raise ValidationError("Catalog response schema or status mismatch")
    if result.get("request_sha256") != identity(request):
        raise ValidationError("Catalog response request mismatch")
    pub = request["publication"]
    if result.get("name") != pub["name"] or result.get("release") != pub["release"]:
        raise ValidationError("Catalog response release mismatch")
    root = Path(pub["root"]).resolve(strict=True)
    try:
        entry = read_catalog_entry(root, pub["name"], pub["release"], result.get("catalog_id"))
        if (entry["schema_version"] != 1 or entry["entry_sha256"] != result.get("entry_sha256")
                or len(entry["artifacts"]) != 1):
            raise ValidationError("Unexpected published entry")
        artifact = entry["artifacts"][0]
        if (artifact["kind"] != "sif" or artifact["accelerator"] != request["accelerator"]
                or artifact["runtimes"] != [request["runtime"]]):
            raise ValidationError("Unexpected published artifact")
        expected = dict(filesystem_sif(root, artifact), accelerator=artifact["accelerator"],
                        logical_name=pub["name"], release=pub["release"])
    except (ValidationError, OSError, KeyError, TypeError) as error:
        raise ValidationError("Catalog response entry mismatch") from error
    if (result.get("base") != expected or expected["sif_sha256"] != request["sha256"]
            or expected["platform"] != request["platform"] or expected["tools"] != request["tools"]):
        raise ValidationError("Catalog response image mismatch")
    return expected


def host_main(argv=None):
    """Inside catalog_publish.pyz only; delegates all registration to Catalog."""
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 2:
        raise ValidationError("Expected publication request and response paths")
    source_file, response = map(Path, argv)
    if source_file.is_symlink() or not source_file.is_file() or response.is_symlink() or response.exists():
        raise ValidationError("Invalid publication request or occupied response")
    request = strict_json(source_file.read_bytes())
    strict(request, ("schema_version", "publication", "source", "sha256", "platform",
                     "accelerator", "runtime", "tools"), "publication request",
                    ("schema_version", "publication", "source", "sha256", "platform",
                     "accelerator", "runtime", "tools"))
    if type(request["schema_version"]) is not int or request["schema_version"] != 1:
        raise ValidationError("Unsupported publication request")
    pub = validate_publication(request["publication"])
    root = Path(pub["root"])
    if root.resolve() != root:
        raise ValidationError("Invalid publication root")
    if not isinstance(request["source"], str):
        raise ValidationError("Invalid publication source")
    source = Path(request["source"])
    if (not source.is_absolute() or source.is_symlink()
            or not source.is_file() or sha256(source) != request["sha256"]):
        raise ValidationError("Publication input is missing/changed")
    manifest = {"schema_version": 1, "name": pub["name"], "release": pub["release"],
                "artifacts": [{"kind": "sif", "uri": source.as_uri(), "sha256": request["sha256"],
                               "platform": request["platform"], "accelerator": request["accelerator"],
                               "runtimes": [request["runtime"]], "tools": request["tools"]}]}
    from .catalog.config import locked
    from .catalog.manager import Catalog, init_catalog, validate_manifest
    validate_manifest(manifest)
    root.parent.mkdir(parents=True, exist_ok=True)
    with locked(root.parent / (".bpce-catalog-init-" + identity(str(root)) + ".lock")):
        if not root.exists():
            init_catalog(root, pub["catalog"])
    catalog = Catalog(root)
    # Existing manager supplies locking, content retention, immutable release
    # validation, and atomic entry publication. No parallel Catalog is created.
    result = catalog.register(manifest)
    entry = result["entry"]
    base = dict(catalog.image(entry["artifacts"][0]), accelerator=request["accelerator"],
                logical_name=entry["name"], release=entry["release"])
    atomic_json(argv[1], {"schema_version": 1, "request_sha256": identity(request),
                         "status": result["status"], "catalog_id": entry["catalog_id"],
                         "name": entry["name"], "release": entry["release"],
                         "entry_sha256": entry["entry_sha256"], "base": base})
    return 0
