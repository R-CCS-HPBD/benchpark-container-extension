# SPDX-License-Identifier: Apache-2.0
"""Frozen resources and workspace preservation; independent of plugin policy."""
import os
from pathlib import Path
import shutil
from benchpark_integration.api import API_VERSION, ExtensionError, digest
from .frozen import verify_manifest
from .io import present, STATE_DIR, SNAPSHOT, file_hash, relative_path, contained, write_new_json
from .generation import contributions, validate_contributions

def publish_experiment(values, destdir, system_dir, upstream_root=None):
    values = contributions(values)
    if not values:
        return
    validate_contributions(values)
    dest = Path(destdir).resolve(strict=True)
    state = dest / STATE_DIR
    state.mkdir()
    files = []
    for r in (r for c in values for r in c.resources):
        path = contained(state / "resources", r.target)
        path.parent.mkdir(parents=True, exist_ok=True)
        if r.source:
            shutil.copyfile(r.source, path)
        else:
            path.write_text(r.text, encoding="utf-8")
        path.chmod(0o555 if r.executable else 0o444)
        if file_hash(path) != r.sha256:
            raise ExtensionError("Input changed while copying: " + r.target)
        files.append({"path": str(path.relative_to(state)), "sha256": r.sha256})
    for c in values:
        plan = state / "plans" / (c.owner + ".json")
        write_new_json(plan, c.payload)
        files.append({"path": str(plan.relative_to(state)), "sha256": file_hash(plan)})
    # Capture System-generated configuration at experiment creation.
    # Only immediate config files; never other experiments under the System.
    system_files = []
    system_root = Path(system_dir)
    candidates = [p for p in system_root.iterdir() if p.is_file()
                  and (p.suffix == ".yaml" or p.name == "execute_experiment.tpl")]
    candidates += sorted((system_root / "auxiliary_software_files").rglob("*.yaml"))
    for p in candidates:
        relative = p.relative_to(system_root)
        target = state / "system-config" / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(p, target)
        files.append({"path": str(target.relative_to(state)), "sha256": file_hash(target)})
        system_files.append(str(relative))
    # Freeze generated experiment YAML; setup must not discover newly added
    # files or re-read definitions after init. Files themselves are verified.
    for parent, dirs, names in os.walk(dest):
        dirs[:] = [d for d in dirs if not d.startswith(".")]
        for name in names:
            if name.startswith(".") or not name.endswith(".yaml"):
                continue
            p = Path(parent) / name
            target = state / "experiment-config" / p.relative_to(dest)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(p, target)
            files.append({"path": str(target.relative_to(state)), "sha256": file_hash(target)})
    candidates = [system_root / "execute_experiment.tpl", dest / "execute_experiment.tpl"]
    if upstream_root is not None:
        candidates.append(Path(upstream_root) / "common-resources/execute_experiment.tpl")
        common = Path(upstream_root) / "systems/common"
        if common.is_dir():
            for p in sorted(common.rglob("*.yaml")):
                target = state / "common-config" / p.relative_to(common)
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(p, target)
                files.append({"path": str(target.relative_to(state)), "sha256": file_hash(target)})
    for p in candidates:
        if p.is_file():
            target = state / "execution-template"
            shutil.copyfile(p, target)
            files.append({"path": str(target.relative_to(state)), "sha256": file_hash(target)})
            break
    manifest = {"schema_version": 3, "owners": [c.owner for c in values], "api_version": API_VERSION,
        "overwrite_policy": "fail", "files": files, "system_files": system_files,
        "modifier_repositories": list(dict.fromkeys(r for c in values for r in c.modifier_repositories)),
        "config_sha256": file_hash(dest / "ramble.yaml"),
        "payload_sha256": {c.owner: digest(c.payload) for c in values}}
    application_repositories = list(dict.fromkeys(r for c in values for r in c.application_repositories))
    if application_repositories:
        manifest["application_repositories"] = application_repositories
    write_new_json(state / "manifest.json", manifest)

def guard_workspace(source, output):
    """Must run before upstream setup deletes an existing workspace."""
    m = _stageable(verify_manifest(source))
    out = Path(output)
    existing = out / "workspace" / STATE_DIR
    if present(out) and (m or present(existing)):
        raise ExtensionError("Refusing to replace protected workspace: " + str(out))
    if m:
        src = Path(source).resolve()
        dst = out.resolve()
        if src == dst or src in dst.parents or dst in src.parents:
            raise ExtensionError("Source/workspace paths must not contain each other")
    return m

def _copy_frozen(src, dst, expected, *, preserve_mode=False):
    if src.is_symlink() or not src.is_file():
        raise ExtensionError("Fixed input changed while staging: " + str(src))
    dst.parent.mkdir(parents=True, exist_ok=True)
    if present(dst):
        if dst.is_symlink() or not dst.is_file() or file_hash(dst) != expected:
            raise ExtensionError("Workspace config collision: " + str(dst))
        return
    copy = shutil.copy2 if preserve_mode else shutil.copyfile
    copy(src, dst)
    if file_hash(dst) != expected:
        raise ExtensionError("Fixed input changed while staging: " + str(src))


def _fixed_config_tree(state, data, kind, target, include_fn):
    for item in data["files"]:
        path = Path(item["path"])
        if path.parts[0] == kind and include_fn(path.name):
            _copy_frozen(state / path, Path(target) / path.relative_to(kind), item["sha256"])


def _stageable(data):
    if data and data["schema_version"] < 3:
        raise ExtensionError("Old snapshot does not freeze all configuration inputs; initialize a new experiment")
    return data


def stage_workspace(source, configs, system_source, copier, include_fn, *, expected=None):
    """Public setup connection. Return False only for an unchanged native path."""
    data = _stageable(verify_manifest(source))
    if expected is not None and digest(expected) != digest(data):
        raise ExtensionError("Frozen experiment changed after workspace guard")
    if data is None:
        return False

    workspace = Path(configs).parent
    state = workspace / STATE_DIR
    state.mkdir()
    for item in data["files"]:
        name = item["path"]
        _copy_frozen(Path(source) / STATE_DIR / name, state / name, item["sha256"], preserve_mode=True)
    write_new_json(state / "manifest.json", data)
    for kind in ("system-config", "experiment-config"):
        _fixed_config_tree(state, data, kind, configs, include_fn)
    # Paths in this config are relative to the workspace, not installation sites.
    if data["modifier_repositories"]:
        import yaml
        p = Path(configs) / "modifier_repos.yaml"
        if p.exists():
            raise ExtensionError("Reserved workspace config filename: " + str(p))
        # Ramble's workspace modifier_repos setting replaces the default search
        # list, rather than extending it. Preserve the native Benchpark Core
        # repository (allocation, etc.) alongside Extension-owned modifiers.
        # Resolve through the *active* Core checkout, never an old source tree
        # or a site-specific absolute path baked into Extension/Apps.
        # Benchpark Core supplies base_paths during normal CLI execution.
        # Some independent Extension tests install an in-memory namespace stub
        # with a ModuleSpec but NO on-disk Core. ModuleSpec alone is not proof
        # that a real Core is active. Do not infer from __spec__ alone.
        import sys
        try:
            from benchpark import base_paths
        except ImportError as exc:
            core_module = sys.modules.get("benchpark")
            core_file = getattr(core_module, "__file__", None)
            core_origin = getattr(getattr(core_module, "__spec__", None), "origin", None)
            real_core = any(
                isinstance(value, str) and bool(value) and Path(value).is_file()
                for value in (core_file, core_origin)
            )
            if real_core:
                raise ExtensionError("Active Benchpark Core base paths unavailable") from exc
            # In-memory Core-less Extension fixture: there is no native
            # Modifier Repository to add; preserve the frozen Extension repo.
            native = None
        else:
            # In LLNL Benchpark, `from benchpark import base_paths` returns
            # the *module*. The root is on its `base_paths` object. Core-less
            # Extension unit fixtures can expose the object directly.
            core_paths = getattr(base_paths, "base_paths", base_paths)
            core_root = getattr(core_paths, "benchpark_root", None)
            if not isinstance(core_root, (str, Path)) or not str(core_root):
                raise ExtensionError("Active Benchpark Core root unavailable")
            native = (Path(core_root) / "modifiers").resolve()
            if not (native / "modifier_repo.yaml").is_file():
                raise ExtensionError("Native Benchpark modifier repository missing: " + str(native))
        frozen = [str(workspace / STATE_DIR / "resources" / relative_path(r))
                  for r in data["modifier_repositories"]]
        repos = list(dict.fromkeys(([str(native)] if native is not None else []) + frozen))
        p.write_text(yaml.safe_dump({"modifier_repos": repos}), encoding="utf-8")
    # Workspace-scoped application definitions take precedence over the live
    # registered repository. Existing experiments never reread updated app code.
    if data.get("application_repositories"):
        import yaml
        p = Path(configs) / "repos.yaml"
        config = yaml.safe_load(p.read_text()) if p.exists() else {}
        config = config or {}
        current = config.get("repos", [])
        if not isinstance(current, list):
            raise ExtensionError("Workspace application repos must be a list")
        frozen = [str(workspace / STATE_DIR / "resources" / relative_path(r))
                  for r in data["application_repositories"]]
        config["repos"] = list(dict.fromkeys(frozen + current))
        p.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    return True

def _template(state, data, target):
    for item in data["files"]:
        if item["path"] == "execution-template":
            _copy_frozen(state / item["path"], Path(target), item["sha256"])
            return
    raise ExtensionError("No execution template was frozen at init; cannot use a live site template")


def copy_template(source, target, experiment_source):
    data = _stageable(verify_manifest(experiment_source))
    if data is None:
        os.symlink(source, target)
        return
    _template(Path(experiment_source) / STATE_DIR, data, target)


class WorkspaceSession:
    """Preflight before deletion; stage later, when paths exist.

    Three calls are intentional. Replacing them by one late callback would lose
    the guard against deleting a previous result before the callback executes.
    """
    def __init__(self, source, output):
        self.source = Path(source)
        self.manifest = guard_workspace(source, output)
        self.state = self.source / STATE_DIR

    def _stage(self, configs, system_source, include):
        if not stage_workspace(self.source, configs, system_source, None, include, expected=self.manifest):
            return False
        self.state = Path(configs).parent / STATE_DIR
        return True

    def stage_inputs(self, configs, system_source, common_source, common_target,
                     template_target, include):
        """Handle the narrow filesystem-staging port, never bootstrap/setup.

        Existing stage/common/template methods remain for older Core seams.
        A selected session cannot silently fall back to live Native inputs.
        """
        if not self.manifest:
            raise ExtensionError("Selected staging requires a frozen manifest")
        if not self._stage(configs, system_source, include):
            raise ExtensionError("Frozen staging was not handled")
        self.common(common_source, common_target, None, include)
        self.template(None, template_target)

    def stage(self, configs, system_source, native_copy, include):
        if not self._stage(configs, system_source, include):
            native_copy(system_source, configs, include)
            native_copy(self.source, configs, include)

    def common(self, source, target, native_copy, include):
        if not self.manifest:
            native_copy(source, target, include)
        else:
            _fixed_config_tree(self.state, self.manifest, "common-config", target, include)

    def template(self, source, target):
        if self.manifest is None:
            copy_template(source, target, self.source)
        else:
            _template(self.state, self.manifest, target)
