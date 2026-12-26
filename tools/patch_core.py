#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Create/check/apply a *diff* against a local Benchpark checkout.

No whole-file overlay. Known structural anchors fail closed on unknown layouts.
List presentation hooks use AST validation so formatting is not a dependency.
The default writes a patch, never edits the checkout. --apply is explicit.
"""
import argparse
import ast
import difflib
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
API_FILES = tuple(str(p.relative_to(ROOT / "core/files/lib/benchpark"))
                  for p in sorted((ROOT / "core/files/lib/benchpark").rglob("*.py")))


REPOSITORY_CONFIG_TARGET = "lib/benchpark/config.py"
LEGACY_LOADER_SHA256 = 'da85bc922a9dcc7a8164127528528c7e95b44fedc07771df2fc09f71626dd598'
V12_LOADER_SHA256 = '78f4d18ee6e7e64a6cbafcd6a2497583654d95eeb451fff85b212f9f71724ef2'
PRE_MODIFIER_INDENT_LOADER_SHA256 = 'f77f2756f2b86ec972dd791f50bfdc455b2aef4bfe3f3a781d083ebb952c0a52'
PRE_MARKER_GUARD_LOADER_SHA256 = '42d388553609c4fd5de7db650ac5dbd2e7f56cc85889a616e2be3f72bc2f9caa'
PRE_LIST_PROVENANCE_LOADER_SHA256 = '0f66a519fa627acac9363fcbc1bc856639cc5f5b54b520602e7754e571eec1a6'
REPOSITORY_CLASS_BEFORE = 'class Repos(ConfigSection):\n    filename = "repos.yaml"\n    name = "repos"\n'
REPOSITORY_CLASS_AFTER = 'class Repos(ConfigSection):\n    filename = "repos.yaml"\n    name = "repos"\n\n    @classmethod\n    def try_load(cls, cfg_dir):\n        result = super().try_load(cfg_dir)\n        from benchpark import plugins\n        result.data = plugins.repository_config(result.data, str(result.path.parent))\n        return result\n'

# Historical replacements are retained ONLY for the explicit repository-only
# legacy upgrade path. Fresh additive patches use the before-AST for validation
# and retain the original function bodies (transform_list_module).
LIST_FUNCTION_REPLACEMENTS = (
    ('''def list_benchmarks(args):
    _print_helper("Benchmarks:" if not args.no_title else None, benchpark_benchmarks())
''', '''def list_benchmarks(args):
    collection = benchpark_benchmarks()
    if args.no_title:
        _print_helper(None, collection)
        return
    native_benchmarks = benchpark_benchmarks(native_only=True)
    native, groups = plugins.repository_list_groups("benchmarks", collection, native_benchmarks)
    _print_helper("Benchmarks:", native)
    for label, items in groups:
        _print_helper(label + " Benchmarks:", items)
'''),
    ('''def list_experiments(args):
    _print_helper(
        (
            ["Experiments - ", "BENCHMARK@.+", "PROGRAMMING_MODEL@.+", "SCALING"]
            if not args.no_title
            else None
        ),
        benchpark_experiments(),
        filter=args.experiment,
    )
''', '''def list_experiments(args):
    collection = benchpark_experiments()
    if args.no_title:
        _print_helper(None, collection, filter=args.experiment)
        return
    native_benchmarks = benchpark_benchmarks(native_only=True)
    native, groups = plugins.repository_list_groups("experiments", collection, native_benchmarks)
    _print_helper(
        ["Experiments - ", "BENCHMARK@.+", "PROGRAMMING_MODEL@.+", "SCALING"],
        native,
        filter=args.experiment,
    )
    for label, items in groups:
        _print_helper(label + " Experiments:", items, filter=args.experiment)
'''),
)


def replace(text, old, new, count=1):
    if text.count(old) != count:
        raise ValueError("Unsupported upstream layout: expected %d occurrence(s) of %r, got %d" %
                         (count, old[:110], text.count(old)))
    return text.replace(old, new)


def read_text_verbatim(path):
    """Preserve source line endings for hashes, review diffs, and round trips."""
    with Path(path).open(encoding="utf-8", newline="") as stream:
        return stream.read()


def transform_list_module(text):
    """Append provider sections after native presentation, never replace it."""
    name = "lib/benchpark/cmd/list.py"
    tree = ast.parse(text, filename=name)
    imports = [n for n in tree.body if isinstance(n, ast.ImportFrom)
               and n.module == "benchpark.accounting" and n.level == 0]
    if len(imports) != 1:
        raise ValueError("Unsupported upstream layout: " + name + ": accounting import")
    imported = {a.name for a in imports[0].names if a.asname in (None, a.name)}
    if not {"benchpark_benchmarks", "benchpark_experiments"} <= imported:
        raise ValueError("Unsupported upstream layout: " + name + ": accounting aliases")
    for n in tree.body:
        if isinstance(n, (ast.Import, ast.ImportFrom)):
            names = {a.asname or (a.name if isinstance(n, ast.ImportFrom)
                                  else a.name.split('.')[0]) for a in n.names}
            if 'plugins' in names:
                raise ValueError("Unsupported upstream layout: " + name + ": plugins already bound")
        if isinstance(n, (ast.Assign, ast.AnnAssign)) and any(
                isinstance(child, ast.Name) and child.id == 'plugins'
                for child in ast.walk(n)):
            raise ValueError("Unsupported upstream layout: " + name + ": plugins already bound")
        if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name in ('plugins', '_print_repository_additions'):
            raise ValueError("Unsupported upstream layout: " + name + ": reserved helper")
    helpers = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == '_print_helper']
    if len(helpers) != 1:
        raise ValueError("Unsupported upstream layout: " + name + ": _print_helper")
    newline = '\r\n' if '\r\n' in text and '\n' not in text.replace('\r\n', '') else '\n'
    edits = []
    # Native semantics are checked before any edit. The original calls, titles,
    # filters and signatures are retained; no native_only argument is added.
    for before, _ in LIST_FUNCTION_REPLACEMENTS:
        expected = ast.parse(before).body[0]
        found = [n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
                 and n.name == expected.name]
        if len(found) != 1 or ast.dump(found[0], include_attributes=False) != ast.dump(expected, include_attributes=False):
            raise ValueError("Unsupported upstream layout: " + name + ": " + expected.name)
        kind = 'benchmarks' if expected.name == 'list_benchmarks' else 'experiments'
        edits.append((found[0].end_lineno, '    if plugins.entries("benchpark.repositories.v1"):\n'
                      '        _print_repository_additions("' + kind + '", args)\n'))
    # These functions stay untouched except for a final additional section.
    for kind in ('systems', 'modifiers'):
        found = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'list_' + kind]
        if len(found) != 1 or found[0].decorator_list or len(found[0].args.args) != 1:
            raise ValueError("Unsupported upstream layout: " + name + ": list_" + kind)
        if any(isinstance(n, (ast.Return, ast.Yield, ast.YieldFrom)) for n in ast.walk(found[0])):
            raise ValueError("Unsupported upstream layout: " + name + ": list_" + kind + " terminates early")
        if not isinstance(found[0].body[-1], ast.Expr):
            raise ValueError("Unsupported upstream layout: " + name + ": list_" + kind + " presentation")
        edits.append((found[0].end_lineno, '    if plugins.entries("benchpark.repositories.v1"):\n'
                      '        _print_repository_additions("' + kind + '", args)\n'))
    edits.append((imports[0].end_lineno, 'from benchpark import plugins\nfrom benchpark.accounting import _repository_accounting\n'))
    lines = text.splitlines(keepends=True)
    for at, code in sorted(edits, reverse=True):
        lines[at:at] = [code.replace('\n', newline)]
    helper = '\n\ndef _print_repository_additions(kind, args):\n    # Native presentation above has already completed unchanged.\n    groups = _repository_accounting(kind, programming_model=getattr(args, "programming_model", None))\n    for label, items in groups:\n        if kind == "modifiers" and getattr(args, "hide_benchmarks", False):\n            items = [item for item in items if not item.startswith("\\t")]\n        if items:\n            title = None if args.no_title else label + " " + kind.capitalize() + ":"\n            _print_helper(title, items, filter=args.experiment if kind == "experiments" else None)\n'
    result = ''.join(lines) + helper.replace('\n', newline)
    ast.parse(result, filename=name)
    return result


# Recorded AST signatures for the upstream `repo.yaml` discovery implementation
# at LLNL/benchpark ec268c0d7c882bc8235974649242f3094f2b3370.  Whitespace
# differences do not affect the checks, but unknown changes to the meaning of
# these functions must be reviewed rather than silently replaced.
NAMESPACED_ACCOUNTING_SIGNATURES = {
    "_experiment_definitions": "43cd55484cc5a0709e973b58d7c80f912f6320c6c625e64e8fdc3c91cb08ba9b",
    "benchpark_benchmarks": "eff3e5d8279e6a1b02708dd897c8adcde181b36f6151f48ffd863a311d3a85ad",
    "benchpark_systems": "3ade2e9232f89f666243f7f5b115aff26b798247a337fbeff837a36be1b9840e",
}



def _stable_namespaced_ast_dump(node):
    """Python 3.13-style AST dump independent of the host Python version.

    Preserve the existing pinned structural signatures. A different
    upstream function body must still be rejected.
    """
    if isinstance(node, ast.AST):
        fields = []
        for name, value in ast.iter_fields(node):
            if isinstance(value, list) and not value:
                continue
            if value is None and not (
                isinstance(node, ast.Constant) and name == "value"
            ):
                continue
            fields.append(
                f"{name}={_stable_namespaced_ast_dump(value)}"
            )
        return f"{type(node).__name__}({', '.join(fields)})"
    if isinstance(node, list):
        return "[" + ", ".join(
            _stable_namespaced_ast_dump(item) for item in node
        ) + "]"
    return repr(node)


def transform_namespaced_accounting(text):
    """Retain all native accounting functions and add one separate provider port."""
    tree = ast.parse(text, filename="lib/benchpark/accounting.py")
    for name, expected in NAMESPACED_ACCOUNTING_SIGNATURES.items():
        matches = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name]
        if len(matches) != 1 or hashlib.sha256(_stable_namespaced_ast_dump(matches[0]).encode()).hexdigest() != expected:
            raise ValueError("Unknown upstream accounting semantics: " + name)
    return transform_accounting(text)


def transform_accounting(text):
    """Native accounting bodies/signatures are unchanged, including legacy ones.

    Additional records are a separate API, used only by the appended CLI
    sections. Two read-only callbacks keep SystemSpec ownership inside Core.
    """
    tree = ast.parse(text)
    required = {'benchpark_benchmarks', 'benchpark_experiments', 'benchpark_systems', 'benchpark_modifiers'}
    found = [n.name for n in tree.body if isinstance(n, ast.FunctionDef)]
    if any(found.count(name) != 1 for name in required) or '_repository_accounting' in found:
        raise ValueError("Unsupported upstream accounting functions")
    if 'from benchpark.base_paths import base_paths' not in text:
        raise ValueError("Unsupported upstream accounting base_paths")
    namespaced = 'def _experiment_definitions():' in text
    addition = '\n\ndef _repository_accounting(kind, programming_model=None):\n    from benchpark import plugins\n    if not plugins.entries("benchpark.repositories.v1"):\n        return []\n\n    def system_variants(name):\n        from benchpark.spec import SystemSpec\n        groups = list(SystemSpec(name).system_class.variants.values())\n        variants = groups[0] if groups else {}\n        return {key: list(variants[key].values) for key in ("cluster", "instance_type") if key in variants}\n\n    def system_models(spec):\n        from benchpark.spec import SystemSpec\n        return [model.name for model in SystemSpec(spec).concretize().system.programming_models]\n\n    return plugins.repository_accounting(\n        kind, str(base_paths.benchpark_root),\n        native_benchmarks=benchpark_benchmarks(),\n        native_experiments=benchpark_experiments() if kind == "experiments" else [],\n        native_modifiers=benchpark_modifiers() if kind == "modifiers" else [],\n        exp_dict=EXP_DICT, programming_model=programming_model,\n        namespaced=__NAMESPACED__, system_variants=system_variants, system_models=system_models,\n    )\n'
    result = text + addition.replace('__NAMESPACED__', str(namespaced))
    ast.parse(result)
    return result


def transform_setup_with_environment(text):
    '''Two narrow staging boundaries around upstream's --environment code.

    The original --environment block remains in-place and unmodified.  Only
    symlinking the configurations and the execute_experiment template are
    delegated to selected providers.  The provider's existing stage_inputs()
    stages both, so the second selected helper intentionally does nothing.
    '''
    filename = 'lib/benchpark/cmd/setup.py'
    if 'def _stage_workspace_inputs(' in text or 'def _stage_workspace_template(' in text:
        raise ValueError('Existing staging helper; inspect before patching')
    begin = '    symlink_tree(configs_src_dir, ramble_configs_dir, include_fn)\n'
    between = '    # If using --environment, configure ramble to use the external spack environment\n'
    template = '    template_name = "execute_experiment.tpl"\n'
    end = '    initializer_script = experiments_root / "setup.sh"\n'
    for label, anchor in [('begin', begin), ('environment', between),
                          ('template', template), ('end', end)]:
        if text.count(anchor) != 1:
            raise ValueError('Unsupported upstream staging boundaries: ' + label)
    p1, p2, p3, p4 = (text.index(anchor) for anchor in (begin, between, template, end))
    if not p1 < p2 < p3 < p4:
        raise ValueError('Unsupported upstream staging order')
    conf, env, templ = text[p1:p2], text[p2:p3], text[p3:p4]
    expected_conf = '''    symlink_tree(configs_src_dir, ramble_configs_dir, include_fn)
    symlink_tree(experiment_src_dir, ramble_configs_dir, include_fn)
    symlink_tree(
        source_dir / "systems" / "common",
        ramble_spack_experiment_configs_dir,
        include_fn,
    )

'''
    expected_templ = '''    template_name = "execute_experiment.tpl"
    experiment_template_options = [
        configs_src_dir / template_name,
        experiment_src_dir / template_name,
        source_dir / "common-resources" / template_name,
    ]
    for choice_template in experiment_template_options:
        if os.path.exists(choice_template):
            break
    os.symlink(
        choice_template,
        ramble_configs_dir / "execute_experiment.tpl",
    )

'''
    def body_ast(value):
        return ast.dump(ast.parse('def f():\n' + value), include_attributes=False)
    if body_ast(conf) != body_ast(expected_conf):
        raise ValueError('Unsupported upstream staging semantics: configuration')
    if body_ast(templ) != body_ast(expected_templ):
        raise ValueError('Unsupported upstream staging semantics: template')
    # Keep the entire built-in external Spack environment behavior where it
    # originally ran. Reject unexpected code in the interstitial gap.
    actual_env = ast.parse('def f():\n' + env).body[0].body
    if len(actual_env) != 1 or not isinstance(actual_env[0], ast.If):
        raise ValueError('Unsupported upstream --environment control flow')
    expected_test = ast.parse('"spack" in pkg_manager and args.environment', mode='eval').body
    if ast.dump(actual_env[0].test, include_attributes=False) != ast.dump(expected_test, include_attributes=False):
        raise ValueError('Unsupported upstream --environment condition')

    conf_call = '''    _stage_workspace_inputs(
        extension_workspace, configs_src_dir, experiment_src_dir,
        ramble_configs_dir, source_dir, ramble_spack_experiment_configs_dir, include_fn)

'''
    templ_call = '''    _stage_workspace_template(
        extension_workspace, configs_src_dir, experiment_src_dir,
        ramble_configs_dir, source_dir)

'''
    config_helper = '''def _stage_workspace_inputs(extension_workspace, configs_src_dir, experiment_src_dir,
                            ramble_configs_dir, source_dir,
                            ramble_spack_experiment_configs_dir, include_fn):
    if extension_workspace is not None:
        extension_workspace.stage_inputs(
            ramble_configs_dir, configs_src_dir,
            source_dir / "systems" / "common",
            ramble_spack_experiment_configs_dir,
            ramble_configs_dir / "execute_experiment.tpl", include_fn)
        return
'''
    template_helper = '''def _stage_workspace_template(extension_workspace, configs_src_dir,
                              experiment_src_dir, ramble_configs_dir, source_dir):
    if extension_workspace is not None:
        # stage_inputs() already staged the selected template snapshot.
        return
'''
    # The upper-case --environment block is *untouched*, not duplicated and
    # not moved inside either helper.
    text = text[:p1] + conf_call + env + templ_call + text[p4:]
    text += '\n\n' + config_helper + conf + '\n' + template_helper + templ
    text = replace(text, '    workspace_dir = pathlib.Path(experiments_root) / experiment_id\n',
        '''    workspace_dir = pathlib.Path(experiments_root) / experiment_id
    # Preflight before any native deletion; selected missing providers fail closed.
    from benchpark import plugins
    extension_workspace = plugins.invoke("workspace",
        plugins.owners_at(experiment_src_dir, workspace_dir / "workspace"),
        source=str(experiment_src_dir), output=str(workspace_dir))
''')
    if '{spack_env_cmd}' in text and '    spack_env_cmd = ""\n' not in text:
        # Some older upstreams referenced this variable without initializing
        # it for non-Spack managers. This selected-only definition is required
        # for container mode; never change the pre-existing native path.
        text = replace(text, '    pkg_str = ""\n',
            '    pkg_str = ""\n'
            '    if extension_workspace is not None:\n'
            '        spack_env_cmd = ""\n')
    ast.parse(text, filename=filename)
    return text


def transform_setup(text):
    """Extract only staging, prepend a positive guard, retain common setup.

    This is the sole relocation exception to an insertion-only patch. Native
    filesystem statements are moved verbatim into a helper, not rewritten.
    No whole-command early return, monkey patch or second setup engine.
    """
    filename = 'lib/benchpark/cmd/setup.py'
    if '    # If using --environment, configure ramble' in text:
        return transform_setup_with_environment(text)
    if 'def _stage_workspace_inputs(' in text:
        raise ValueError('Existing staging helper; inspect before patching')
    begin = '    symlink_tree(configs_src_dir, ramble_configs_dir, include_fn)\n'
    end = '    initializer_script = experiments_root / "setup.sh"\n'
    if text.count(begin) != 1 or text.count(end) != 1:
        raise ValueError('Unsupported upstream layout: ' + filename + ': staging boundaries')
    start, stop = text.index(begin), text.index(end)
    if stop <= start:
        raise ValueError('Unsupported upstream staging order')
    block = text[start:stop]
    expected = '''    symlink_tree(configs_src_dir, ramble_configs_dir, include_fn)
    symlink_tree(experiment_src_dir, ramble_configs_dir, include_fn)
    symlink_tree(
        source_dir / "systems" / "common",
        ramble_spack_experiment_configs_dir,
        include_fn,
    )

    template_name = "execute_experiment.tpl"
    experiment_template_options = [
        configs_src_dir / template_name,
        experiment_src_dir / template_name,
        source_dir / "common-resources" / template_name,
    ]
    for choice_template in experiment_template_options:
        if os.path.exists(choice_template):
            break
    os.symlink(
        choice_template,
        ramble_configs_dir / "execute_experiment.tpl",
    )

'''
    def body_ast(code):
        return ast.dump(ast.parse('def staging():\n' + code), include_attributes=False)
    if body_ast(block) != body_ast(expected):
        raise ValueError('Unsupported upstream staging semantics; refusing relocation')
    # Preserve exact native indentation in the extracted helper.
    signature = '''def _stage_workspace_inputs(extension_workspace, configs_src_dir, experiment_src_dir,
                            ramble_configs_dir, source_dir,
                            ramble_spack_experiment_configs_dir, include_fn):
    if extension_workspace is not None:
        extension_workspace.stage_inputs(
            ramble_configs_dir, configs_src_dir,
            source_dir / "systems" / "common",
            ramble_spack_experiment_configs_dir,
            ramble_configs_dir / "execute_experiment.tpl", include_fn)
        return
'''
    call = '''    _stage_workspace_inputs(
        extension_workspace, configs_src_dir, experiment_src_dir,
        ramble_configs_dir, source_dir, ramble_spack_experiment_configs_dir, include_fn)

'''
    text = text[:start] + call + text[stop:]
    text += '\n\n' + signature + block
    text = replace(text, '    workspace_dir = pathlib.Path(experiments_root) / experiment_id\n',
        '''    workspace_dir = pathlib.Path(experiments_root) / experiment_id
    # Preflight before any native deletion; selected missing providers fail closed.
    from benchpark import plugins
    extension_workspace = plugins.invoke("workspace",
        plugins.owners_at(experiment_src_dir, workspace_dir / "workspace"),
        source=str(experiment_src_dir), output=str(workspace_dir))
''')
    # Do not fix unrelated Native package-manager behavior implicitly.
    if '{spack_env_cmd}' in text and '    spack_env_cmd = ""\n' not in text:
        # Some older upstreams referenced this variable without initializing
        # it for non-Spack managers. This selected-only definition is required
        # for container mode; never change the pre-existing native path.
        text = replace(text, '    pkg_str = ""\n',
            '    pkg_str = ""\n'
            '    if extension_workspace is not None:\n'
            '        spack_env_cmd = ""\n')
    ast.parse(text, filename=filename)
    return text


def transform(name, text):
    if "bpce:" in text or "benchpark.plugins" in text:
        raise ValueError("Core already patched; use a clean checkout: " + name)
    if name == REPOSITORY_CONFIG_TARGET:
        text = replace(text, REPOSITORY_CLASS_BEFORE, REPOSITORY_CLASS_AFTER)
    elif name == "lib/benchpark/accounting.py" and "def _experiment_definitions():" in text:
        text = transform_namespaced_accounting(text)
    elif name == "lib/benchpark/accounting.py":
        text = transform_accounting(text)
    elif name == "lib/benchpark/cmd/list.py":
        text = transform_list_module(text)
    elif name == "lib/benchpark/spec.py":
        text = replace(text, "        self._variants = other.variants\n",
            "        self._variants = other.variants\n"
            "        # Generic plugin metadata is data, not an external class.\n"
            "        if hasattr(other, 'plugin_state'):\n"
            "            import copy\n"
            "            self.plugin_state = copy.deepcopy(other.plugin_state)\n"
            "        if hasattr(other, 'repository_selection'):\n"
            "            import copy\n"
            "            self.repository_selection = copy.deepcopy(\n"
            "                other.repository_selection\n"
            "            )\n")
        old_getter = """    @property
    def experiment_class(self):
        return repo_path.get_obj_class(self.name)

"""
        namespaced_getter = """    @property
    def experiment_class(self):
        return repo_path.get_obj_class(self.fullname)

"""
        # Recognize a canonical property belonging directly to
        # ExperimentSpec. Reject unknown semantic changes.
        classes = [
            node for node in ast.parse(text).body
            if isinstance(node, ast.ClassDef)
            and node.name == "ExperimentSpec"
        ]
        if len(classes) != 1:
            raise ValueError(
                "Unknown ExperimentSpec class lookup; refusing Core patch"
            )

        getters = [
            node for node in classes[0].body
            if isinstance(node, ast.FunctionDef)
            and node.name == "experiment_class"
        ]
        if len(getters) != 1:
            raise ValueError(
                "Unknown ExperimentSpec class lookup; refusing Core patch"
            )

        method = getters[0]
        if (
            len(method.decorator_list) != 1
            or not isinstance(method.decorator_list[0], ast.Name)
            or method.decorator_list[0].id != "property"
            or len(method.body) != 1
            or not isinstance(method.body[0], ast.Return)
        ):
            raise ValueError(
                "Unknown ExperimentSpec class lookup; refusing Core patch"
            )

        expression = ast.unparse(method.body[0].value)
        if expression not in (
            "repo_path.get_obj_class(self.name)",
            "repo_path.get_obj_class(self.fullname)",
        ):
            raise ValueError(
                "Unknown ExperimentSpec class lookup; refusing Core patch"
            )

        if old_getter in text and namespaced_getter not in text:
            getter = old_getter
        elif namespaced_getter in text and old_getter not in text:
            getter = namespaced_getter
        else:
            raise ValueError("Unknown ExperimentSpec class lookup; refusing Core patch")
        # Preserve the original repo_path.get_obj_class() line for Native.
        # Only explicitly selected repositories use the extra lookup branch.
        source_filename = (
            'repo_path.repo_for_obj(self.fullname).filename_for_object_name(self.name)'
            if getter == namespaced_getter
            else 'repo_path.filename_for_object_name(self.name)'
        )
        guard = '''        selection = getattr(self, "repository_selection", None)
        if selection is not None:
            import benchpark.repo
            from benchpark.repo import ObjectTypes
            lookup_name = self.fullname if hasattr(self, "fullname") else self.name
            with benchpark.repo.override_ramble_hardcoded_globals():
                with benchpark.repo.use_repositories(
                        selection["repository"],
                        object_type=ObjectTypes.experiments) as selected_repo:
                    return selected_repo.get_obj_class(lookup_name)
'''
        property_block = '''    @property
    def experiment_source_root(self):
        selection = getattr(self, "repository_selection", None)
        if selection is not None:
            return selection["object_dir"]
        return str(
            pathlib.Path(
                __SOURCE_FILENAME__
            ).resolve().parent
        )

'''.replace('__SOURCE_FILENAME__', source_filename)
        original_method_line = '    def experiment_class(self):\n'
        getter_with_guard = getter.replace(original_method_line, original_method_line + guard)
        text = replace(text, getter, getter_with_guard + property_block)
        # Policy belongs to the installed broker. These two narrow callbacks
        # expose only schema data and the existing native constructor.
        ports = r'''    def _plugin_definition(self, selection, optional=False):
        if selection is None and optional:
            if self.name not in {n.rsplit(".", 1)[-1] for n in repo_path.all_object_names()}:
                return None
        request = ExperimentSpec(self)
        if selection is not None:
            request.repository_selection = selection
        cls = request.object_class
        return {
            "native_names": sorted({n for group in cls.variants.values() for n in group}),
            "defaults": {n: v.default for when, group in cls.variants.items()
                         if not when.variants for n, v in group.items()},
            "settings": getattr(cls, "extension_request_settings", {}),
            "declared_features": list(getattr(cls, "extension_defaults", {})),
            "source_root": request.experiment_source_root,
        }

    def _plugin_concrete(self, native, extra, state, selection):
        import copy
        request = ExperimentSpec(self)
        if selection is not None:
            request.repository_selection = copy.deepcopy(selection)
        request.variants = VariantMap()
        for name, values in native.items():
            request.variants[name] = values
        result = ConcreteExperimentSpec(request)
        combined = VariantMap(result.variants)
        for name, values in extra.items():
            combined[name] = values
        result._variants = ConcreteVariantMap(combined)
        result.plugin_state = copy.deepcopy(state)
        return result

'''
        # Attach methods after the unchanged property/getter, never relocate
        # any native method. No live Core object is passed as context data.
        text = replace(text, property_block, property_block + ports)
        text = replace(text, "        return ConcreteExperimentSpec(self)\n", '''        if self.name:
            from benchpark import plugins
            result = plugins.concretize_request(
                name=self.name, namespace=self.namespace,
                variants=dict(self.variants.items()),
                definition=self._plugin_definition, build=self._plugin_concrete)
            if result is not None:
                return result
        return ConcreteExperimentSpec(self)
''')
    elif name == "lib/benchpark/cmd/system.py":
        text = replace(text, "        system.write_system_dict(destdir)\n",
            "        system.write_system_dict(destdir)\n"
            "        from benchpark import plugins\n"
            "        settings = getattr(system, 'extension_settings', {})\n"
            "        plugins.invoke('system_saved', set(settings) & plugins.available(), settings=settings, dest=destdir)\n")
    elif name == "lib/benchpark/cmd/experiment.py":
        text = replace(text, "    experiment.system_spec = system_spec\n", '''    experiment.system_spec = system_spec
    from benchpark import plugins
    from pathlib import Path
    plugin_state = getattr(experiment_spec, "plugin_state", {})
    owners = plugin_state.get("extension_selection", ())
    if owners:
        settings = (experiment.get_extension_settings() if hasattr(experiment, "get_extension_settings")
                    else getattr(experiment, "extension_settings", {}))
        experiment.extension_contributions = plugins.invoke("experiment_resolve", owners,
            name=experiment_spec.name, variants=dict(experiment_spec.variants.items()), state=plugin_state,
            settings=settings, system_dir=args.system,
            source_root=experiment_spec.experiment_source_root)
''')
        text = replace(text, '        experiment.write_ramble_dict(f"{destdir}/ramble.yaml")\n', '''        experiment.write_ramble_dict(f"{destdir}/ramble.yaml")
        from benchpark.paths import paths
        plugins.invoke("experiment_saved", owners, dest=destdir, system_dir=args.system,
            upstream_root=str(paths.benchpark_root), values=getattr(experiment, "extension_contributions", ()))
''')
    elif name == "lib/benchpark/experiment.py":
        if re.search(r'values=.*["\']container["\']', text) or '_ramble_pm' in text:
            raise ValueError("Legacy Container edits found; use a clean upstream worktree")
        # Selected exclusive software provider skips the original native software
        # calculation. Original compute_package_section_wrapper remains below.
        text = replace(text,
            "    def compute_package_section_wrapper(self):\n", '''    def compute_package_section_wrapper(self):
        values = getattr(self, "extension_contributions", ())
        if values:
            from benchpark import plugins
            section = plugins.invoke("software_section", [v.owner for v in values],
                values=values, helpers=tuple(h.compute_package_section for h in self.helpers))
            if section is not None:
                return section
''')
        # Keep the native Ramble dict construction, software expression and
        # return statement verbatim, inserting only selected hooks.
        text = replace(text, "    def compute_ramble_dict(self):\n", '''    def compute_ramble_dict(self):
        values = getattr(self, "extension_contributions", ())
        generation = None
        if values:
            from benchpark import plugins
            generation = plugins.invoke("generation", [v.owner for v in values], values=values)
''')
        text = replace(text, "        return ramble_dict\n", '''        if generation is not None:
            return generation.finish(ramble_dict)
        return ramble_dict
''')
    elif name == "lib/benchpark/cmd/setup.py":
        # Preserve the upstream EOF newline convention.
        trailing = text[len(text.rstrip("\n")):]
        text = transform_setup(text).rstrip("\n") + trailing
    elif name == "lib/main.py":
        if "import benchpark.cmd.cer" in text:
            raise ValueError("Existing CER CLI found; use a clean checkout")
        text = replace(text, '    print(helpstr)\n',
            '    print(helpstr)\n'
            '    from benchpark.plugins import print_extension_help\n'
            '    print_extension_help()\n')
        text = replace(text, "    init_commands(subparsers, actions)\n",
            "    init_commands(subparsers, actions)\n"
            "    from benchpark.plugins import register_commands\n"
            "    register_commands(subparsers, actions, sys.argv[1:])\n")
    else:
        raise ValueError("Unknown patch target: " + name)
    ast.parse(text, filename=name)
    return text

TARGETS = ["lib/main.py", "lib/benchpark/spec.py", "lib/benchpark/experiment.py",
           "lib/benchpark/cmd/system.py", "lib/benchpark/cmd/experiment.py",
           "lib/benchpark/cmd/setup.py", "lib/benchpark/cmd/list.py",
           REPOSITORY_CONFIG_TARGET, "lib/benchpark/accounting.py"]


def make_patch(checkout):
    checkout = Path(checkout).resolve()
    records, parts = [], []
    for rel in TARGETS:
        p = checkout / rel
        if p.is_symlink():
            raise ValueError("Refusing symlinked Core file: " + rel)
        old = read_text_verbatim(p)
        new = transform(rel, old)
        from audit_additive_patch import audit_pair
        audit_pair(rel, old, new)
        records.append({"path": rel, "old_sha256": hashlib.sha256(old.encode()).hexdigest(),
                        "new_sha256": hashlib.sha256(new.encode()).hexdigest()})
        parts.extend(difflib.unified_diff(old.splitlines(True), new.splitlines(True),
                                         fromfile="a/" + rel, tofile="b/" + rel))
    for filename in API_FILES:
        rel = "lib/benchpark/" + filename
        if (checkout / rel).exists() or (checkout / rel).is_symlink():
            raise ValueError("New Core filename already exists: " + rel)
        new = (ROOT / "core/files" / rel).read_text(encoding="utf-8")
        parts.extend(difflib.unified_diff([], new.splitlines(True),
                                         fromfile="/dev/null", tofile="b/" + rel))
        records.append({"path": rel, "old_sha256": None,
                        "new_sha256": hashlib.sha256(new.encode()).hexdigest()})
    return "".join(parts), records


def transform_legacy_list_module(text):
    """Historical repository-only upgrade; not an additive-seam migration."""
    # First use the structural validator shared by the new transform.
    transform_list_module(text)
    tree = ast.parse(text)
    edits = []
    lines = text.splitlines(keepends=True)
    for before, replacement in LIST_FUNCTION_REPLACEMENTS:
        name = ast.parse(before).body[0].name
        node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name)
        edits.append((node.lineno - 1, node.end_lineno, replacement))
    imports = [n for n in tree.body if isinstance(n, ast.ImportFrom) and n.module == 'benchpark.accounting']
    newline = "\r\n" if "\r\n" in text else "\n"
    edits.append((imports[0].end_lineno, imports[0].end_lineno, 'from benchpark import plugins\n'))
    for start, end, code in sorted(edits, reverse=True):
        lines[start:end] = [code.replace("\n", newline)]
    return ''.join(lines)


def make_repository_upgrade_patch(checkout):
    """Extend a known old generic seam without resetting native/site files."""
    checkout = Path(checkout).resolve()
    loader = checkout / "lib/benchpark/plugins.py"
    config = checkout / REPOSITORY_CONFIG_TARGET
    accounting = checkout / "lib/benchpark/accounting.py"
    list_module = checkout / "lib/benchpark/cmd/list.py"
    expected_loader = (ROOT / "core/files/lib/benchpark/plugins.py").read_text(encoding="utf-8")
    for path in (loader, config, accounting, list_module):
        if path.is_symlink():
            raise ValueError("Refusing symlinked Core integration target: " + str(path))
    old_loader = loader.read_text(encoding="utf-8")
    old_config = config.read_text(encoding="utf-8")
    old_accounting = accounting.read_text(encoding="utf-8")
    old_list = read_text_verbatim(list_module)
    config_done = REPOSITORY_CLASS_AFTER in old_config
    accounting_done = ('plugins.repository_entries(' in old_accounting or 'def _repository_accounting(' in old_accounting)
    list_done = ('plugins.repository_list_groups(' in old_list or 'def _print_repository_additions(' in old_list)
    provenance_done = ('def _repository_accounting(' in old_accounting and 'def _print_repository_additions(' in old_list) or (
        'def benchpark_benchmarks(native_only=False):' in old_accounting
        and 'benchpark_benchmarks(native_only=True)' in old_list
    )
    if old_loader == expected_loader and config_done and accounting_done and list_done and provenance_done:
        return "", []

    old_hash = hashlib.sha256(old_loader.encode()).hexdigest()
    known_loader = old_hash in (
        PRE_MODIFIER_INDENT_LOADER_SHA256,
        PRE_MARKER_GUARD_LOADER_SHA256,
        V12_LOADER_SHA256,
        LEGACY_LOADER_SHA256,
        PRE_LIST_PROVENANCE_LOADER_SHA256,
    ) or old_loader == expected_loader
    if not known_loader:
        raise ValueError("Unknown existing Core loader; do not overwrite local/upstream changes")

    anchors = {"lib/main.py": "register_commands", "lib/benchpark/spec.py": 'plugins.invoke("request"',
               "lib/benchpark/cmd/setup.py": "extension_workspace",
               "lib/benchpark/cmd/experiment.py": "experiment_resolve",
               "lib/benchpark/cmd/system.py": "system_saved"}
    for rel, anchor in anchors.items():
        content = (checkout / rel).read_text(encoding="utf-8")
        if rel == "lib/benchpark/spec.py" and "plugins.concretize_request(" in content:
            continue  # Repository-only upgrade stays repository-only.
        if anchor not in content:
            raise ValueError("Incomplete existing Core integration: " + rel)

    def upgrade_listing_provenance(accounting_text, list_text):
        if 'def benchpark_benchmarks(native_only=False):' not in accounting_text:
            accounting_text = replace(
                accounting_text,
                "def benchpark_benchmarks():\n",
                "def benchpark_benchmarks(native_only=False):\n",
            )
            marker = 'def benchpark_benchmarks(native_only=False):\n'
            head, tail = accounting_text.split(marker, 1)
            tail = replace(
                tail,
                '    for x, experiments_dir in plugins.repository_entries("experiments", experiments_dir):\n',
                '    for x, experiments_dir in plugins.repository_entries(\n'
                '        "experiments", experiments_dir, include_external=not native_only\n'
                '    ):\n',
            )
            accounting_text = head + marker + tail
        if 'benchpark_benchmarks(native_only=True)' not in list_text:
            # Both historical top-level body indentation and additive-if guards
            # are recognized. Preserve the exact indentation of each call.
            for kind in ("benchmarks", "experiments"):
                regex = re.compile(
                    r'(?m)^(?P<indent>[ ]+)native, groups = '
                    r'plugins\.repository_list_groups\("' + kind +
                    r'", collection\)\s*$'
                )
                matches = list(regex.finditer(list_text))
                if len(matches) != 1:
                    raise ValueError("Unsupported provenance upgrade: " + kind)
                def rewrite(match, kind=kind):
                    indent = match.group("indent")
                    return (
                        indent + "native_benchmarks = benchpark_benchmarks(native_only=True)\n" +
                        indent + 'native, groups = plugins.repository_list_groups("' +
                        kind + '", collection, native_benchmarks)'
                    )
                list_text = regex.sub(rewrite, list_text, count=1)
        return accounting_text, list_text

    changes = []
    if old_hash in (PRE_MARKER_GUARD_LOADER_SHA256, PRE_MODIFIER_INDENT_LOADER_SHA256):
        if not (config_done and accounting_done and list_done and provenance_done):
            raise ValueError("Incomplete repository integration; inspect before upgrading the routing guard")
        changes.append(("lib/benchpark/plugins.py", old_loader, expected_loader))
    elif old_hash == V12_LOADER_SHA256:
        if not config_done or not accounting_done:
            raise ValueError("Incomplete v1.2 repository seam; inspect before upgrade")
        changes.append(("lib/benchpark/plugins.py", old_loader, expected_loader))
        if not list_done:
            changes.append(("lib/benchpark/cmd/list.py", old_list,
                transform_list_module(old_list) if 'def _repository_accounting(' in old_accounting
                else transform_legacy_list_module(old_list)))
    elif old_hash == PRE_LIST_PROVENANCE_LOADER_SHA256:
        if not config_done or not accounting_done or not list_done:
            raise ValueError("Incomplete provider-selection repository seam; inspect before upgrade")
        new_accounting, new_list = upgrade_listing_provenance(old_accounting, old_list)
        changes.extend((
            ("lib/benchpark/plugins.py", old_loader, expected_loader),
            ("lib/benchpark/accounting.py", old_accounting, new_accounting),
            ("lib/benchpark/cmd/list.py", old_list, new_list),
        ))
    elif old_hash == LEGACY_LOADER_SHA256:
        if config_done or accounting_done or list_done:
            raise ValueError("Partial or unknown repository seam; inspect before upgrade")
        changes.extend((
            ("lib/benchpark/plugins.py", old_loader, expected_loader),
            (REPOSITORY_CONFIG_TARGET, old_config, transform(REPOSITORY_CONFIG_TARGET, old_config)),
            ("lib/benchpark/accounting.py", old_accounting, transform("lib/benchpark/accounting.py", old_accounting)),
            ("lib/benchpark/cmd/list.py", old_list, transform("lib/benchpark/cmd/list.py", old_list)),
        ))
    elif old_loader == expected_loader and config_done and accounting_done and not list_done:
        changes.append(("lib/benchpark/cmd/list.py", old_list,
                transform_list_module(old_list) if 'def _repository_accounting(' in old_accounting
                else transform_legacy_list_module(old_list)))
    elif old_loader == expected_loader and config_done and accounting_done and list_done and not provenance_done:
        new_accounting, new_list = upgrade_listing_provenance(old_accounting, old_list)
        changes.extend((
            ("lib/benchpark/accounting.py", old_accounting, new_accounting),
            ("lib/benchpark/cmd/list.py", old_list, new_list),
        ))
    else:
        raise ValueError("Unknown existing Core loader; do not overwrite local/upstream changes")

    parts, records = [], []
    for rel, old, new in changes:
        if old == new:
            continue
        parts.extend(difflib.unified_diff(old.splitlines(True), new.splitlines(True),
                     fromfile="a/" + rel, tofile="b/" + rel))
        records.append({"path": rel, "old_sha256": hashlib.sha256(old.encode()).hexdigest(),
                        "new_sha256": hashlib.sha256(new.encode()).hexdigest()})
    return "".join(parts), records


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkout", type=Path)
    p.add_argument("--output", type=Path, default=Path("benchpark-extension-api.patch"))
    p.add_argument("--apply", action="store_true")
    p.add_argument("--upgrade-repositories", action="store_true", help="Upgrade a known existing generic repository seam (including v1.2)")
    p.add_argument("--reverse", action="store_true", help="Reverse a previously generated patch, after git apply --check")
    args = p.parse_args()
    try:
        root = args.checkout.resolve()
        if args.reverse:
            patch = read_text_verbatim(args.output)
            flags = ["--reverse"]
        else:
            modified = subprocess.run(["git", "-C", str(root), "diff", "--name-only", "HEAD"],
                                      capture_output=True, text=True, check=True).stdout.strip()
            if not args.upgrade_repositories and set(modified.splitlines()) & set(TARGETS):
                raise ValueError("Modified Core targets are present; preserve/reconcile those edits before patching")
            output = args.output.resolve()
            metadata = output.with_suffix(".json")
            if metadata == output:
                raise ValueError("Patch output must not use .json (reserved for metadata)")
            if output == root or root in output.parents:
                raise ValueError("Write the review patch outside the Benchpark checkout (--output /path/elsewhere.patch)")
            if output.exists() or metadata.exists() or output.is_symlink() or metadata.is_symlink():
                raise ValueError("Patch/metadata output already exists; choose a new output path")
            patch, records = (make_repository_upgrade_patch(root) if args.upgrade_repositories else make_patch(root))
            if not patch:
                print("Known repository discovery seam already present; no changes")
                return 0
            with output.open("x", encoding="utf-8") as stream:
                stream.write(patch)
            commit = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"], text=True,
                                    capture_output=True).stdout.strip() or None
            with metadata.open("x", encoding="utf-8") as stream:
                json.dump({"api_version": 1, "head": commit, "files": records}, stream, indent=2)
                stream.write("\n")
            flags = []
        cmd = ["git", "-C", str(root), "apply", *flags]
        subprocess.run([*cmd, "--check", "-"], input=patch, text=True, check=True)
        if args.apply:
            subprocess.run([*cmd, "-"], input=patch, text=True, check=True)
            print("Applied checked diff to", root)
        else:
            print("Checked only; checkout unchanged. Patch:", args.output.resolve())
        return 0
    except (ValueError, OSError, subprocess.CalledProcessError) as e:
        print(str(e), file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
