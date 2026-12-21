#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Audit native preservation in a generated Core patch (stdlib only).

Run against original source and the transformed text, not a prepatched baseline.
This is a source/AST invariant, not proof of real native CLI/runtime equivalence.
"""
import argparse
import ast
import copy
import hashlib
import json
from pathlib import Path


def dump(node):
    return ast.dump(node, include_attributes=False)


def function(tree, name):
    nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name]
    if len(nodes) != 1:
        raise ValueError('Expected unique function: ' + name)
    return nodes[0]


def audit_pair(target, before, after):
    old, new = ast.parse(before), ast.parse(after)
    if target != 'lib/benchpark/cmd/setup.py':
        # Not a character count heuristic: every preexisting line survives in
        # order, unchanged. AST tests further constrain where hooks may run.
        stream = iter(after.splitlines())
        for line in before.splitlines():
            if not any(line == candidate for candidate in stream):
                raise ValueError(f'Original line altered in {target}: {line!r}')
        if target == 'lib/benchpark/spec.py':
            # Thin means policy is absent, not merely moved into Core helpers.
            def get_class(tree, name):
                nodes = [n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == name]
                if len(nodes) != 1:
                    raise ValueError('Expected unique Core class: ' + name)
                return nodes[0]
            if dump(get_class(old, 'ConcreteSpec')) != dump(get_class(new, 'ConcreteSpec')):
                raise ValueError('Native concretization algorithm changed')
            methods = {n.name: n for n in get_class(new, 'ExperimentSpec').body
                       if isinstance(n, ast.FunctionDef)}
            expected = ast.parse('''def concretize(self):
    if self.name:
        from benchpark import plugins
        result = plugins.concretize_request(
            name=self.name, namespace=self.namespace,
            variants=dict(self.variants.items()),
            definition=self._plugin_definition, build=self._plugin_concrete)
        if result is not None:
            return result
    return ConcreteExperimentSpec(self)
''').body[0]
            if dump(methods['concretize']) != dump(expected):
                raise ValueError('Thin Spec dispatch contract changed')
            for name in ('_plugin_definition', '_plugin_concrete'):
                if name not in methods:
                    raise ValueError('Missing native data bridge: ' + name)
                for node in ast.walk(methods[name]):
                    if isinstance(node, ast.Constant) and node.value in (
                            'container', 'tune', 'package_manager', 'container_image', 'githash'):
                        raise ValueError('Feature policy leaked into native data bridge')
        if target.endswith('/accounting.py'):
            for n in old.body:
                if isinstance(n, ast.FunctionDef):
                    if dump(n) != dump(function(new, n.name)):
                        raise ValueError('Native accounting changed: ' + n.name)
        mode = 'INSERTIONS_ONLY'
    else:
        command = copy.deepcopy(function(new, 'command'))
        has_template_helper = any(
            isinstance(n, ast.FunctionDef) and n.name == '_stage_workspace_template'
            for n in new.body)
        helper_names = ('_stage_workspace_inputs', '_stage_workspace_template') if has_template_helper else ('_stage_workspace_inputs',)
        helper_map = {name: function(new, name) for name in helper_names}
        positive = dump(ast.parse('extension_workspace is not None', mode='eval').body)
        expected_signatures = {
            '_stage_workspace_inputs': [
                'extension_workspace', 'configs_src_dir', 'experiment_src_dir',
                'ramble_configs_dir', 'source_dir',
                'ramble_spack_experiment_configs_dir', 'include_fn'],
            '_stage_workspace_template': [
                'extension_workspace', 'configs_src_dir', 'experiment_src_dir',
                'ramble_configs_dir', 'source_dir'],
        }
        for name, helper in helper_map.items():
            if [arg.arg for arg in helper.args.args] != expected_signatures[name]:
                raise ValueError('Staging helper argument contract changed: ' + name)
            guard = helper.body[0]
            if not (isinstance(guard, ast.If) and not guard.orelse
                    and dump(guard.test) == positive):
                raise ValueError('Staging helper lacks positive extension guard: ' + name)
            if not isinstance(guard.body[-1], ast.Return):
                raise ValueError('Staging guard must return within helper only: ' + name)
        if has_template_helper:
            # The second helper is a no-op for selected Extension: the
            # snapshot of its template has already been staged by stage_inputs.
            template_guard = helper_map['_stage_workspace_template'].body[0]
            if len(template_guard.body) != 1:
                raise ValueError('Selected template hook changed')
        expected_calls = {
            '_stage_workspace_inputs': ast.parse('''def f():
    _stage_workspace_inputs(extension_workspace, configs_src_dir, experiment_src_dir,
                            ramble_configs_dir, source_dir,
                            ramble_spack_experiment_configs_dir, include_fn)
''').body[0].body[0],
            '_stage_workspace_template': ast.parse('''def f():
    _stage_workspace_template(extension_workspace, configs_src_dir, experiment_src_dir,
                              ramble_configs_dir, source_dir)
''').body[0].body[0],
        }
        restored = []
        routed, dispatches = 0, {name: 0 for name in helper_names}
        for node in command.body:
            if isinstance(node, ast.ImportFrom) and node.module == 'benchpark' and any(a.name == 'plugins' for a in node.names):
                continue
            if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'extension_workspace' for t in node.targets):
                routed += 1
                expected_route = ast.parse('''def f():
    extension_workspace = plugins.invoke('workspace',
        plugins.owners_at(experiment_src_dir, workspace_dir / 'workspace'),
        source=str(experiment_src_dir), output=str(workspace_dir))
''').body[0].body[0]
                if dump(node) != dump(expected_route):
                    raise ValueError('Workspace preflight contract changed')
                continue
            if (isinstance(node, ast.If) and dump(node.test) == positive):
                if len(node.body) != 1 or dump(node.body[0]) != dump(ast.parse('spack_env_cmd = ""').body[0]):
                    raise ValueError('Unexpected Native control flow changed')
                continue
            if (isinstance(node, ast.Expr) and isinstance(node.value, ast.Call)
                    and isinstance(node.value.func, ast.Name)
                    and node.value.func.id in helper_map):
                name = node.value.func.id
                if dump(node) != dump(expected_calls[name]):
                    raise ValueError('Staging helper call contract changed: ' + name)
                dispatches[name] += 1
                restored.extend(copy.deepcopy(helper_map[name].body[1:]))
            else:
                restored.append(node)
        command.body = restored
        if routed != 1 or any(n != 1 for n in dispatches.values()) or dump(command) != dump(function(old,'command')):
            raise ValueError('Native setup command is not exactly recoverable')
        for n in old.body:
            if isinstance(n, ast.FunctionDef) and n.name != 'command':
                if dump(n) != dump(function(new, n.name)):
                    raise ValueError('Native setup helper changed: ' + n.name)
        if ([dump(n) for n in old.body if not isinstance(n, ast.FunctionDef)] !=
                [dump(n) for n in new.body if not isinstance(n, ast.FunctionDef)]):
            raise ValueError('Native setup imports/module state changed')
        mode = 'STAGING_EXTRACTION_ONLY_NATIVE_AST_IDENTICAL'
    return {'path':target, 'mode':mode,
            'before_sha256':hashlib.sha256(before.encode()).hexdigest(),
            'after_sha256':hashlib.sha256(after.encode()).hexdigest()}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--pristine',type=Path,required=True)
    p.add_argument('--patched',type=Path,required=True)
    p.add_argument('--report',type=Path,required=True)
    a=p.parse_args()
    from patch_core import TARGETS
    rows=[audit_pair(rel,(a.pristine/rel).read_text(),(a.patched/rel).read_text()) for rel in TARGETS]
    with a.report.open('x') as stream:
        json.dump({'status':'SOURCE_AUDIT_PASS','runtime_e2e':'NOT_RUN_BY_THIS_AUDIT','files':rows},stream,indent=2)
        stream.write('\n')
    print('ADDITIVE_SOURCE_AUDIT=PASS')
    return 0


if __name__=='__main__':
    raise SystemExit(main())
