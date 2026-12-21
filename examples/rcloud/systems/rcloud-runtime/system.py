# SPDX-License-Identifier: Apache-2.0
"""Shared SingularityCE settings for RCloud. Select a concrete queue."""
import json
from pathlib import Path
import platform
import sys
from benchpark.directives import variant
from benchpark.system import System


class RcloudRuntime(System):
    # Site Systems narrow this tuple. Experiment variants never add products.
    provided_runtimes = ('singularity',)
    setup_timeout_floor_seconds = None

    variant('default_runtime', default='singularity', description='Default runtime, overridden per experiment instance')
    variant('singularity_executable', default='singularity', description='Actual SingularityCE executable; Apptainer alias is rejected')
    variant('container_platform', default={'aarch64':'linux/arm64','x86_64':'linux/amd64'}.get(platform.machine(), 'unsupported'),
            description='Compute-node OS/architecture (not necessarily login-node architecture)')
    variant('image_cache', default="auto", description='Disposable derived/runtime cache, not retained catalog objects')
    variant('gpu_passthrough', default='nvidia', values=('nvidia',), description='GPU family')
    variant('backend_options_file', default='none', description='Optional JSON runtime-name -> backend_options mapping')
    variant('worker_python', default=sys.executable, description='Host Python for the stdlib-only worker')
    variant('model_root', default='none',
            description='Absolute root directory for external model artifacts, or none')
    variant('dataset_root', default='none',
            description='Absolute root directory for external dataset artifacts, or none')
    id_to_resources={'default':{'sys_cores_per_node':1,'scheduler':'mpi'}}

    def __init__(self, spec):
        if not hasattr(self, "inventory"):
            raise ValueError("Select a concrete RCloud queue")
        super().__init__(spec)
        self.sys_cores_per_node=1
        self.scheduler='mpi'
        value=lambda name:spec.variants[name][0]
        names = self.provided_runtimes
        if (not isinstance(names, tuple) or not names or
                any(not isinstance(name, str) or name + '_executable' not in spec.variants
                    for name in names) or len(set(names)) != len(names)):
            raise ValueError("Invalid System runtime declaration")
        if value('default_runtime') not in names:
            raise ValueError("System default_runtime is not registered")
        runtimes = {name: {'executable': value(name + '_executable')} for name in names}
        if value('backend_options_file')!='none':
            path=Path(value('backend_options_file'))
            if not path.is_absolute():raise ValueError('backend_options_file must be absolute')
            for name, options in json.loads(path.read_text()).items():
                if name not in runtimes:raise ValueError('Unknown runtime options: '+name)
                runtimes[name]['backend_options']=options
        artifact_roots = {}
        for key, variant_name in (
            ('models', 'model_root'),
            ('datasets', 'dataset_root'),
        ):
            raw = value(variant_name)
            if raw != 'none':
                path = Path(raw).expanduser()
                if not path.is_absolute():
                    raise ValueError(f'{variant_name} must be absolute or "none"')
                artifact_roots[key] = str(path.resolve())

        self.extension_settings={'container':{'schema_version':3,
            'default_runtime':value('default_runtime'),'runtimes':runtimes,'platform':value('container_platform'),
            'execution':{'worker_python':value('worker_python'),'gpu':value('gpu_passthrough')},
            'artifact_roots':artifact_roots}}

        if self.setup_timeout_floor_seconds is not None:
            self.extension_settings['container']['setup_timeout_floor_seconds'] = self.setup_timeout_floor_seconds

        cache = spec.variants["image_cache"][0]
        if cache != "auto":
            self.extension_settings["container"]["execution"]["image_cache"] = str(Path(cache).expanduser().resolve())

    def enforce(self, attr):
        # Container GPU capability is selected by this concrete System spec,
        # not by the launcher. Reuse Benchpark's standard cuda/rocm experiment
        # requirements while validating against the container passthrough policy.
        if attr in ('cuda', 'rocm'):
            expected = {'cuda': 'nvidia', 'rocm': 'amd'}[attr]
            actual = self.extension_settings['container']['execution']['gpu']
            if actual != expected:
                raise AttributeError(
                    f'{self.spec.name} with gpu_passthrough={actual} does not provide "{attr}"'
                )
            return
        return super().enforce(attr)

    def compute_software_section(self):
        return {'software':{'packages':{}}}
