# SPDX-License-Identifier: Apache-2.0
"""One internal registration table; no Core entry points or runtime conditionals."""
from .base import API_VERSION, RuntimeBackend
from .apptainer import ApptainerBackend
from .singularity import SingularityBackend
from .docker import DockerBackend
from ..util import ValidationError

BACKENDS = {
    "apptainer": ApptainerBackend,
    "singularity": SingularityBackend,
    "docker": DockerBackend,
}


def external_registration(name, providers):
    """Check all descriptors without importing or executing external code."""
    from ..providers import validate_descriptors
    validate_descriptors(providers)
    selected = None
    for entry in providers:
        if entry['kind'] != 'runtime':
            continue
        if entry['name'] in BACKENDS:
            raise ValidationError('External provider shadows built-in runtime: ' + entry['name'])
        if entry['name'] == name:
            selected = entry
    if selected is None and (not isinstance(name, str) or name not in BACKENDS):
        raise ValidationError("Unknown container runtime: " + repr(name))
    return selected


def backend_class(name, providers=()):
    from ..providers import load_provider
    selected = external_registration(name, list(providers) if isinstance(providers, tuple) else providers)
    cls = load_provider(selected) if selected is not None else BACKENDS[name]
    if (not isinstance(cls, type) or not issubclass(cls, RuntimeBackend)
            or cls.name != name or type(cls.api_version) is not int or cls.api_version != API_VERSION):
        raise ValidationError("Incompatible runtime backend registration: " + str(name))
    return cls


def create_backend(settings):
    return backend_class(settings["runtime"], settings.get("providers", []))(settings)
