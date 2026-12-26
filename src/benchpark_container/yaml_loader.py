# SPDX-License-Identifier: Apache-2.0
"""Host YAML input shared by Catalog, artifact mapping and legacy CER."""
import yaml

from .util import ValidationError


class UniqueLoader(yaml.SafeLoader):
    pass


def mapping(loader, node, deep=False):
    result = {}
    for key_node, val_node in node.value:
        key = loader.construct_object(key_node, deep=deep)
        if not isinstance(key, str) or key in result:
            raise ValidationError('YAML has duplicate/non-string key')
        result[key] = loader.construct_object(val_node, deep=deep)
    return result


UniqueLoader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, mapping)


def load_yaml_string(text):
    try:
        return yaml.load(text, Loader=UniqueLoader)
    except (yaml.YAMLError, RecursionError) as exc:
        raise ValueError("Malformed YAML document") from exc
