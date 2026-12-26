# SPDX-License-Identifier: Apache-2.0
"""Image retention is independent of logical Catalog selection.

Ephemeral uses a private cache owned by this attempt. No shared Engine image
or global cache is ever pruned. Daemon image lifecycle needs an explicit lease
provider and is rejected for ephemeral in this release.
"""
import os
from pathlib import Path
import shutil
import tempfile
from .util import ValidationError


def validate_policy(policy, backend):
    if policy not in ('cache', 'ephemeral'):
        raise ValidationError('image_policy must be cache or ephemeral')
    if policy == 'ephemeral' and not getattr(backend, 'private_image_cache', False):
        raise ValidationError('Selected runtime has no safe private ephemeral image cache; use cache')


class ImageLease:
    def __init__(self, runtime, policy, owner_dir):
        validate_policy(policy, type(runtime))
        self.runtime, self.policy = runtime, policy
        self.original = runtime.cache
        self.private = None
        self._closed = False
        self._failed = False
        if policy == 'ephemeral':
            self.private = Path(tempfile.mkdtemp(prefix='image-lease-', dir=owner_dir))
            # Pin the original inode. A later directory at the same pathname
            # is never a reason to recurse into that directory.
            self._directory = os.open(self.private, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
            runtime.cache = self.private

    def close(self):
        if self._closed:
            if self._failed:
                raise ValidationError("Image lease cleanup previously failed")
            return
        self._closed = True
        if self.private is None:
            return
        if self.runtime.cache == self.private:
            self.runtime.cache = self.original
        self._failed = True
        try:
            try:
                current = self.private.lstat()
            except OSError as error:
                raise ValidationError("Image lease path is unavailable") from error
            if not os.path.samestat(current, os.fstat(self._directory)):
                raise ValidationError("Image lease directory replaced; refusing cleanup")
            shutil.rmtree(self.private)
            self._failed = False
        finally:
            os.close(self._directory)

    def record(self):
        return {'schema_version': 1, 'policy': self.policy,
                'ownership': 'attempt-private' if self.private else 'runtime-cache',
                'shared_cache_pruned': False}
