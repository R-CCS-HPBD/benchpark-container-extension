# SPDX-License-Identifier: Apache-2.0
"""CLI-only defaults from content identity, never from a guessed GPU or host ISA."""
from pathlib import Path
import re
from ..util import ValidationError, sha256, strict_json
from .store import Skopeo, remote_reference, registry_repository, local_sif


def complete_registration(args):
    source = args.source
    if bool(source) == bool(args.oci_layout):
        raise ValidationError("Exactly one source image or OCI layout is required")
    if args.kind is None:
        args.kind = 'sif' if source and (source.startswith('file://') or Path(source).is_file() or source.endswith('.sif')) else 'oci'
    if ((args.kind == "sif" and (not source or args.digest is not None))
            or (args.kind == "oci" and args.sha256 is not None)):
        raise ValidationError("Inconsistent image source, kind or digest option")
    digest = args.sha256 if args.kind == "sif" else args.digest
    if digest == "":
        raise ValidationError("The source digest must not be empty")
    if args.kind == 'sif':
        path = local_sif(source) if source.startswith('file://') else Path(source).expanduser()
        if path.is_symlink() or not path.is_file():
            raise ValidationError("SIF source must be a regular file")
        digest = digest or sha256(path)
        args.sha256 = digest
        args.name = args.name or path.stem
        # SIF platform/accelerator cannot be inferred from a filename/host.
    elif source:
        reference = remote_reference(source)
        repo = registry_repository(reference)
        args.name = args.name or repo.rsplit('/', 1)[-1]
        if '@' in reference: digest = digest or reference.rsplit('@',1)[1]
        if (not args.release and not digest) or not args.platform:
            tool = Skopeo(args.skopeo or 'skopeo', args.timeout)
            pinned, raw = tool.pin_reference(reference, args.digest)
            digest = pinned.rsplit('@',1)[1]
            args.source = pinned
            if not args.platform:
                doc = strict_json(raw)
                if not isinstance(doc, dict) or not isinstance(doc.get("manifests", []), list):
                    raise ValidationError("Invalid registry source manifest for platform selection")
                if doc.get("manifests"):
                    platforms = []
                    for child in doc["manifests"]:
                        if not isinstance(child, dict):
                            raise ValidationError("Invalid registry source manifest descriptor")
                        platforms.append(child.get("platform", {}))
                else:
                    platforms = [strict_json(tool.run(["inspect", "--config", "docker://" + pinned]))]
                if not all(isinstance(p, dict) for p in platforms):
                    raise ValidationError("Invalid registry platform metadata")
                candidates = {str(p.get("os", "")) + "/" + str(p.get("architecture", ""))
                              for p in platforms} & {"linux/amd64", "linux/arm64"}
                if len(candidates) == 1:
                    args.platform = next(iter(candidates))
    if args.release is None and digest:
        args.release = 'sha256-' + digest.removeprefix('sha256:')[:16]
    if args.accelerator is None:
        # A CPU-only registration claim, NOT inference that the image lacks GPUs.
        args.accelerator = 'none'
    if args.name and not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*', args.name):
        raise ValidationError('Cannot derive a safe image name; supply --name')
