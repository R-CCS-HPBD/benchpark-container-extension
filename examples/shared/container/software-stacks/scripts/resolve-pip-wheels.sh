#!/bin/sh
# SPDX-License-Identifier: Apache-2.0
set -eu
exec python3 - <<'PYTHON'
import json
import os
import platform
import subprocess
import sys
from pathlib import PurePosixPath
from urllib.parse import unquote, urlsplit

selections = json.loads(os.environ["STACK_COMPONENTS"])
requirements = []
index = []
for name, selection in selections.items():
    operator = "" if selection.startswith(("<", ">", "=", "~", "!")) else "=="
    package = {"cuda": "cuda-toolkit[all]", "pytorch": "torch"}.get(name, name)
    if name == "pytorch" and "cuda" in selections:
        import re
        cuda = selections["cuda"]
        if not re.fullmatch(r"[0-9]+\.[0-9]+(?:\.[0-9]+)?", cuda) or not operator:
            sys.exit("CUDA wheel method requires a concrete Toolkit and PyTorch version")
        backend = "cu" + "".join(cuda.split(".")[:2])
        index = ["--extra-index-url", "https://download.pytorch.org/whl/" + backend]
        if "+" not in selection:
            selection += "+" + backend
    requirements.append(package + operator + selection)
cmd = [sys.executable, "-m", "pip", "--isolated", "--disable-pip-version-check", "install",
       "--dry-run", "--quiet", "--report", "-", "--only-binary=:all:", "--ignore-installed"]
report = json.loads(subprocess.check_output(cmd + index + requirements))
rows = []
for entry in report["install"]:
    dist = entry["metadata"]
    download = entry["download_info"]
    url = download["url"]
    rows.append({"name": dist["name"], "version": dist["version"],
                 "architecture": platform.machine(),
                 "filename": unquote(PurePosixPath(urlsplit(url).path).name),
                 "url": url, "sha256": download["archive_info"]["hashes"]["sha256"]})
print(json.dumps(rows))
PYTHON
