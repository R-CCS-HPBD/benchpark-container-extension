#!/bin/sh
# SPDX-License-Identifier: Apache-2.0
set -eu
python3 -m venv /opt/bpce-stack-python
/opt/bpce-stack-python/bin/python -m pip --isolated install --no-index --no-deps "$BPCE_BUILD_INPUTS"/*.whl
/opt/bpce-stack-python/bin/python -m pip check
