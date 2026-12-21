#!/bin/sh
# SPDX-License-Identifier: Apache-2.0
set -eu
cd /assets/model
exec sha256sum --check --strict --quiet /bench/edge/model.sha256
