# SPDX-License-Identifier: Apache-2.0
"""Host/NVIDIA/AMD hardware evidence for CER schema v2 (additive extension v1)."""
from __future__ import annotations
import csv
import datetime
import io
import json
import os
from pathlib import Path
import platform
import re

from .base import CollectorContext, CollectorResult, CommandRunner, json_maybe, record_command, visibility


def _meminfo():
    p = Path('/proc/meminfo')
    if not p.is_file():
        return {}
    data = {}
    for line in p.read_text(errors='replace').splitlines():
        if ':' in line:
            k, v = line.split(':', 1); data[k] = v.strip()
    return {k: data[k] for k in ('MemTotal','HugePages_Total','Hugepagesize') if k in data}


def _generic_amd_devices(value):
    """Extract identity-ish fields without binding CER to one AMD SMI JSON revision."""
    out=[]; seen=set()
    interesting=('uuid','bdf','market','name','device_id','serial','oam','partition','gfx','vendor')
    def walk(x):
        if isinstance(x, dict):
            selected={}
            for k,v in x.items():
                lk=str(k).lower()
                if any(t in lk for t in interesting) and isinstance(v,(str,int,float,bool,type(None))):
                    selected[str(k)] = v
            if selected and any('uuid' in k.lower() or 'bdf' in k.lower() or 'market' in k.lower() for k in selected):
                sig=json.dumps(selected,sort_keys=True,default=str)
                if sig not in seen:
                    seen.add(sig); out.append(selected)
            for v in x.values(): walk(v)
        elif isinstance(x,list):
            for v in x: walk(v)
    walk(value)
    return out


def _rocminfo_devices(text):
    """An agent can be a CPU. Require an affirmative GPU identifier."""
    devices = []
    current = {}

    def finish():
        kind = current.get("device_type", "").upper()
        if kind and kind != "GPU":
            return
        if (kind == "GPU" or current.get("uuid", "").upper().startswith("GPU-")
                or current.get("name", "").lower().startswith("gfx")):
            devices.append(current)

    for line in text.splitlines():
        match = re.match(r'\s*(Name|Uuid|Marketing Name|Vendor Name|Device Type):\s*(.+?)\s*$', line)
        if not match:
            continue
        key = match.group(1).lower().replace(' ', '_')
        if key == "name" and current:
            finish()
            current = {}
        current[key] = match.group(2).strip()
    finish()
    return devices


def _nvidia_rows(response, fields, label, result):
    rows, indices, uuids = [], set(), set()
    if not response.ok:
        return rows
    try:
        for row in csv.reader(io.StringIO(response.stdout), skipinitialspace=True, strict=True):
            if not row:
                continue
            values = [v.strip() for v in row]
            item = dict(zip((k.replace(".", "_") for k in fields), values))
            if (len(values) != len(fields) or not all(values) or item["index"] in indices
                    or ("uuid" in item and item["uuid"] in uuids)):
                result.add_error("Invalid or duplicate nvidia-smi " + label + " row")
                continue
            indices.add(item["index"])
            if "uuid" in item:
                uuids.add(item["uuid"])
            rows.append(item)
    except csv.Error:
        result.add_error("Invalid nvidia-smi " + label + " CSV")
    return rows


def _collect_nvidia(ctx, runner):
    r=CollectorResult('nvidia')
    if not runner.which('nvidia-smi'):
        r.status='unavailable'; return r
    query=('index','uuid','pci.bus_id','name','driver_version','memory.total')
    cp=record_command(ctx,r,runner,'hardware/nvidia/identity',
        ['nvidia-smi','--query-gpu='+','.join(query),'--format=csv,noheader,nounits'])
    devices = _nvidia_rows(cp, query, 'identity', r)
    # State/config query is separate so an unsupported field cannot hide identity.
    state=('index','pstate','power.limit','clocks.current.graphics','clocks.current.memory')
    state_cp=record_command(ctx,r,runner,'hardware/nvidia/state',
        ['nvidia-smi','--query-gpu='+','.join(state),'--format=csv,noheader,nounits'])
    state_devices = _nvidia_rows(state_cp, state, 'state', r)
    record_command(ctx,r,runner,'hardware/nvidia/list',['nvidia-smi','-L'])
    r.observed={'accelerator':{
        'vendor':'nvidia','collector':'nvidia-smi','devices':devices,
        'post_execution_state':{
            'capture_phase':ctx.capture_phase,
            'captured_at':datetime.datetime.now(datetime.timezone.utc).isoformat(),
            'devices':state_devices,
            'evidence':['cer-evidence/hardware/nvidia/state.stdout.log'],
        },
    }}
    return r


def _collect_amd(ctx, runner):
    r=CollectorResult('amd')
    has_smi=bool(runner.which('amd-smi')); has_rocminfo=bool(runner.which('rocminfo'))
    if not has_smi and not has_rocminfo:
        r.status='unavailable'; return r
    devices=[]; version=None
    source = 'amd-smi' if has_smi else 'rocminfo'
    if has_smi:
        version_cp=record_command(ctx,r,runner,'hardware/amd/version',['amd-smi','version','--json'])
        version=json_maybe(version_cp.stdout) if version_cp.ok else None
        if version_cp.ok and version is None:
            r.add_error("Invalid amd-smi version JSON")
        list_cp=record_command(ctx,r,runner,'hardware/amd/list',['amd-smi','list','--json'])
        if list_cp.ok:
            parsed=json_maybe(list_cp.stdout)
            if isinstance(parsed, (list, dict)):
                devices.extend(_generic_amd_devices(parsed))
                if parsed and not devices:
                    r.add_error("Unrecognized amd-smi list format")
            else:
                r.add_error("Invalid amd-smi list JSON")
        # Full static/configuration and metric evidence. These are deliberately
        # retained as evidence rather than hard-coding one AMD SMI JSON schema.
        record_command(ctx,r,runner,'hardware/amd/static',['amd-smi','static','--json'])
        record_command(ctx,r,runner,'hardware/amd/metric',['amd-smi','metric','--json'])
    if has_rocminfo and not devices:
        cp=record_command(ctx,r,runner,'hardware/amd/rocminfo',['rocminfo'],timeout=30.0)
        if cp.ok:
            devices = _rocminfo_devices(cp.stdout)
            if devices:
                source = "rocminfo"
    accelerator={'vendor':'amd','collector':source,
                 'version':version,'devices':devices}
    if has_smi:
        accelerator['static_configuration_evidence']=['cer-evidence/hardware/amd/static.stdout.log']
        accelerator['post_execution_state']={
            'capture_phase':ctx.capture_phase,
            'captured_at':datetime.datetime.now(datetime.timezone.utc).isoformat(),
            'evidence':['cer-evidence/hardware/amd/metric.stdout.log'],
        }
    r.observed={'accelerator':accelerator}
    return r


def collect_hardware(ctx, runner=None):
    runner=runner or CommandRunner(); r=CollectorResult('hardware')
    u=platform.uname()
    hardware={'schema_version':1,
              'host':{'hostname':u.node,'os':u.system,'kernel':u.release,'machine':u.machine,
                      'cpu_count_logical':os.cpu_count(),'memory':_meminfo()},
              'device_visibility':visibility(ctx.env),
              'accelerators':[]}
    if runner.which('lscpu'):
        cp=record_command(ctx,r,runner,'hardware/host/lscpu',['lscpu','-J'])
        parsed=json_maybe(cp.stdout) if cp.ok else None
        if isinstance(parsed, dict):
            hardware['host']['lscpu'] = parsed
        elif cp.ok:
            r.add_error("Invalid lscpu JSON")
    if runner.which('numactl'):
        record_command(ctx,r,runner,'hardware/host/numactl-H',['numactl','-H'])
    for fn in (_collect_nvidia,_collect_amd):
        child=fn(ctx,runner)
        r.files.update(child.files)
        if child.status!='unavailable':
            hardware['accelerators'].append(child.observed['accelerator'])
        if child.status=='partial':
            r.status='partial'; r.errors.extend(child.errors)
    r.observed={'hardware':hardware}
    return r
