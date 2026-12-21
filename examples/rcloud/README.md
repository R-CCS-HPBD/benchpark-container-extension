# RCloud Systems

These optional Benchpark Systems describe one-node NVIDIA Slurm jobs on RCloud.
Use a site-approved SingularityCE deployment and a compatible Benchpark installation
with the System extension settings and Slurm node access integration. The definitions
contain no accounts, runtime binaries, site approvals or benchmark code.

| Compute platform | Queue names |
|---|---|
| linux/amd64 | a100, ai-h100l, ai-l40s, b300, fs-h100, qc-a100, qc-h100, qc-pro6000 |
| linux/arm64 | ng-dgx-l, ng-dgx-s, ng-dgx-m0, ng-dgx-m2, ng-dgx-m3, qc-gh200 |

## Select a System

In a private copy of your Benchpark configuration, add the relative path to
`examples/rcloud/systems` to the existing `repos.systems` list in `repos.yaml`.
Resolve it relative to that configuration directory. Keep the other repositories.
Avoid registering another copy of the same queue definitions in this configuration.

Set CONFIG to that directory. SITE_RUNTIME must be the absolute path to the
trusted site deployment containing ce.json, singularity_proot.py, singularity_site.py,
backend-singularity.json, approvals.json and build-policy.json. Use the directory
provided by the site. The file checks detect drift against the manifest and rely
on the site to protect the manifest itself. Set WORKER to the Python executable
on the compute nodes and CACHE to a writable cache visible there.

From a fresh experiment directory, initialize a System for one queue.

```bash
benchpark -C "$CONFIG" system init --dest=system rcloud.qc-a100 \
  container_platform=linux/amd64 gpu_passthrough=nvidia \
  site_runtime="$SITE_RUNTIME" worker_python="$WORKER" \
  image_cache="$CACHE" timeout=120
```

Use the resulting system directory in the normal experiment init and setup
commands. Select the compute platform even when the login host differs.
Choose one concrete queue. The other three classes are shared implementation.

- Use `bank=YOUR_ACCOUNT` on ai-h100l.
- On shared nodes such as the tested b300 configuration, pass
  `slurm_node_access=shared`. The qc-h100 profile requires an exclusive node
  and runs its single worker in a one-GPU Slurm step.
- qc-a100 requests an explicit GPU GRES. a100 and ai-h100l leave GPU allocation
  to the queue policy. Physical inventory is separate from requested resources.
- Slurm limits each job to 1440 minutes. qc-pro6000 also sets a 10800-second
  minimum setup subprocess budget. Pick a job time that covers the intended work.

The inventory reflects the site profiles checked on 2026-12-21. Reconfirm local
allocations before running. System generation alone does not exercise Slurm or the GPU.
