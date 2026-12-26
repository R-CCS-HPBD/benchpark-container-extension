# RCloud Systems

These optional Benchpark Systems describe one-node NVIDIA Slurm jobs on RCloud.
The installer creates a private SingularityCE profile for the installed examples.
The Slurm account, container images, weights and credentials are supplied separately.

| Compute platform | Queue names |
|---|---|
| linux/amd64 | a100, ai-h100l, ai-l40s, b300, fs-h100, qc-a100, qc-h100, qc-pro6000 |
| linux/arm64 | ng-dgx-l, ng-dgx-s, ng-dgx-m0, ng-dgx-m2, ng-dgx-m3, qc-gh200 |

## Select a System

The repository's `install.sh` registers the queue definitions automatically.
Source the generated `activate.sh` and run `benchpark list systems` to see
the `rcloud.*` names under `Container Systems`. The three base classes are used internally.
Existing installations require a fresh prefix to pick up this change.

Run in a new working directory on shared storage. Use the Slurm account
assigned to you. The System resolves the runtime from its own installation.

```bash
benchpark system init --dest=ai-h100l rcloud.ai-h100l bank=YOUR_ACCOUNT
```

For another queue, select its System and the appropriate Slurm options.

```bash
benchpark system init --dest=system rcloud.qc-a100
```

Use the resulting system directory in the normal experiment init and setup
commands. The queue selects the compute platform even when the login host differs.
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

## What installation provides

The RCloud profile under `examples/rcloud/runtime` in the installed prefix
contains the CE launcher, SIF adapter and build rules for the published Llama
recipe. HPL uses a completed image. The installer writes `ce.json` and
`backend-singularity.json` with paths inside that prefix. Keep the prefix
private, shared with the compute nodes and at its original location. Protect
the manifest and use a trusted checkout. The checks detect drift from that
manifest. The packaged rules describe these examples only. They do not grant
permission to run at a site.

On a host with `/usr/bin/singularity` reporting SingularityCE 4.1.1, installation
downloads [PRoot 5.4.1](https://github.com/proot-me/proot/releases/tag/v5.4.1)
for x86-64 and checks its SHA-256 before making it executable. Native CE runs
the benchmark. Only derived SIF builds need PRoot. The compute nodes need
`/usr/bin/python3` and the installed environment. For an offline PRoot copy,
set `RCLOUD_PROOT_X86_64` to the absolute path of that release binary before
installation. When installing away from CE, provide the binary explicitly if
you need derived builds. The installer reports which build targets it installed.

For aarch64 builds, supply the reviewed static PRoot via
`RCLOUD_PROOT_AARCH64` at install time or use a trusted site deployment.
The upstream x86-64 executable cannot serve aarch64. See
[install_runtime.py](install_runtime.py) for both binary digests. The default worker uses the compute node’s
`/usr/bin/python3` for both architectures. Use `image_cache=/absolute/shared/cache` to reuse a cache.

## Reviewing a reporter-only change

The benchmark build approval includes the full recipe digest. A change to
a pinned runtime reporter therefore changes the approval key even when the
build itself is unchanged. Review the recipe diff and both architectures'
build inputs against the previous approved digests. Replace only the
corresponding keys in the distribution and pin the reviewed approval file in
the installer. Keep build permissions fixed. Installation and Workspace Setup
must never learn permissions from the current experiment or a cache miss.
A change to actual build inputs requires a separate site review.

## Site-managed alternative

For a site-maintained profile, pass `site_runtime=/absolute/approved/directory`
to system init. This explicit choice takes precedence. The directory must
contain `ce.json`, `singularity_proot.py`, `singularity_site.py`,
`backend-singularity.json`, `approvals.json` and `build-policy.json`.
Missing or altered files cause an error. Never substitute another profile
after a failed check. Recreate System and experiment directories after
changing installations so that existing snapshots keep their original meaning.
