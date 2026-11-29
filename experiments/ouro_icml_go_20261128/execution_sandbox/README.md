# Weste execution custody canary

The CPU canary uses protected file trees and unprivileged workers in the host namespace. It is intended for Weste's reported constraints, including a root-only `/root`, denied user/mount namespace creation, and Landlock ABI 1. The canary creates only synthetic prompts, keys, model files and results in a temporary Linux directory.

## Run

Use the Linux custodian account, a locally installed Python 3 and `libseccomp.so.2`. Reserve three unused nonroot numeric UIDs and GIDs. Select a local Linux filesystem on which numeric ownership, different inodes, Unix modes and hard links can be checked.

```sh
python3 -I -B -S cpu_sentinel.py --uid-start 64001 --receipt /path/to/CPU_CUSTODY_RECEIPT.json
```

The command verifies all four worker processes before creating the named receipt. It refuses replacement. It reports the receipt SHA-256 on stdout. Omitting `--receipt` makes it emit the receipt itself. A missing restriction or unavailable required syscall causes the canary to fail.

When the custodian's Python lives under a private prefix, supply a separate worker interpreter.

```sh
/root/miniconda3/bin/python3.12 -I -B -S cpu_sentinel.py \
  --worker-python /var/tmp/ouro-worker-python/bin/python3.12 \
  --uid-start 64001 --receipt /path/to/CPU_CUSTODY_RECEIPT.json
```

Stage a direct, root-owned ELF executable under `bin` and its matching standard library and ELF dependencies under `lib` on a local Linux filesystem. Copy library aliases as separate regular files. The admitted tree must have no symlinks, hard links, non-custodian writable paths, `site-packages` or `dist-packages`. Include the matching host glibc libraries required by the executable and installed standard-library extensions. The trusted launcher still uses the custodian's interpreter. After confinement it executes only the staged interpreter, with the exact staged `lib` and the host ELF loader allowed. It gives the worker a clean environment, a library search path restricted to its own `lib`, and no inherited `PATH` or `PYTHONPATH`. Every worker reports its actual executable and import paths, and confirms that access to the host's outside libc file fails. The custodian verifies the staged checksum inventory before and after the test.

## What it tests

| Role | Allowed controls | Denial controls |
| --- | --- | --- |
| Selector | Reads its root-owned public projection and atomically publishes its synthetic forecast. | Prompt is absent in the allowed tree. Direct read of the actual protected prompt and key fails. |
| Fitter | Reads its public projection and writes a synthetic fitting artifact under its numeric UID. | Same prompt and key checks. |
| Fit resume | A fresh process under the fitting UID reads the original fitting bytes and publishes a second artifact. | Same prompt and key checks. |
| Scorer | Reads the explicitly released no-gold prompt and a custodian-owned copy of the fitted bytes, then writes a separate blind score. | Direct prompt and key access outside its projection fails. Opening weights for writing, both truncation forms, chmod, hard-link, rename and unlink all fail. |

Every worker closes inherited descriptors above standard input/output/error, drops supplementary groups and all capability sets, and sets `no_new_privs` before loading the restrictions and executing the worker. Stdin is `/dev/null`. The output streams are fresh custodian pipes. The filesystem policy permits only the role's projections and output plus the system Python and library paths necessary for the canary. A world-readable sibling file establishes the additional path restriction independently of root's private-directory permissions.

Seccomp blocks IPv4, IPv6 and Unix socket operations, socket pairs, selected external process/IPC interfaces and the io_uring interfaces. It blocks pathname/descriptor truncation and write-through truncation flags because Landlock ABI 1 predates truncate rights. The canary verifies policies on the exec'd worker and on a subsequent descendant. It checks standard output creation without the truncate flag and the same-directory hard-link publication pattern used by the scientific pipeline. [Linux kernel Landlock documentation](https://docs.kernel.org/userspace-api/landlock.html)

The custodian waits for the original fitter and resume workers to exit, checks the fitting UID for visible residual processes, copies the checksummed fitting data into a new inode, and seals the copy as root-owned, mode 0444, with a single link. The weight directory is root-owned and mode 0555. The scorer's receipt records pre/post file identity, hashes, effective numeric UID/GID, root modes, capability state, observed errno values and elapsed phase timestamps. Both weight files remain byte-identical after the scorer exits.

## Local evidence and Weste handoff

The [default WSL receipt](WSL_DEFAULT_PYTHON_RECEIPT.json) records Linux 6.6.87.2 and Python 3.10.12. The kernel reported native ABI 3. The launcher selected only ABI-1 filesystem rights, with the remaining controls from seccomp and Unix ownership. The [standalone WSL receipt](WSL_STANDALONE_PYTHON_RECEIPT.json) additionally used a separate custodian interpreter under a mode-0700 directory and a staged nonroot worker. It records one additional denial per role for access to the system libc file. Both receipts use synthetic CPU inputs.

For Weste, stage this canary and obtain its own receipt under the actual custodian identity with the role launcher. Before scientific execution, the custodian must also verify the production runtime/asset projection, the exact permitted device and library set, distinct output roots, trusted curation of the no-gold scorer bundle, descriptor closure and the absence of writable aliases to sealed weights. Bind those role inspections and timestamps to the source-policy run ledger. The canary exercises the access mechanism. It does not load the Ouro backbone, test CUDA compatibility, or stage scientific inputs.

## Restricted Torch runtime canary

`runtime_canary.py` extends the same selector, fit, resume and scorer confinement through real Torch imports and operations on fixed synthetic tensors. Stage it with `cpu_sentinel.py` and `torch_workload.py`. It accepts the standalone worker Python and the complete `STAGED.json` from `stage_torch_assets.py`, with its independently recorded SHA-256. The manifest identifies every file under `packages` and `driver` by path, size and SHA-256, with distribution versions. The verifier checks file coverage, no aliases, root ownership, mode and ACL, and records file/directory identities before and after execution. The fallback system library tree stays outside the worker's grants.

```sh
/root/miniconda3/bin/python3.12 -I -B -S runtime_canary.py \
  --worker-python /var/tmp/ouro-weste-python312-v2/bin/python3.12 \
  --staged /var/tmp/ouro-prospective-torch-v1/STAGED.json \
  --staged-sha256 "$STAGED_SHA256" --uid-start 64001 \
  --receipt /path/to/RESTRICTED_TORCH_CPU_RECEIPT.json
```

CPU mode is the default, even with a CUDA-capable Torch build. It exposes no GPU device nodes and clears CUDA visibility. Both modes grant read-only access to the exact `/dev/urandom` device (major 1, minor 9) and `/proc/cpuinfo` for Torch's native initialization. For the later CUDA proof, use a GPU independently allocated to the canary and add `--gpu-uuid "$GPU_UUID"`, `--device-node /dev/nvidiactl`, `--device-node /dev/nvidia-uvm` and `--device-node "$NUMBERED_GPU_NODE"`. The numbered node must be the single assigned `/dev/nvidiaN`. `/dev/nvidia-uvm-tools` can be added explicitly. A successful run verifies the driver sees one device and that its UUID matches the declared value. Add explicit `--read-metadata` files only for a documented CUDA requirement. Supported candidates are individual `/proc` files and the enumerated PCI attributes under canonical `/sys/devices` paths (see `META_RE`). The launcher grants access to individual device and metadata inodes. It neither selects a device automatically nor inspects peer jobs. [CUDA driver device UUID reference](https://docs.nvidia.com/cuda/cuda-driver-api/cuda_driver_api/group__CUDA__DEVICE.html)

All four roles compute on the chosen device. The selector calculates a gradient. The fitter publishes a two-update AdamW checkpoint. A new process restores both the weights and the optimizer state, reaches update four, and checks bitwise agreement with its uninterrupted reference. The custodian seals the resumed artifact as a new root-owned inode and the scorer loads only this read-only copy. Both trained checkpoints and the sealed copy must retain their verified identities and bytes after scoring. Worker tests rerun prompt, gold and network denials after Torch compute and repeat write denial on the scoring checkpoint.

On the pinned Torch 2.8 build, AdamW loads a Torch module that generates a Python template in a fresh private temporary directory. The ABI-1 seccomp rule blocks its original truncate-mode open. The canary checks the packaged generator's source digest and binds a module-local opener that creates only the expected template with exclusive, no-symlink semantics. The parent directory must be the worker's private temporary directory. The receipt includes the generated template hash. Other write and truncation checks use the same kernel policy throughout.

The receipt includes the three source digests, runtime manifest and identity digest, actual assigned device metadata, effective Landlock ABI, the per-role permitted reads, protected-path and offline denials, and all run times. It covers synthetic operations and device access for this exact policy. The production model assets, actual dataset projections and scientific launch still require their own signed bindings.
