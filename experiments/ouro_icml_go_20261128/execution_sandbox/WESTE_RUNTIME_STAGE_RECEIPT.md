# Weste runtime projection

The custodian staged independent read-only copies of the Python runtime, the model package dependencies, and the nine public Ouro-1.4B model assets. The source-policy release still depends on the signed role and device checks. [Access verification](../PROSPECTIVE_WESTE_ACCESS_VERIFICATION.md)

| Weste projection | Observed inventory | Manifest SHA-256 |
|---|---:|---|
| `/var/tmp/ouro-weste-python312-v2/STAGED.json` | 944 files, 83,611,991 bytes | `78f55f7fe4f59a35d3218655bde894fdf0b17f2b2bbeef7cae1853d141e0a0a5` |
| `/var/tmp/ouro-weste-python312-v3/STAGED.json` | 946 files, 85,997,775 bytes | `52db7b6a5b8bf1f3a21d4a1b1e7dae7117eb48f39f2d6b46410ed107de1c3772` |
| `/var/tmp/ouro-prospective-torch-v1/STAGED.json` | 42 distributions, 18,450 files, 6,956,251,094 bytes | `f1595c983cbce43534329502a9500e0070477bc9ae6c4fb38bdd13aeb3d0703e` |
| `/var/tmp/ouro-prospective-base-v1/ASSET_LOCK.json` | 9 assets, 2,874,177,533 bytes | `33400ca3208d2cb492428817fe9a8fecf240cae4a8a19fbd795cbeb8577aac2a` |

The staged model includes the official native tokenizer and local configuration code. The base weight SHA-256 is `58872a72616c736595b8b7662079c5b12c5a162ec16eae94f21c348dfa9885af`. Each model asset has a separate, root-owned inode and mode 0444. The wheel projection copies the installed dependency closure and exact driver libraries. It omits project datasets, source metadata, Python startup hooks, caches, and local installation URLs. [Staging implementation](stage_torch_assets.py)

A separate nonroot smoke test under UID 64001 with CUDA hidden imported PyTorch 2.8.0+cu128, Transformers 4.55.4, and their staged dependencies. A synthetic CPU gradient and Adam step changed the test parameter. The same account loaded the offline native Ouro configuration and tokenizer, reporting hidden size 2,048 and vocabulary size 49,152. It read 269 tensor names from the public safetensors header. PyTorch reported CUDA uninitialized in both tests.

The first combined restricted run detected a missing C++ loader dependency. The v3 Python projection preserves all 944 v2 file hashes and adds two direct root-owned 0444 library files, `libstdc++.so.6` (SHA-256 `41c4cd10be11160dec736958a59eb0553357ad77008e9ba56250d4fd8698b8ec`) and `libgcc_s.so.1` (SHA-256 `39c9bb846d8491ec41e89b7d34b824e7b6e7ff37d7b9de549305a15c2f7a6cf7`). The standalone prefix remains separate from Weste's system library tree.

The combined Weste CPU run passed at 04:23:37 CST. All four isolated processes used PyTorch 2.8.0+cu128 in CPU mode, with no exposed GPU device. The fitter made two AdamW steps. A fresh process restored the optimizer and parameters to reach step four with bitwise agreement with uninterrupted training. A separate scorer loaded the fresh root-owned sealed copy. After computation the policies still denied protected prompt and answer reads and network sockets, and denied the scorer a checkpoint write. Each role recorded native Landlock ABI 1 and enforced seccomp. Receipt SHA-256 `80f05994fb9c63f7324ef788938bb2c2fba08fbb14866abdb5b63df8ea4c2aa6`. [Combined run receipt](WESTE_RESTRICTED_TORCH_CPU_RECEIPT.json) · [Invocation](README.md) · [Plain kernel custody receipt](WESTE_NATIVE_ABI1_CPU_RECEIPT.json)

The combined run used synthetic tensors. CUDA and the restricted production workload remain pending.
