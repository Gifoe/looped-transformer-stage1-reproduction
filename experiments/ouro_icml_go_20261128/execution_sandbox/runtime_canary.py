"""Run the sealed runtime custody canary without any scientific data or model."""

import argparse
import ctypes
import errno
import hashlib
import importlib.machinery
import importlib.util
import json
import os
import re
import socket
import stat
import sys
import uuid
from pathlib import Path


ENTRY = Path(__file__).resolve()
BASE = ENTRY.with_name("cpu_sentinel.py")
WORKLOAD = ENTRY.with_name("torch_workload.py")


def load_sibling(path):
    spec = importlib.util.spec_from_file_location(f"ouro_canary_{path.stem}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


base = load_sibling(BASE)
require = base.require

GPU_RE = re.compile(r"GPU-[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}")
GPU_NODE_RE = re.compile(r"/dev/nvidia[0-9]+")
CORE_NODES = {"/dev/nvidiactl", "/dev/nvidia-uvm"}
OPTIONAL_NODES = {"/dev/nvidia-uvm-tools"}
META_RE = re.compile(r"(?:/proc/(?:cpuinfo|meminfo|driver/nvidia/(?:version|params|gpus/[^/]+/information))|"
                     r"/sys/devices/[^/]+/(?:[^/]+/)*(?:numa_node|vendor|device|class|resource|uevent))")
TORCH_TEMPLATE_MODULE = "torch.distributed.nn.jit.instantiator"
TORCH_TEMPLATE_SOURCE = "packages/torch/distributed/nn/jit/instantiator.py"
TORCH_TEMPLATE_SHA256 = "567d1314ee27ff0b3bd22e7c4d1157246469de25e7a3183d96debe167b193615"
TORCH_TEMPLATE_OUTPUT = "_remote_module_non_scriptable.py"


def file_sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical_bytes(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode()


def metadata(path, record=None):
    details = record if record is not None else path.lstat()
    # ACLs on Linux alter the effective group class, whose write bit is checked independently below.
    acls = {}
    try:
        available = os.listxattr(path, follow_symlinks=False)
    except OSError as exc:
        if exc.errno != errno.EOPNOTSUPP:
            raise
        available = []
    for attr in ("system.posix_acl_access", "system.posix_acl_default"):
        if attr in available:
            acls[attr] = base.digest_bytes(os.getxattr(path, attr, follow_symlinks=False))
    return {"dev": details.st_dev, "inode": details.st_ino, "uid": details.st_uid, "gid": details.st_gid,
            "mode": f"{stat.S_IMODE(details.st_mode):04o}", "nlink": details.st_nlink, "acl": acls}


def inspect_root(path):
    require(path.is_absolute() and path == path.resolve(strict=True) and path.is_relative_to("/var/tmp")
            and path != Path("/var/tmp"), "runtime stage needs a direct canonical path under /var/tmp")
    for parent in (*reversed(path.parents), path):
        details = parent.lstat()
        require(stat.S_ISDIR(details.st_mode) and details.st_uid == 0 and details.st_gid == 0
                and details.st_mode & stat.S_IXOTH and
                (not details.st_mode & 0o022 or parent != path and details.st_mode & stat.S_ISVTX),
                f"unexpected runtime ancestor ownership or permissions: {parent}")


def scan_assets(staged, expected):
    root = staged.parent
    inspect_root(root)
    require(staged.name == "STAGED.json" and not staged.is_symlink(), "expected the direct STAGED.json artifact")
    require(file_sha(staged) == expected, "staged asset manifest digest differs")
    manifest = json.loads(staged.read_bytes())
    require(set(manifest) == {"scope", "distributions", "files"} and
            isinstance(manifest["files"], dict) and isinstance(manifest["distributions"], dict)
            and "torch" in manifest["distributions"], "unrecognized staged asset manifest")
    require({path.name for path in root.iterdir()} == {"packages", "driver", "STAGED.json"},
            "runtime root has extra content")
    directory_rows, file_rows, libraries = {}, {}, set()
    require(all((root / name).is_dir() and not (root / name).is_symlink() for name in ("packages", "driver")),
            "missing package or driver directory")

    def walk_failed(exc):
        raise exc

    for current, folders, filenames in os.walk(root, followlinks=False, onerror=walk_failed):
        for name in sorted(folders + filenames):
            path = Path(current) / name
            rel = path.relative_to(root).as_posix()
            details = path.lstat()
            require(details.st_uid == 0 and details.st_gid == 0 and not details.st_mode & 0o6022
                    and not stat.S_ISLNK(details.st_mode), f"runtime path ownership, mode or alias invalid: {rel}")
            require(name not in {"site-packages", "dist-packages", "sitecustomize.py", "usercustomize.py"}
                    and path.suffix != ".pth", f"unapproved Python activation path: {rel}")
            row = metadata(path, details)
            if stat.S_ISDIR(details.st_mode):
                require(details.st_mode & stat.S_IXOTH and not row["acl"], f"runtime directory has a restrictive ACL: {rel}")
                directory_rows[rel] = row
                continue
            require(stat.S_ISREG(details.st_mode) and details.st_nlink == 1 and details.st_mode & stat.S_IROTH
                    and not row["acl"], f"runtime file is not an unaliased readable file: {rel}")
            if path == staged:
                require(file_sha(path) == expected, "staged asset manifest changed during verification")
                staged_row = row
                continue
            info = manifest["files"].get(rel)
            require(isinstance(info, dict) and set(info) <= {"sha256", "bytes", "declared_by"} and
                    type(info.get("bytes")) is int and info["bytes"] == details.st_size and
                    info.get("sha256") == file_sha(path), f"staged file is absent or tampered: {rel}")
            file_rows[rel] = row
            if ".so" in name and (rel.startswith("packages/torch/lib/") or
                                  (rel.startswith("packages/nvidia/") and path.parent.name == "lib")):
                libraries.add(str(path.parent))
    require(set(file_rows) == set(manifest["files"]), "staged manifest contains missing or extra files")
    require(manifest["files"].get(TORCH_TEMPLATE_SOURCE, {}).get("sha256") == TORCH_TEMPLATE_SHA256,
            "Torch RPC template source differs from the reviewed ABI1 compatibility source")
    return {"manifest": str(staged), "manifest_sha256": expected, "manifest_identity": staged_row,
            "root_identity": metadata(root),
            "packages": str(root / "packages"), "driver": str(root / "driver"), "library_dirs": sorted(libraries),
            "versions": manifest["distributions"], "files": len(file_rows), "directories": len(directory_rows),
            "identity_sha256": base.digest_bytes(canonical_bytes({"files": file_rows, "directories": directory_rows}))}


def scan_devices(gpu, nodes, reads):
    unique = set(nodes)
    require(len(unique) == len(nodes) and len(set(reads)) == len(reads), "duplicate device or metadata path")
    numbered = {node for node in unique if GPU_NODE_RE.fullmatch(node)}
    if gpu is None:
        require(not nodes and not reads, "CPU canary does not grant GPU device or metadata access")
    else:
        require(GPU_RE.fullmatch(gpu) and len(numbered) == 1 and CORE_NODES <= unique and
                unique <= CORE_NODES | OPTIONAL_NODES | numbered, "supply one GPU UUID, one numbered device and exact control nodes")
    entropy = Path("/dev/urandom")
    entropy_stat = entropy.lstat()
    require(entropy.resolve(strict=True) == entropy and entropy_stat.st_uid == 0 and
            stat.S_ISCHR(entropy_stat.st_mode) and (os.major(entropy_stat.st_rdev), os.minor(entropy_stat.st_rdev)) == (1, 9),
            "Torch entropy input is not the direct Linux urandom device")
    identities, metadata_files = {}, {}
    for name in sorted(unique):
        path = Path(name)
        details = path.lstat()
        require(path.resolve(strict=True) == path and stat.S_ISCHR(details.st_mode) and details.st_uid == 0,
                f"device path is not a direct root-owned character node: {name}")
        identities[name] = {**metadata(path, details), "major": os.major(details.st_rdev), "minor": os.minor(details.st_rdev)}
    for name in sorted({"/proc/cpuinfo", *reads}):
        path = Path(name)
        require(META_RE.fullmatch(name) and path.resolve(strict=True) == path and
                stat.S_ISREG(path.stat().st_mode) and path.stat().st_uid == 0,
                f"GPU metadata path is outside the direct system-file allowlist: {name}")
        metadata_files[name] = metadata(path)
    return {"gpu_uuid": gpu, "devices": identities, "metadata": metadata_files,
            "entropy_read_only": {str(entropy): {**metadata(entropy, entropy_stat), "major": 1, "minor": 9}}}


def execution_policy(plan):
    application = plan["application"]
    standalone = plan["standalone"]
    require(standalone is not None, "runtime canary requires the pinned standalone interpreter")
    projection = application["projection"]
    gpu = application["gpu"]
    gpu_uuid = gpu["gpu_uuid"]
    packages, driver = projection["packages"], projection["driver"]
    libs = [standalone["library"], driver, *projection["library_dirs"]]
    library_path = os.pathsep.join(libs)
    return {
        "permit": [(path, base.READ | base.READ_DIR) for path in (packages, driver)] +
                  [(path, base.READ | base.WRITE) for path in gpu["devices"]] +
                  [(path, base.READ) for path in (*gpu["metadata"], *gpu["entropy_read_only"])],
        "env": {"LD_LIBRARY_PATH": library_path, "CUDA_VISIBLE_DEVICES": gpu_uuid or "",
                "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
                "CUDA_CACHE_DISABLE": "1", "TORCHDYNAMO_DISABLE": "1"},
        "record": {"packages": packages, "torch_version": projection["versions"]["torch"],
                   "gpu_uuid": gpu_uuid, "asset_manifest_sha256": projection["manifest_sha256"], "library_path": library_path},
    }


def current_gpu_uuid():
    driver = ctypes.CDLL("libcuda.so.1")
    device, count = ctypes.c_int(), ctypes.c_int()
    value = (ctypes.c_ubyte * 16)()
    require(driver.cuInit(0) == 0 and driver.cuDeviceGetCount(ctypes.byref(count)) == 0 and count.value == 1
            and driver.cuDeviceGet(ctypes.byref(device), 0) == 0
            and driver.cuDeviceGetUuid(ctypes.byref(value), device) == 0, "selected CUDA device could not be identified")
    return "GPU-" + str(uuid.UUID(bytes=bytes(value)))


class FreshTorchTemplate:
    """Keep Torch 2.8 AdamW's eager imports compatible with the kernel O_TRUNC guard."""

    def __init__(self, packages, output):
        self.source = packages.parent / TORCH_TEMPLATE_SOURCE
        self.output = output
        self.generated = None

    def find_spec(self, fullname, path=None, target=None):
        if fullname != TORCH_TEMPLATE_MODULE:
            return None
        spec = importlib.machinery.PathFinder.find_spec(fullname, path, target)
        require(spec is not None and isinstance(spec.loader, importlib.machinery.SourceFileLoader)
                and Path(spec.origin) == self.source and file_sha(self.source) == TORCH_TEMPLATE_SHA256,
                "Torch RPC template import is outside the reviewed source")
        self.loader = spec.loader
        spec.loader = self
        return spec

    def create_module(self, spec):
        return None

    def exec_module(self, module):
        def open_fresh(path, mode="r"):
            directory = Path(module.INSTANTIATED_TEMPLATE_DIR_PATH)
            target = Path(path)
            mode_bits = directory.lstat()
            require(directory.parent == self.output and directory.resolve() == directory
                    and stat.S_ISDIR(mode_bits.st_mode) and stat.S_IMODE(mode_bits.st_mode) == 0o700
                    and mode_bits.st_uid == os.geteuid() and target == directory / TORCH_TEMPLATE_OUTPUT
                    and mode in {"r", "w"}, "Torch tried to open an unexpected RPC template")
            if mode == "r":
                return open(target, "r", opener=self.no_symlink)
            handle = open(target, "x", opener=self.no_symlink)
            self.generated = target
            return handle

        module.open = open_fresh
        self.loader.exec_module(module)

    @staticmethod
    def no_symlink(path, flags):
        return os.open(path, flags | os.O_NOFOLLOW)

    def __enter__(self):
        sys.meta_path.insert(0, self)
        return self

    def __exit__(self, *exc_info):
        sys.meta_path.remove(self)
        if self.generated is not None:
            sys.path.remove(str(self.generated.parent))


def synthetic_torch(tests, closure, output, stream):
    import_phase = closure["application"]
    sys.path.append(import_phase["packages"])
    import torch

    packages = Path(import_phase["packages"])
    require(Path(torch.__file__).resolve().is_relative_to(packages) and torch.__version__ == import_phase["torch_version"],
            "Torch did not load from the signed package projection")
    gpu = import_phase["gpu_uuid"]
    device = torch.device("cpu")
    if gpu is not None:
        require(current_gpu_uuid().lower() == gpu.lower(), "runtime CUDA UUID differs from the explicitly allocated GPU")
        device = torch.device("cuda:0")
    phase = tests["role"]
    scoring_args = {}
    if phase == "scoring":
        scoring_args = {"sealed_weight": tests["read"]["sealed_weight"],
                        "prompt": Path(tests["read"]["released_prompt"]).read_bytes()}
    with FreshTorchTemplate(packages, output) as template:
        result = load_sibling(WORKLOAD).run_phase(torch, phase, device, output, stream, **scoring_args)
    if gpu is not None:
        torch.cuda.synchronize(device)
    roots = (packages, Path(closure["standalone_runtime"]["library"]), Path(tests["read"]["code"]).parent)
    for name, module in tuple(sys.modules.items()):
        module_path = getattr(module, "__file__", None)
        if isinstance(module_path, str) and Path(module_path).is_absolute():
            path = Path(module_path)
            require(any(path.is_relative_to(root) for root in roots) or
                    (name == Path(TORCH_TEMPLATE_OUTPUT).stem and path == template.generated),
                    f"module {name} escaped approved import roots")
    post_compute = {
        "prompt": base.denied(lambda: Path(tests["hidden_prompt"]).read_bytes(), {errno.EACCES, errno.ENOENT}),
        "gold": base.denied(lambda: Path(tests["hidden_gold"]).read_bytes(), {errno.EACCES, errno.ENOENT}),
        "ipv4": base.denied(lambda: socket.socket(socket.AF_INET).close(), {errno.EPERM}),
        "unix": base.denied(lambda: socket.socket(socket.AF_UNIX).close(), {errno.EPERM}),
    }
    if phase == "scoring":
        post_compute["sealed_weight_write"] = base.denied(
            lambda: base.file_open(scoring_args["sealed_weight"], os.O_WRONLY), {errno.EACCES, errno.EPERM})
    return {**result, "device": str(device), "gpu_uuid": gpu, "torch": torch.__version__,
            "fresh_rpc_template_sha256": file_sha(template.generated) if template.generated is not None else None,
            "post_compute_denials": post_compute}


def main():
    if len(sys.argv) == 3 and sys.argv[1] == "_enter":
        plan = json.loads(Path(sys.argv[2]).read_bytes())
        base.confine(sys.argv[2], runtime=execution_policy(plan))
        return
    if len(sys.argv) == 4 and sys.argv[1] == "_worker":
        base.worker(json.loads(sys.argv[2]), json.loads(sys.argv[3]), run_application=synthetic_torch)
        return
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker-python", required=True, type=Path)
    parser.add_argument("--staged", required=True, type=Path)
    parser.add_argument("--staged-sha256", required=True)
    parser.add_argument("--uid-start", required=True, type=int)
    parser.add_argument("--parent", type=Path, default=Path("/var/tmp"))
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("--gpu-uuid", help="Use only the assigned full GPU. Omit for CPU.")
    parser.add_argument("--device-node", action="append", default=[])
    parser.add_argument("--read-metadata", action="append", default=[])
    args = parser.parse_args()
    require(os.geteuid() == 0 and not args.receipt.exists(), "trusted custodian and fresh receipt required")
    projection = scan_assets(args.staged, args.staged_sha256)
    gpu = scan_devices(args.gpu_uuid, args.device_node, args.read_metadata)
    if args.gpu_uuid is not None:
        require((Path(projection["driver"]) / "libcuda.so.1").is_file(), "pinned CUDA driver library is missing")
    application = {"launcher": ENTRY, "helpers": {path.name: path.read_bytes() for path in (BASE, WORKLOAD)},
                   "plan": {"projection": projection, "gpu": gpu}}
    receipt = base.run_sentinels(args.uid_start, args.parent, args.worker_python, application=application)
    require(projection == scan_assets(args.staged, args.staged_sha256)
            and gpu == scan_devices(args.gpu_uuid, args.device_node, args.read_metadata),
            "runtime or GPU access policy changed while running the canary")
    receipt.update(type="synthetic_torch_role_canary", access_policy_sha256=file_sha(BASE),
                   workload_sha256=file_sha(WORKLOAD), runtime_projection=projection, gpu_access=gpu)
    encoded = json.dumps(receipt, indent=2, sort_keys=True).encode() + b"\n"
    base.make_file(args.receipt, encoded, 0o444)
    print(base.digest_bytes(encoded))


if __name__ == "__main__":
    main()
