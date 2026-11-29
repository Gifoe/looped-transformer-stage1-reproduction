"""Stage the exact Weste Torch runtime dependency closure without project data."""

from argparse import ArgumentParser
from collections import deque
from hashlib import file_digest
import importlib.metadata as metadata
import json
from pathlib import Path, PurePosixPath
import shutil
import stat

from packaging.markers import default_environment
from packaging.requirements import Requirement
from packaging.utils import canonicalize_name


REQUESTED = ("torch==2.8.0+cu128", "transformers==4.55.4", "numpy", "accelerate", "safetensors")
DRIVER_SONAMES = ("libcuda.so.1", "libnvidia-ptxjitcompiler.so.1", "libnvidia-ml.so.1")


def dependency_closure(sources):
    available = {}
    for path in sources:
        for dist in metadata.distributions(path=[str(path)]):
            available.setdefault(canonicalize_name(dist.metadata["Name"]), dist)
    wanted = deque(map(Requirement, REQUESTED))
    selected = {}
    environment = {**default_environment(), "extra": ""}
    while wanted:
        requirement = wanted.popleft()
        if requirement.marker and not requirement.marker.evaluate(environment):
            continue
        name = canonicalize_name(requirement.name)
        dist = available.get(name)
        if dist is None or not requirement.specifier.contains(dist.version, prereleases=True):
            raise ValueError(f"Missing pinned Weste dependency {requirement}")
        if name not in selected:
            selected[name] = dist
            wanted.extend(map(Requirement, dist.requires or []))
    return selected


def digest(path):
    with path.open("rb") as fp:
        return file_digest(fp, "sha256").hexdigest()


def stage_packages(distributions, sources, package_dir):
    owners = {}
    for package, dist in sorted(distributions.items()):
        if not dist.files:
            raise ValueError(f"Wheel has no concrete installed inventory: {package}")
        for known in sorted(dist.files, key=str):
            key = PurePosixPath(str(known))
            if (key.is_absolute() or ".." in key.parts or "__pycache__" in key.parts or
                    key.suffix in {".pyc", ".pth"} or key.name in {"direct_url.json", "sitecustomize.py"}):
                continue
            origin = dist.locate_file(known).resolve(strict=True)
            if not origin.is_file() or not any(origin.is_relative_to(source) for source in sources):
                raise ValueError(f"Installed package path escapes its staged wheel: {package}/{key.name}")
            target = package_dir / key
            if target.exists():
                if digest(target) != digest(origin):
                    raise ValueError(f"Different packages declare conflicting bytes: {key}")
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(origin, target)
                target.chmod(0o444)
            owners.setdefault(key.as_posix(), []).append(package)
    return owners


def stage(args):
    output = args.destination
    if output.parent != Path("/var/tmp") or output.name != "ouro-prospective-torch-v1":
        raise ValueError("Choose the dedicated Weste runtime projection")
    sources = [args.transformers.resolve(strict=True), args.site.resolve(strict=True)]
    distributors = dependency_closure(sources)
    output.mkdir(mode=0o755)
    package_dir, driver_dir = output / "packages", output / "driver"
    package_dir.mkdir(mode=0o755)
    driver_dir.mkdir(mode=0o755)
    owners = stage_packages(distributors, sources, package_dir)
    for name in DRIVER_SONAMES:
        original = (args.driver / name).resolve(strict=True)
        if not original.is_relative_to(args.driver.resolve(strict=True)) or not original.is_file():
            raise ValueError(f"Unexpected driver library path: {name}")
        path = driver_dir / name
        shutil.copyfile(original, path)
        path.chmod(0o444)

    files = {}
    for path in sorted(output.rglob("*")):
        info = path.stat(follow_symlinks=False)
        if (info.st_uid != 0 or info.st_mode & 0o022 or path.is_symlink() or
                (stat.S_ISREG(info.st_mode) and info.st_nlink != 1)):
            raise ValueError("The installed Weste runtime has a writable alias")
        if path.is_file():
            rel = path.relative_to(output).as_posix()
            files[rel] = {"sha256": digest(path), "bytes": info.st_size}
            if rel.startswith("packages/"):
                files[rel]["declared_by"] = owners[rel.removeprefix("packages/")]
    result = {
        "scope": "exact wheel closure plus NVIDIA driver libraries; no scientific inputs",
        "distributions": {name: dist.version for name, dist in sorted(distributors.items())},
        "files": files,
    }
    path = output / "STAGED.json"
    with path.open("x", encoding="utf-8", newline="\n") as fp:
        json.dump(result, fp, sort_keys=True, separators=(",", ":"))
        fp.write("\n")
    path.chmod(0o444)
    print(json.dumps({"distribution_count": len(distributors), "files": len(files),
                      "bytes": sum(row["bytes"] for row in files.values()), "sha256": digest(path)}))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("site", "transformers", "driver", "destination"):
        parser.add_argument("--" + name, required=True, type=Path)
    stage(parser.parse_args())
