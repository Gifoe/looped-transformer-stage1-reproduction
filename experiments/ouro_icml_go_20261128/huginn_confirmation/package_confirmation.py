"""Build a reproducible Huginn confirmation bundle without frozen model weights."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path
import tarfile


ROOT = Path(__file__).resolve().parent


def digest(path):
    hash_value = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            hash_value.update(block)
    return hash_value.hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    files = json.loads((ROOT / "ARTIFACTS.json").read_text(encoding="utf-8"))
    for name, signature in files.items():
        if digest(ROOT / name) != signature:
            raise ValueError(f"Changed package artifact: {name}")
    top = ("ARTIFACTS.json", "README.md", "run_huginn_confirmation.py", "recover_mmlu.py", "package_confirmation.py")
    with a.output.open("xb") as target:
        with gzip.GzipFile(filename="", mode="wb", fileobj=target, compresslevel=6, mtime=0) as archive:
            with tarfile.open(fileobj=archive, mode="w", format=tarfile.USTAR_FORMAT) as tar:
                for name in sorted((*files, *top)):
                    item = ROOT / name
                    member = tarfile.TarInfo(f"huginn_confirmation/{name}")
                    member.mode, member.size = 0o644, item.stat().st_size
                    with item.open("rb") as stream:
                        tar.addfile(member, stream)
    signature = digest(a.output)
    with a.output.with_name(a.output.name + ".sha256").open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(f"{signature}  {a.output.name}\n")
    print(signature, a.output.stat().st_size, a.output)


if __name__ == "__main__":
    main()
