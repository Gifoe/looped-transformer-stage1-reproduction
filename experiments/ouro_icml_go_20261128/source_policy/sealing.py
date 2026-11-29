"""Canonical records and byte-for-byte checks for independently published SHA-256 locks."""

import hashlib
import json
import os
import re
import tempfile
from datetime import datetime
from pathlib import Path

from .observables import require, schema


def digest(value, name):
    require(isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value), f"{name}: invalid SHA-256")
    return value


def canonical(value):
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
            + "\n").encode("utf-8")


def canonical_digest(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def implementation_digest():
    directory = Path(__file__).resolve().parent
    names = ("__init__.py", "__main__.py", "custody.py", "decision.py", "fidelity.py", "forecast.py",
             "observables.py", "outcomes.py", "sealing.py", "ouro_model.py", "ouro_capture.py", "ouro_fit.py",
             "ouro_runtime.py", "ouro_score.py", "common_cap.py", "common_cap_binding.py", "error_budget.py",
             "outcome_proxy_evidence.py", "outcome_proxy_capture.py")
    return canonical_digest({
        name: hashlib.sha256((directory / name).read_bytes()).hexdigest() for name in names
    })


def reject_duplicates(pairs):
    result = {}
    for key, value in pairs:
        require(key not in result, f"JSON: duplicate key {key}")
        result[key] = value
    return result


def reject_constant(value):
    raise ValueError(f"JSON: invalid numeric constant {value}")


def read_json(path, expected_digest):
    raw = Path(path).read_bytes()
    require(hashlib.sha256(raw).hexdigest() == digest(expected_digest, str(path)), f"{path}: SHA-256 mismatch")
    return json.loads(raw.decode("utf-8"), object_pairs_hook=reject_duplicates, parse_constant=reject_constant)


def resolve(root, relative):
    require(isinstance(relative, str) and relative and not Path(relative).is_absolute(), "relative artifact path required")
    root = Path(root).resolve()
    path = (root / relative).resolve()
    require(path.is_relative_to(root) and path != root, f"artifact escaped its root: {relative}")
    return path


def artifact(root, ref):
    artifact_commitment(ref)
    return resolve(root, ref["path"]), digest(ref["sha256"], ref["path"])


def artifact_commitment(ref):
    schema(ref, "path sha256", "artifact reference")
    relative = ref["path"]
    require(isinstance(relative, str) and relative and not Path(relative).is_absolute() and
            not Path(relative).drive and ".." not in Path(relative).parts and Path(relative).parts,
            "relative artifact path required")
    digest(ref["sha256"], relative)


def read_artifact(root, ref):
    return read_json(*artifact(root, ref))


def sha_file(path):
    actual = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            actual.update(block)
    return actual.hexdigest()


def file_ref(root, relative):
    return {"path": relative, "sha256": sha_file(resolve(root, relative))}


def verify_artifact(root, ref):
    path, expected = artifact(root, ref)
    require(sha_file(path) == expected, f"{path}: SHA-256 mismatch")


def publish(path, record):
    """Publish atomically and refuse replacement, including on concurrent retries."""
    path = Path(path)
    data = canonical(record)
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.link(temporary, path)
    finally:
        os.unlink(temporary)
    return hashlib.sha256(data).hexdigest()


def timestamp(value, name):
    require(isinstance(value, str) and re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d(?:\.\d{1,6})?Z", value),
            f"{name}: expected a UTC timestamp ending in Z")
    return datetime.fromisoformat(value[:-1] + "+00:00")
