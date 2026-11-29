"""Verify the Round 1 read-margin receipt on CPU. No model outcomes are used."""

import hashlib
import json
import math
from pathlib import Path
from statistics import median

import torch


ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "round1_paper" / "evidence"
ASSETS = ROOT / "natural_gate_followup"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify():
    capture_path = EVIDENCE / "CAPTURE.json"
    check_path = EVIDENCE / "INDEPENDENT_CHECK.json"
    checkpoint_path = ASSETS / "assets" / "checkpoints" / "FixW_MeanMu_2048.pt"
    capture = json.loads(capture_path.read_bytes())
    check = json.loads(check_path.read_bytes())
    lock = capture["lock"]
    assert sha(check_path) == "8da6d08016b77c8f7d082ff07b592667c1e80b9f6b406a84f150505cd8bfa2e4"
    assert sha(capture_path) == check["inputs"]["CAPTURE.json"]
    assert sha(checkpoint_path) == lock["assets"]["controller_sha256"]
    assert sha(ROOT / "causal" / "read_scalar.py") == lock["code_sha256"]
    assert sha(ASSETS / "reference" / "minimal.py") == lock["assets"]["minimal_source_sha256"]
    assert (lock["depth"], lock["hook_call"], lock["assets"]["hidden_dtype"]) == (4, 3, "torch.bfloat16")
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    assert checkpoint["arch"]["kind"] == "linear" and checkpoint["arch"]["rank"] == 1
    cap = checkpoint["arch"]["bound"]
    assert cap == check["canonical_scalar"] == 0.45
    read, write = (checkpoint["state"][key].flatten() for key in ("encode.weight", "out.weight"))
    dim = read.numel()
    assert dim == write.numel() == 2048 and read.dtype == write.dtype == torch.float32
    read_norm, write_norm = (math.hypot(*axis.tolist()) for axis in (read, write))
    product = read_norm * write_norm

    rows = capture["features"]
    assert len(rows) == len({r["id"] for r in rows}) == check["n_capture"] == 658
    assert all(r["saturated"] and r["uncapped"] > cap for r in rows)
    assert all(r["predictor_position"] == r["token_length"] - 1 for r in rows)
    limiting = min(rows, key=lambda r: r["uncapped"])
    minimum = limiting["uncapped"]
    assert minimum == check["min_uncapped"]
    discrepancy = max(abs(r["scalar"] - cap) for r in rows)
    assert discrepancy == check["max_extracted_distance_from_cap"]

    # See the arithmetic assumptions and derivation in READ_AXIS_INVARIANCE.md.
    q, eps, rho = 2**-7, 2**-23, 0.001
    ops = 2 * dim + 4
    gamma = ops * eps / (1 - ops * eps)
    dot_error = q + (1 + q) * gamma
    scale_factor = (1 + rho) / (1 - rho) * (1 + eps) ** 2
    # Absolute allowance for products with subnormal components flushed to zero.
    tiny = 1e-25

    def lower(captured):
        return captured / scale_factor - product * dot_error - tiny

    def angular_radius(value):
        return math.degrees(math.acos(cap / product) - math.acos(value / product))

    lower_min = lower(minimum)
    angles = [angular_radius(lower(r["uncapped"])) for r in rows]
    min_norm = min(r["norm"] for r in rows)
    receiver_rms = min_norm / ((1 + rho) * math.sqrt(dim))
    assert receiver_rms > 0.44 and receiver_rms * cap > 0.19

    # Conservative sufficient margins for entering the active cap branch again.
    kernel_lower = (1 - q) ** 2 * (1 - eps) ** 8 * (1 - rho) / (1 + rho)
    euclidean_gate = kernel_lower * (
        lower_min - 0.15 * write_norm - (read_norm + 0.15) * write_norm * dot_error - tiny
    )
    at_ten_degrees = product * math.cos(math.acos(lower_min / product) + math.radians(10))
    rotation_gate = kernel_lower * (at_ten_degrees - product * dot_error - tiny)
    assert euclidean_gate > cap and rotation_gate > cap
    return dict(
        n=len(rows), limiting_id=limiting["id"], read_norm=read_norm, write_norm=write_norm,
        min_uncapped=minimum, max_uncapped=max(r["uncapped"] for r in rows),
        min_recipient_norm=min_norm, min_receiver_rms_lower=receiver_rms,
        max_extracted_cap_error=discrepancy, nominal_euclidean=(minimum - cap) / write_norm,
        nominal_angle_deg=angular_radius(minimum), nominal_positive_scaling=cap / minimum,
        guarded_min_uncapped=lower_min, guarded_euclidean=(lower_min - cap) / write_norm,
        guarded_angle_deg_min_median_max=[min(angles), median(angles), max(angles)],
        guarded_positive_scaling=cap / lower_min, rerun_ratio_lower_at_radius_015=euclidean_gate,
        rerun_ratio_lower_at_angle_10deg=rotation_gate,
    )


if __name__ == "__main__":
    print(json.dumps(verify(), indent=2))
