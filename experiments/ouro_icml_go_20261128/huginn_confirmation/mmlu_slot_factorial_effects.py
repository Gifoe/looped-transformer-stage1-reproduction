"""Estimate factor energies from completed, aligned crossed-layout Huginn score blocks."""

from dataclasses import dataclass

import numpy as np

from mmlu_slot_factorial import SLOTS, factors, require


@dataclass(frozen=True)
class Effects:
    letter: np.ndarray
    position: np.ndarray
    content: np.ndarray
    residual: np.ndarray
    total: np.ndarray
    letter_profile: np.ndarray
    position_profile: np.ndarray


def scores_by_content(scores):
    """Return the last axis in original option-content order for each of the 16 layouts."""
    scores = np.asarray(scores, dtype=np.float64)
    require(scores.ndim == 4 and scores.shape[1:] == (4, 4, 4) and np.isfinite(scores).all(),
            "Expected finite label scores for every question and all sixteen layouts")
    reordered = np.empty_like(scores)
    for content_rot in SLOTS:
        for label_rot in SLOTS:
            for _, content, label in factors(content_rot, label_rot):
                reordered[:, content_rot, label_rot, content] = scores[:, content_rot, label_rot, label]
    return reordered


def decompose(left, right):
    """Use score axis order question, content rotation, label rotation, response letter."""
    left = np.asarray(left, dtype=np.float64)
    right = np.asarray(right, dtype=np.float64)
    require(left.shape == right.shape and left.ndim == 4 and left.shape[1:] == (4, 4, 4) and len(left) and
            np.isfinite(left).all() and np.isfinite(right).all(), "The paired sixteen-layout score blocks differ")
    delta = right - left
    delta -= delta.mean(axis=3, keepdims=True)
    cube = np.empty_like(delta)
    for content_rot in SLOTS:
        for label_rot in SLOTS:
            for position, content, label in factors(content_rot, label_rot):
                cube[:, position, content, label] = delta[:, content_rot, label_rot, label]
    position = cube.mean(axis=(2, 3))
    content = cube.mean(axis=(1, 3))
    letter = cube.mean(axis=(1, 2))
    residual = cube - position[:, :, None, None] - content[:, None, :, None] - letter[:, None, None, :]
    pos_energy = np.square(position).mean(axis=1)
    content_energy = np.square(content).mean(axis=1)
    letter_energy = np.square(letter).mean(axis=1)
    residual_energy = np.square(residual).mean(axis=(1, 2, 3))
    total_energy = np.square(cube).mean(axis=(1, 2, 3))
    require(np.allclose(pos_energy + content_energy + letter_energy + residual_energy, total_energy,
                        atol=1e-12, rtol=1e-12), "Orthogonal energy decomposition failed")
    return Effects(letter_energy, pos_energy, content_energy, residual_energy, total_energy, letter, position)


def paired_primary(effects, subjects):
    """Bootstrap original questions within each of the 57 registered subjects."""
    subjects = np.asarray(subjects)
    contrast = effects.letter - effects.position
    require(subjects.shape == contrast.shape and len(contrast) == 684 and np.isfinite(contrast).all(),
            "Primary analysis requires 684 paired questions")
    levels, counts = np.unique(subjects, return_counts=True)
    require(len(levels) == 57 and np.all(counts == 12), "Primary analysis requires twelve questions per subject")
    rng = np.random.Generator(np.random.PCG64(261128574))
    samples = np.zeros(20_000, dtype=np.float64)
    for subject in levels:
        group = contrast[subjects == subject]
        indices = rng.integers(len(group), size=(len(samples), len(group)))
        samples += group[indices].mean(axis=1)
    samples /= len(levels)
    return {"signed_mean_nats_squared": float(contrast.mean()),
            "percentile_95_ci_nats_squared": np.quantile(samples, [.025, .975]).tolist(),
            "resampling_unit": "question_block_within_subject", "bootstrap_draws": len(samples), "seed": 261128574}
