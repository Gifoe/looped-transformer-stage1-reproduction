"""Numerical reductions over model captures. All class coordinates are content IDs."""

import math
from statistics import mean


def require(condition, message):
    if not condition:
        raise ValueError(message)


def schema(value, fields, name):
    require(isinstance(value, dict) and set(value) == set(fields.split()), f"{name}: unexpected fields")
    return value


def number(value, name):
    require(type(value) in (int, float) and math.isfinite(value), f"{name}: expected finite number")
    return float(value)


def positive_int(value, name):
    require(type(value) is int and value > 0, f"{name}: expected positive integer")
    return value


def vector(values, size, name):
    require(isinstance(values, list) and len(values) == size, f"{name}: wrong vector size")
    return [number(value, name) for value in values]


def choose(scores, tie_rule):
    if tie_rule == "first_content":
        return scores.index(max(scores))
    if tie_rule == "last_content":
        return len(scores) - 1 - scores[::-1].index(max(scores))
    raise ValueError("unsupported decoder tie rule")


def log_probabilities(scores):
    maximum = max(scores)
    shifted = [score - maximum for score in scores]
    partition = math.log(math.fsum(math.exp(score) for score in shifted))
    return [score - partition for score in shifted]


def dot(left, right):
    return math.fsum(x * y for x, y in zip(left, right))


def rotation_teacher(rotations, locked_maps, option_count):
    """Softmax in each displayed order, map slots to content, then average."""
    require(isinstance(rotations, list) and len(rotations) == len(locked_maps),
            "teacher: wrong number of rotations")
    totals = [[] for _ in range(option_count)]
    for logits, slot_to_content in zip(rotations, locked_maps):
        for content, logp in zip(slot_to_content, log_probabilities(vector(logits, option_count, "rotation"))):
            totals[content].append(math.exp(logp))
    return [mean(values) for values in totals]


def direction(gradient, optimizer):
    """First AdamW step from zero moments and zero write, with bias corrections."""
    beta1, beta2 = optimizer["beta1"], optimizer["beta2"]
    epsilon, rate = optimizer["epsilon"], optimizer["learning_rate"]
    update = []
    for value in gradient:
        first = (1 - beta1) * value
        # Take the square root before bias correction to avoid squaring tiny gradients.
        root_second = math.sqrt(1 - beta2) * abs(value)
        update.append(-rate * (first / (1 - beta1)) /
                      (root_second / math.sqrt(1 - beta2) + epsilon))
    update_norm = math.hypot(*update)
    unit = [value / update_norm for value in update] if update_norm else [0.0] * len(update)
    return {"gradient_norm": math.hypot(*gradient), "update_norm": update_norm,
            "unit": unit, "zero_direction": update_norm == 0}


def pseudo_objective(teacher, native, config):
    confidence = max(teacher)
    if config["target"] == "rotation_soft":
        target = teacher
    else:
        label = choose(teacher, config["tie_rule"])
        target = [float(index == label) for index in range(len(teacher))]
    if config["floor_rule"] == "drop_below":
        weight = confidence ** config["confidence_power"] if confidence >= config["confidence_floor"] else 0.0
    else:
        weight = max(confidence, config["confidence_floor"]) ** config["confidence_power"]
    return {"target": target, "confidence": confidence, "weight": weight,
            "unweighted_nll": -dot(target, native)}


def aggregate_gradient(rows, config, dimension):
    denominator = len(rows) if config["normalizer"] == "item_count" else math.fsum(
        weight for weight, _ in rows)
    if not denominator:
        return [0.0] * dimension
    return [math.fsum(weight * grad[index] for weight, grad in rows) / denominator
            for index in range(dimension)]


def score_transfer(teacher, native, natural, shuffled, zero_dose_logit_derivative):
    """Derivative is with respect to a multiplier on the locked natural dose, at zero."""
    return {
        "finite": dot(teacher, [after - before for after, before in zip(natural, native)]),
        "matched_shuffled": dot(teacher, [after - before for after, before in zip(shuffled, native)]),
        "first_order": dot(teacher, zero_dose_logit_derivative) -
        dot([math.exp(logp) for logp in native], zero_dose_logit_derivative),
    }


def protocol_gap(teacher, native, metric):
    if metric == "total_variation":
        return 0.5 * math.fsum(abs(q - math.exp(logp)) for q, logp in zip(teacher, native))
    if metric == "teacher_kl":
        return math.fsum(q * (math.log(q) - logp) for q, logp in zip(teacher, native) if q)
    raise ValueError("unsupported protocol-gap metric")


def macro_mean(values_by_protocol):
    return mean(mean(values) for values in values_by_protocol.values())


def policy_keys(scores, fidelity_limit, gap_order):
    """Keys sort descending. Exact ties share rank and 50/50 pair choices."""
    preservation = -scores["fidelity_nats_per_token"]
    feasible = scores["fidelity_nats_per_token"] <= fidelity_limit
    gap = scores["protocol_gap"] if gap_order == "descending" else -scores["protocol_gap"]
    keys = {
        "preservation": [preservation],
        "confidence": [scores["confidence"]],
        "protocol_gap": [gap],
        "optimizer_aware": [scores["optimizer_aware"]],
        "uniform": [0.0],
    }
    for name in ("finite", "matched_shuffled", "first_order"):
        keys[name] = [1, scores[name]] if feasible else [0, preservation]
    return keys
