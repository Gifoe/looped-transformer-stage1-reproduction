"""Tiny deterministic canary workload. Can run under CPU-only PyTorch."""

import hashlib
import json


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def run_phase(torch, phase, device, output, stream, *, sealed_weight=None, prompt=None):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    data = torch.tensor([[1., 0.5], [-2., 1.], [0.25, 1.5]], device=device)
    wanted = torch.tensor([0.5, -1., 0.75], device=device)

    def write_result(value):
        stream.write(json.dumps(value, sort_keys=True, separators=(",", ":")).encode())

    if phase == "selection":
        trial = torch.tensor([0.125, -0.25], device=device, requires_grad=True)
        loss = (data.mv(trial) - wanted).square().mean()
        loss.backward()
        require(trial.grad is not None and torch.isfinite(trial.grad).all() and torch.count_nonzero(trial.grad) == 2,
                "synthetic selector gradient failed")
        result = {"loss": float(loss.detach()), "gradient": trial.grad.detach().cpu().tolist()}
        write_result(result)
        return result

    if phase == "scoring":
        checkpoint = torch.load(sealed_weight, map_location="cpu", weights_only=True)
        require(checkpoint["step"] == 4, "scorer did not receive the completed sealed checkpoint")
        encoded = hashlib.sha256(prompt).digest()
        features = torch.tensor([encoded[0] / 256, encoded[1] / 256], device=device)
        with torch.no_grad():
            score = features.dot(checkpoint["weight"].to(device))
        require(torch.isfinite(score), "blind synthetic score is nonfinite")
        result = {"step": checkpoint["step"], "score": float(score)}
        write_result(result)
        return result

    require(phase in ("fitting", "fit_resume"), "unknown canary phase")

    def new_fit():
        weight = torch.tensor([0.125, -0.25], device=device, requires_grad=True)
        return weight, torch.optim.AdamW([weight], lr=0.05, foreach=False, fused=False)

    def update(weight, optimizer, steps):
        for _ in range(steps):
            optimizer.zero_grad(set_to_none=True)
            loss = (data.mv(weight) - wanted).square().mean()
            loss.backward()
            optimizer.step()

    weight, optimizer = new_fit()
    if phase == "fit_resume":
        checkpoint = torch.load(output / "synthetic-fit.bin", map_location="cpu", weights_only=True)
        require(checkpoint["step"] == 2, "synthetic fitting cursor is wrong")
        with torch.no_grad():
            weight.copy_(checkpoint["weight"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        update(weight, optimizer, 2)
        fresh, fresh_optimizer = new_fit()
        update(fresh, fresh_optimizer, 4)
        require(torch.equal(weight, fresh) and all(torch.equal(optimizer.state[weight][key],
                fresh_optimizer.state[fresh][key]) for key in optimizer.state[weight]),
                "restored fit differs from uninterrupted reference")
        step = 4
    else:
        update(weight, optimizer, 2)
        step = 2
    torch.save({"step": step, "weight": weight.detach().cpu(), "optimizer": optimizer.state_dict()}, stream)
    return {"step": step, "weight": weight.detach().cpu().tolist(), "resume_matches_uninterrupted": step == 4}
