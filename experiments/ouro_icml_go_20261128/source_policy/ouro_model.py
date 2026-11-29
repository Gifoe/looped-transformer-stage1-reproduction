"""Pinned Ouro K4 execution and the archived clipped, fixed-read controller."""

import string
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import torch
from torch.nn import functional as F

from .fidelity import ARTICLE_TARGETS, OURO_MODEL_SHA, OURO_PAD_ID, OURO_TOKENIZER_SHA, stored_token_ids
from .observables import number, positive_int, require, schema
from .sealing import canonical_digest, verify_artifact


MODEL_REVISION = "574fa66cb8bf5abdc979642d01cf2b79b16bfab1"
MODEL_SHA = OURO_MODEL_SHA
READ_CHECKPOINT_SHA = "031cdc280bf88993ebd5d448ed41d3217b1aa13fe4b23844f0495407ea63d4d6"
READ_AXIS_SHA = "19222e62ee0765d702fa523db1bbef4aa37d541545b217c8b62735f990859d78"
MODEL_FILES = {
    "config.json": "ce9cc13da41591b8b4deca053d7dfee06424c0228628ee862ea86d725bc163f3",
    "configuration_ouro.py": "950443e32929047aa08d02abad2e1888bc1914b3db988d3d675f70787f65dafb",
    "modeling_ouro.py": "c5c68fbb368ce2909c257ae2afc50719be8c91539333d3295e19312c4316f413",
    "special_tokens_map.json": "55087bb8409060d9cb0f80495e34f4e0d8a84f68a799a6b0cab3132be0aae319",
    "tokenizer_config.json": "7e010da95d71b0fa1aa809552922c74cc1dd98d628f21ba39ca6c35aa18d5d91",
    "tokenizer.json": OURO_TOKENIZER_SHA,
    "merges.txt": "0b54e8aa4e53d5383e2e4bc635a56b43f9647f7b13832d5d9ecd8f82dac4f510",
    "vocab.json": "7b9de3f47796abf8d00ab96be299fea0dc9afdf1827f34e7e0b9fb44593efe5c",
    "model.safetensors": MODEL_SHA,
}
DEPTH, HOOK_CALL, CAP = 4, 3, 0.45
MASK = {"site": "norm_pre_hook", "norm_call": HOOK_CALL, "depth": DEPTH, "bound": CAP,
        "letter": "last_prompt_predictor", "continuation": "answer_predictors", "fidelity": "next_token_predictors"}
MASK_SHA = canonical_digest(MASK)


def verify_tokenizer_archive(model_dir):
    for name, expected in MODEL_FILES.items():
        if name != "model.safetensors":
            verify_artifact(model_dir, {"path": name, "sha256": expected})


def verify_ouro_archive(model_dir, read_checkpoint):
    """Verify every model/code/tokenizer byte before allowing the local model to import."""
    model_dir = Path(model_dir)
    # A local snapshot may contain metadata, but extra executable/config or weight
    # files could change what from_pretrained imports or what it treats as the checkpoint.
    require({path.name for path in model_dir.iterdir()} == set(MODEL_FILES),
            "Ouro snapshot must contain exactly the nine signed files")
    verify_tokenizer_archive(model_dir)
    verify_artifact(model_dir, {"path": "model.safetensors", "sha256": MODEL_SHA})
    read_checkpoint = Path(read_checkpoint)
    verify_artifact(read_checkpoint.parent, {"path": read_checkpoint.name, "sha256": READ_CHECKPOINT_SHA})
    controller = torch.load(read_checkpoint, weights_only=True, map_location="cpu")
    require(controller["arch"] == {"kind": "linear", "rank": 1, "bound": CAP, "fixed": False},
            "read axis came from an unexpected pilot controller")
    read = controller["state"]["encode.weight"].float().flatten()
    require(read.shape == (2048,) and canonical_digest(read.tolist()) == READ_AXIS_SHA,
            "incorrect pilot mean read axis")
    return read


def load_ouro(model_dir, read_checkpoint, model_lock, environment):
    import transformers

    require(model_lock == {"architecture": "ouro-1.4b-base", "checkpoint_sha256": MODEL_SHA,
                           "read_axis_sha256": READ_AXIS_SHA, "mask_sha256": MASK_SHA,
                           "depth": DEPTH, "write_dimension": 2048}, "runtime requires the exact signed Ouro Base")
    schema(environment, "torch transformers device dtype attention", "runtime environment")
    require(torch.__version__ == environment["torch"] and transformers.__version__ == environment["transformers"] == "4.55.4",
            "runtime library versions differ from the signed environment")
    device = torch.device(environment["device"])
    require(device.type in ("cpu", "cuda") and (device.type != "cuda" or device.index is not None),
            "lock one exact CPU or indexed CUDA device")
    require(environment["dtype"] == "bfloat16", "production requires the pilot BF16 backbone")
    read = verify_ouro_archive(model_dir, read_checkpoint)
    model = transformers.AutoModelForCausalLM.from_pretrained(
        model_dir, trust_remote_code=True, local_files_only=True, use_safetensors=True, torch_dtype=torch.bfloat16,
        device_map={"": str(device)}, attn_implementation=environment["attention"],
    )
    tokenizer = transformers.AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    require(model.config.hidden_size == 2048 and model.config.num_hidden_layers == 24 and
            model.model.total_ut_steps == DEPTH and model.config._attn_implementation == environment["attention"],
            "Ouro archive loaded an unexpected decoder geometry or attention backend")
    return model.requires_grad_(False).eval(), tokenizer, read.to(device)


def clipped_delta(hidden, read, write):
    """Exact forward operation order of the frozen Minimal linear controller."""
    intermediate = F.linear(hidden, read.view(1, -1))
    raw = F.linear(intermediate, write.view(-1, 1))
    rms_hidden = hidden.square().mean(-1, keepdim=True).clamp_min(1e-12).sqrt()
    rms_delta = raw.square().mean(-1, keepdim=True).clamp_min(1e-12).sqrt()
    return raw * (CAP * rms_hidden / rms_delta).clamp_max(1.0)


def donor_delta(hidden, original, write, supplied):
    """Exchange the actual post-cap normalized scalar, preserving recipient residuals."""
    norms = torch.linalg.vector_norm(hidden, dim=-1)
    require(bool(torch.isfinite(norms).all() and (norms > 0).all()), "invalid active receiver state")
    write_norm = torch.linalg.vector_norm(write)
    if write_norm == 0:
        require(supplied is None or not any(supplied), "zero write received an invalid donor operand")
        return original, original.new_zeros(len(hidden))
    unit = write / write_norm
    scalar = (original @ unit) / norms
    require(bool(torch.isfinite(scalar).all() and (scalar.abs() <= CAP + 1e-5).all()), "natural operand exceeds pilot cap")
    if supplied is None:
        return original, scalar
    replacement = original.new_tensor(supplied)
    require(replacement.shape == scalar.shape and
            bool(torch.isfinite(replacement).all() and (replacement.abs() <= CAP + 1e-5).all()),
            "incompatible donor scalar")
    shift = replacement - scalar
    modified = torch.where(shift[:, None] == 0, original, original + (norms * shift)[:, None] * unit)
    return modified, scalar


def template(value, fields, name):
    require(isinstance(value, str), f"{name}: expected a template")
    for _, field, spec, conversion in string.Formatter().parse(value):
        require(field is None or field in fields and not (spec or conversion), f"{name}: unsupported placeholder")
    return value


@dataclass(frozen=True)
class Branch:
    tokens: tuple
    predictors: tuple
    targets: tuple
    token_ids_sha256: str | None = None


@dataclass(frozen=True)
class Candidate:
    branches: tuple
    letters: tuple
    denominators: tuple

    @property
    def operand_shape(self):
        return tuple(len(branch.predictors) for branch in self.branches)


class Formatter:
    """Compile locked text templates using the byte-pinned tokenizer."""

    def __init__(self, tokenizer, formatting, packing):
        schema(formatting, "version formats source probe outcome fidelity_overflow", "formatter")
        require(formatting["version"] == 1, "unsupported formatter version")
        require(formatting["fidelity_overflow"] in ("error", "head", "tail"), "invalid fidelity overflow")
        require(isinstance(formatting["formats"], dict) and formatting["formats"], "no candidate formats")
        for name, spec in formatting["formats"].items():
            schema(spec, "mode prompt option_row option_separator continuation labels normalization overflow", name)
            require(spec["mode"] in ("letter", "continuation"), f"{name}: unsupported candidate mode")
            template(spec["prompt"], {"text", "options"}, name)
            template(spec["option_row"], {"label", "choice"}, name)
            template(spec["continuation"], {"label", "choice"}, name)
            require(isinstance(spec["option_separator"], str), f"{name}: invalid option separator")
            labels = spec["labels"]
            require(isinstance(labels, list) and len(labels) == 10 and all(isinstance(x, str) and x for x in labels)
                    and len(set(labels)) == 10, f"{name}: provide ten unique ordered slot labels")
            require(spec["normalization"] in ("sum", "token_mean", "character_mean"), f"{name}: invalid normalization")
            require(spec["mode"] != "letter" or spec["normalization"] == "sum",
                    f"{name}: single-token letter scorer uses raw letter logits")
            require(spec["overflow"] in ("error", "left"), f"{name}: invalid overflow rule")
        for role in ("source", "probe", "outcome"):
            require(isinstance(formatting[role], dict) and formatting[role], f"{role}: missing format map")
            for selection in formatting[role].values():
                fields = "candidate" if role == "outcome" else "candidate teacher"
                schema(selection, fields, f"{role} format selection")
                require(all(name in formatting["formats"] for name in selection.values()),
                        f"{role}: unknown candidate format")
        self.tokenizer = tokenizer
        self.formatting = formatting
        self.packing = packing

    def encode(self, text):
        return tuple(self.tokenizer.encode(text, add_special_tokens=False))

    def candidate(self, item, role, group, order=None, teacher=False):
        roles = self.formatting[role]
        require(group in roles, f"{role}: no locked format for {group}")
        selection = roles[group]
        name = selection["teacher" if teacher else "candidate"]
        spec = self.formatting["formats"][name]
        options = item["choices"]
        shown = options if order is None else [options[index] for index in order]
        paired = list(zip(spec["labels"][:len(shown)], shown, strict=True))
        option_rows = [spec["option_row"].format(label=label, choice=choice) for label, choice in paired]
        prompt = spec["prompt"].format(text=item["text"], options=spec["option_separator"].join(option_rows))
        prefix = self.encode(prompt)
        require(prefix, "empty candidate prompt")
        branches, labels, denominator = [], [], []
        for label, choice in paired:
            response = spec["continuation"].format(label=label, choice=choice)
            joined = self.encode(prompt + response)
            require(joined[:len(prefix)] == prefix and len(joined) > len(prefix),
                    f"{item['id']}: candidate continuation changed prefix tokenization")
            suffix = joined[len(prefix):]
            if spec["mode"] == "letter":
                require(len(suffix) == 1, f"{item['id']}: letter continuation must encode exactly one token")
                labels.append(suffix[0])
                continue
            encoded_prefix = self.fit_prefix(prefix, len(suffix) - 1, spec, item["id"])
            predictors = tuple(range(len(encoded_prefix) - 1, len(encoded_prefix) - 1 + len(suffix)))
            branches.append(Branch(encoded_prefix + suffix[:-1], predictors, suffix))
            norms = {"sum": 1, "token_mean": len(suffix), "character_mean": len(response.strip())}
            denominator.append(positive_int(norms[spec["normalization"]], "candidate denominator"))
        if labels:
            require(len(set(labels)) == len(labels), f"{item['id']}: duplicate letter tokens")
            encoded_prefix = self.fit_prefix(prefix, 0, spec, item["id"])
            branches.append(Branch(encoded_prefix, (len(encoded_prefix) - 1,), ()))
        return Candidate(tuple(branches), tuple(labels), tuple(denominator))

    def fit_prefix(self, prefix, extra, spec, item_id):
        available = self.packing["maximum_sequence_length"] - extra
        require(available > 0, f"{item_id}: answer consumes the entire token window")
        if len(prefix) > available:
            require(spec["overflow"] == "left", f"{item_id}: candidate exceeds the locked token window")
            prefix = prefix[-available:]
        return prefix

    def fidelity(self, item):
        if "token_ids" in item:
            require(self.formatting["fidelity_overflow"] == "error" and
                    self.packing["maximum_sequence_length"] >= ARTICLE_TARGETS and
                    self.packing["pad_token_id"] == OURO_PAD_ID, "stored fidelity requires its signed no-truncation packing")
            tokens = stored_token_ids(item)
            return Branch(tuple(tokens[:-1]), tuple(range(ARTICLE_TARGETS)), tuple(tokens[1:]),
                          canonical_digest(tokens))
        encoded = self.encode(item["text"])
        limit = self.packing["maximum_sequence_length"] + 1
        if len(encoded) > limit:
            side = self.formatting["fidelity_overflow"]
            require(side != "error", f"{item['id']}: fidelity example exceeds the locked token window")
            encoded = encoded[:limit] if side == "head" else encoded[-limit:]
        require(len(encoded) >= 2, f"{item['id']}: fidelity sequence requires at least two tokens")
        return Branch(encoded[:-1], tuple(range(len(encoded) - 1)), encoded[1:])


def batch_work(branches):
    return DEPTH * len(branches) * max(len(branch.tokens) for branch in branches)


class OuroRankOne:
    def __init__(self, model, read, packing):
        self.model = model.eval().requires_grad_(False)
        self.device = next(model.parameters()).device
        self.read = read.detach().to(device=self.device, dtype=torch.float32)
        self.packing = packing
        self.meter = defaultdict(lambda: {"padded_token_loops": 0, "cpu_seconds": 0.0, "gpu_seconds": 0.0})

    def zeros(self, grad=False):
        return torch.zeros_like(self.read, requires_grad=grad)

    def check_batch(self, branches):
        require(branches and max(len(branch.tokens) for branch in branches) <= self.packing["maximum_sequence_length"]
                and batch_work(branches) <= self.packing["maximum_padded_token_loops_per_forward"],
                "packed forward exceeds a signed limit")

    def forward(self, branches, write=None, *, dose=1.0, donors=None, record_operand=False, tag=None):
        self.check_batch(branches)
        require(donors is None or (dose == 1 and write is not None), "donor exchange requires the full dose")
        cpu_start = time.process_time()
        cuda_timing = tag is not None and self.device.type == "cuda"
        if cuda_timing:
            gpu_start, gpu_end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            gpu_start.record(torch.cuda.current_stream(self.device))
        width = max(len(branch.tokens) for branch in branches)
        data = torch.full((len(branches), width), self.packing["pad_token_id"], device=self.device, dtype=torch.long)
        attention = torch.zeros_like(data)
        rows, positions = [], []
        for index, branch in enumerate(branches):
            data[index, :len(branch.tokens)] = torch.tensor(branch.tokens, device=self.device, dtype=torch.long)
            attention[index, :len(branch.tokens)] = 1
            rows.extend([index] * len(branch.predictors))
            positions.extend(branch.predictors)
        row_index, position_index = [torch.tensor(axis, device=self.device, dtype=torch.long) for axis in (rows, positions)]
        core = self.model.model
        require(core.total_ut_steps == DEPTH, "Ouro depth changed")
        count, operand = 0, None

        def edit(_, args):
            nonlocal count, operand
            count += 1
            if count != HOOK_CALL or write is None:
                return None
            hidden = args[0]
            selected = hidden[row_index, position_index].float()
            delta = clipped_delta(selected, self.read, write)
            if record_operand or donors is not None:
                delta, calculated = donor_delta(selected, delta, write, donors)
                if record_operand:
                    operand = calculated.detach().cpu().tolist()
            changed = (selected + dose * delta).to(hidden.dtype)
            return (hidden.index_put((row_index, position_index), changed), *args[1:])

        hook = core.norm.register_forward_pre_hook(edit)
        try:
            _, states, _ = core(input_ids=data, attention_mask=attention, use_cache=False)
            require(count == len(states) == DEPTH, "unexpected Ouro norm or recurrence count")
            state = states[-1][row_index, position_index]
            chunks = state.split(self.packing["head_chunk_size"])
            logits = [self.model.lm_head(chunk).float() for chunk in chunks]
        finally:
            hook.remove()
        if tag is not None:
            entry = self.meter[tag]
            entry["padded_token_loops"] += batch_work(branches)
            if cuda_timing:
                gpu_end.record(torch.cuda.current_stream(self.device))
                gpu_end.synchronize()
                entry["gpu_seconds"] += gpu_start.elapsed_time(gpu_end) / 1000.0
            entry["cpu_seconds"] += time.process_time() - cpu_start
        return logits, operand

    def candidates(self, requests, write=None, *, dose=1.0, donors=None, record_operand=False, tag=None):
        branches = [branch for request in requests for branch in request.branches]
        logits, operand = self.forward(
            branches, write, dose=dose, donors=donors, record_operand=record_operand, tag=tag
        )
        packed = torch.cat(logits)
        scores, offset = [], 0
        for request in requests:
            if request.letters:
                scores.append(packed[offset, list(request.letters)])
                offset += 1
                continue
            item = []
            for branch, denominator in zip(request.branches, request.denominators, strict=True):
                stop = offset + len(branch.targets)
                truth = torch.tensor(branch.targets, device=self.device, dtype=torch.long)
                predicted = F.log_softmax(packed[offset:stop], dim=-1).gather(-1, truth[:, None]).squeeze(-1)
                item.append(predicted.sum() / denominator)
                offset = stop
            scores.append(torch.stack(item))
        return scores, operand

    def next_token_nll(self, branch, write=None, tag=None):
        logits, _ = self.forward([branch], write, tag=tag)
        truth = torch.tensor(branch.targets, device=self.device, dtype=torch.long)
        values, offset = [], 0
        for scores in logits:
            end = offset + len(scores)
            values.append(F.cross_entropy(scores, truth[offset:end], reduction="sum"))
            offset = end
        return float(torch.stack(values).sum().detach().cpu())


def validate_packing(packing):
    schema(packing, "maximum_sequence_length maximum_padded_token_loops_per_forward "
           "head_chunk_size pad_token_id effective_batch microbatch_size gradient_clip snapshot_every", "packing")
    for key, value in packing.items():
        if key == "gradient_clip":
            require(value is None or number(value, key) > 0, "invalid gradient clipping")
        elif key == "pad_token_id":
            require(type(value) is int and value >= 0, "invalid padding token")
        else:
            positive_int(value, key)
    require(packing["microbatch_size"] <= packing["effective_batch"], "microbatch exceeds effective batch")
    return packing
