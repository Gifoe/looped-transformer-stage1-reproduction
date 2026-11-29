"""Predictor capture at the archived Raven K32 pre-core receiver."""

from dataclasses import dataclass
import math

import torch

from huginn_confirmation.vendor.huginn_control import receiver

from .observables import require
from .ouro_model import clipped_delta, donor_delta
from .sealing import canonical_digest


HUGINN_DEPTH = 32


@dataclass(frozen=True)
class DonorOperand:
    predictor_counts: tuple[int, ...]
    values: tuple[float, ...]
    recipe_sha256: str


@dataclass(frozen=True)
class HuginnCapture:
    logits: torch.Tensor
    recurrence: tuple[int, ...]
    receiver_before: torch.Tensor | None
    natural_operand: DonorOperand | None


class HuginnFinalCore:
    """Run one fixed, uncached Raven batch with a caller-supplied fixed read axis."""

    def __init__(self, model, read):
        config = model.config
        require(config.model_type == "huginn_raven" and config.mean_recurrence == HUGINN_DEPTH
                and (len(model.transformer.prelude), len(model.transformer.core_block),
                     len(model.transformer.coda)) == (2, 4, 2)
                and config.injection_type == "linear" and config.state_init == "like-init"
                and config.test_time_noise == 0, "expected archived Raven recurrence geometry")
        self.model = model
        self.device = next(model.parameters()).device
        require(self.device.type in {"cpu", "cuda"}, "receiver needs CPU or one CUDA device")
        self.width = config.n_embd
        self._check_vector(read, "fixed read")
        require(bool(read.ne(0).any()), "fixed read must be nonzero")
        self._read = read.detach().clone()
        self._read_sha256 = canonical_digest(self._read.cpu().tolist())

    def _check_vector(self, value, name):
        require(isinstance(value, torch.Tensor) and value.shape == (self.width,)
                and value.device == self.device and value.dtype == torch.float32
                and bool(torch.isfinite(value).all()), f"{name} must be a finite receiver-width FP32 vector")

    def _predictor_index(self, tokens, lengths, predictors):
        config = self.model.config
        require(isinstance(tokens, torch.Tensor) and tokens.ndim == 2 and tokens.numel() > 0
                and tokens.device == self.device and tokens.dtype == torch.long,
                "expected a nonempty packed long-token batch on the model device")
        rows, width = tokens.shape
        require(len(lengths) == len(predictors) == rows
                and all(type(length) is int and 0 < length <= width for length in lengths)
                and max(lengths) == width and width <= config.block_size, "invalid packed sequence lengths")
        require(type(config.pad_token_id) is int and 0 <= config.pad_token_id < config.vocab_size,
                "Raven requires its native padding ID")
        lengths_tensor = tokens.new_tensor(lengths)
        padding = torch.arange(width, device=self.device)[None, :] >= lengths_tensor[:, None]
        require(bool(((tokens >= 0) & (tokens < config.vocab_size)).all())
                and torch.equal(tokens.eq(config.pad_token_id), padding), "expected native right-padding and valid token IDs")
        batch, positions, counts = [], [], []
        for row, (length, selected) in enumerate(zip(lengths, predictors, strict=True)):
            require(bool(selected) and all(type(pos) is int and 0 <= pos < length for pos in selected)
                    and len(set(selected)) == len(selected), "predictors must be unique non-padding positions per row")
            batch.extend([row] * len(selected))
            positions.extend(selected)
            counts.append(len(selected))
        return (tokens.new_tensor(batch), tokens.new_tensor(positions)), tuple(counts)

    def forward(self, tokens, lengths, predictors, *, seed, write=None, dose=1.0, donor=None,
                capture_receiver=False, record_operand=False):
        require(type(seed) is int and 0 <= seed < 2 ** 63, "seed must be a nonnegative signed-64-bit integer")
        require(not self.model.training and not self.model.gradient_checkpointing
                and all(not param.requires_grad for param in self.model.parameters())
                and "core_block_forward" not in vars(self.model),
                "Raven must be frozen, in eval mode, unpatched and without gradient checkpointing")
        index, counts = self._predictor_index(tokens, lengths, predictors)
        tensor_dose = isinstance(dose, torch.Tensor)
        if tensor_dose:
            require(dose.device == self.device and dose.dtype == torch.float32 and dose.shape in ((), (sum(counts),))
                    and bool(torch.isfinite(dose).all() and (dose.abs() <= 1).all()),
                    "tensor dose must be FP32, scalar or per predictor, finite and in [-1, 1]")
            scale = dose[..., None] if dose.ndim else dose
        else:
            require(type(dose) in (int, float) and math.isfinite(dose) and abs(dose) <= 1,
                    "scalar dose must be finite and in [-1, 1]")
            scale = dose
        if write is None:
            require(donor is None and not record_operand and not tensor_dose and dose == 1,
                    "dose changes and operand operations require a write")
        else:
            self._check_vector(write, "write")
        recipe = None
        if donor is not None or record_operand:
            require(not tensor_dose and dose == 1, "matched donor operations require the full natural scalar dose")
            recipe = canonical_digest({"read_sha256": self._read_sha256, "write": write.detach().cpu().tolist()})
        if donor is not None:
            require(isinstance(donor, DonorOperand) and donor.predictor_counts == counts
                    and len(donor.values) == sum(counts), "donor predictor geometry differs from recipient")
            require(donor.recipe_sha256 == recipe, "donor fixed read or write differs from recipient")

        before, natural = None, None

        def control(hidden):
            nonlocal before, natural
            if capture_receiver:
                before = hidden.detach().clone()
            if write is None:
                return torch.zeros_like(hidden)
            delta = clipped_delta(hidden, self._read, write)
            if donor is not None or record_operand:
                delta, operand = donor_delta(hidden, delta, write, None if donor is None else donor.values)
                if record_operand:
                    natural = DonorOperand(counts, tuple(operand.detach().cpu().tolist()), recipe)
            return scale * delta

        differentiable = torch.is_grad_enabled() and write is not None and (
            write.requires_grad or (tensor_dose and dose.requires_grad))
        split = (HUGINN_DEPTH - 1, 1) if differentiable else (HUGINN_DEPTH, 0)
        details = dict(return_logits=True, return_latents=False, return_head=False, return_stats=False)
        head = self.model.lm_head.register_forward_pre_hook(lambda _, args: (args[0][index],))
        devices = [] if self.device.type == "cpu" else [self.device.index]
        try:
            with torch.random.fork_rng(devices=devices):
                if self.device.type == "cpu":
                    torch.random.default_generator.manual_seed(seed)
                else:
                    with torch.cuda.device(self.device):
                        torch.cuda.manual_seed(seed)
                with receiver(self.model, HUGINN_DEPTH, index, control if write is not None or capture_receiver else None) as seen:
                    model_output = self.model(input_ids=tokens, num_steps=split, output_details=details, use_cache=False)
            require(seen == list(range(HUGINN_DEPTH)) and model_output.past_key_values is None,
                    "unexpected native K32 recurrence trace or cache")
        finally:
            head.remove()
        return HuginnCapture(model_output.logits, tuple(seen), before, natural)
