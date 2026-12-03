"""Frozen v11 families and the matched TRAIN-mean B control.

The inherited modules keep their original names and initialization order. The
forward path follows the vendored v5 implementation, with additions only before
the expert encoder or at the prior correction gate. Every expert retains the
common Pelvis1--4 reference velocity target.
"""
from __future__ import annotations

from collections.abc import Mapping
import hashlib

import torch
from torch import Tensor, nn

from .base import _binary_mask
from .side_specific import (
    LimbExpertModel as FrozenExpertModel,
    forward_model, NODE_NAMES, EXPERT_NAMES, SENSOR_SETS, PRIOR_NAMES,
    COMMON_PRIOR_INDICES, anatomical_route,
)


MODULE_SEED = 2026111601
EXPERT_OPTIONS = {
    "prior_mode", "hidden", "num_layers", "dropout", "prior_hidden",
    "correction_scale", "gate_mode", "fusion",
}


def parameter_hashes(model: nn.Module) -> dict[str, str]:
    """Hash individual parameters for the paired initialization audit."""
    result = {}
    for name, parameter in model.named_parameters():
        value = parameter.detach().cpu().contiguous()
        digest = hashlib.sha256()
        digest.update(str(value.dtype).encode())
        digest.update(str(tuple(value.shape)).encode())
        digest.update(value.view(torch.uint8).numpy().tobytes())
        result[name] = digest.hexdigest()
    return result


class FeasibilityExpertModel(FrozenExpertModel):
    """Preserve common parameters while adding one controlled intervention."""

    def __init__(self, sensor_indices, *, observation_conditioning=False,
                 prior_information=True, early_prior_values=None,
                 module_seed=MODULE_SEED, **options):
        if observation_conditioning and early_prior_values is not None:
            raise ValueError("The two interventions are separate experiment arms")
        if early_prior_values not in (None, "individual", "train_mean"):
            raise ValueError("Unknown early_prior_values")
        if not isinstance(prior_information, bool):
            raise ValueError("prior_information must be boolean")
        if not prior_information and not observation_conditioning:
            raise ValueError("The no-prior arm requires the observation gate")
        if isinstance(module_seed, bool) or not isinstance(module_seed, int):
            raise ValueError("module_seed must be an integer")
        if tuple(sensor_indices) != tuple(range(7)):
            raise ValueError("The pilot requires all seven anatomical nodes in order")
        super().__init__(sensor_indices, **options)
        self.prior_information = prior_information
        self.early_prior_values = early_prior_values
        self.module_seed = module_seed
        self.observation_gate = None
        self.early_film = None

        # New layers are CPU-initialized using an isolated CPU stream. Using
        # the CPU generator directly avoids reseeding any CUDA generator.
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(module_seed)
            if observation_conditioning:
                self.observation_gate = nn.Linear(14, 1, bias=False)
                nn.init.zeros_(self.observation_gate.weight)
            if early_prior_values is not None:
                prior_width = self.global_prior[0].out_features
                self.early_film = nn.Sequential(
                    nn.Linear(2 * prior_width, 16), nn.SiLU(),
                    nn.Linear(16, 2 * self.hidden),
                )
                nn.init.zeros_(self.early_film[-1].weight)
                nn.init.zeros_(self.early_film[-1].bias)

    def _encode_prior(self, prior: Tensor, prior_mask: Tensor) -> Tensor:
        if not self.prior_information:
            prior = torch.zeros_like(prior)
            prior_mask = torch.zeros_like(prior_mask)
        return super()._encode_prior(prior, prior_mask)

    def encode_early_prior(self, prior: Tensor, prior_mask: Tensor) -> Tensor:
        """Use the same encoders, with zero values only on the mean arm."""
        if self.early_prior_values is None:
            raise ValueError("This model has no early-prior branch")
        values = torch.zeros_like(prior) if self.early_prior_values == "train_mean" else prior
        return self._encode_prior(values, prior_mask)

    def forward(self, x: Tensor, observation_mask: Tensor, prior: Tensor,
                prior_mask: Tensor) -> dict[str, Tensor]:
        if x.ndim != 4 or x.shape[-2:] != (len(self.sensor_indices), 6):
            raise ValueError("x must have shape [batch,time,configured_nodes,6]")
        batch, steps, nodes, _ = x.shape
        if batch < 1 or steps < 1:
            raise ValueError("empty batch/time axes are unsupported")
        if observation_mask.shape != x.shape[:3]:
            raise ValueError("observation_mask shape mismatch")
        if prior.shape != (batch, 8) or prior_mask.shape != (batch, 8):
            raise ValueError("prior/prior_mask must have shape [batch,8]")
        if not x.is_floating_point() or not prior.is_floating_point():
            raise ValueError("x and prior must be floating-point tensors")
        if any(value.device != x.device for value in (observation_mask, prior, prior_mask)):
            raise ValueError("all inputs must share one device")
        if prior.dtype != x.dtype:
            raise ValueError("x and prior must have the same dtype before autocast")
        observed = _binary_mask(observation_mask, "observation_mask")
        clean = torch.where(observed[..., None], x, torch.zeros_like(x))
        if not bool(torch.isfinite(clean).all()):
            raise ValueError("available x contains NaN or Inf")
        encoded_prior = self._encode_prior(prior, prior_mask)
        temporal_input = torch.cat((clean, observed[..., None].to(x.dtype)), dim=-1)
        temporal_input = temporal_input.permute(0, 2, 1, 3).reshape(batch * nodes, steps, 7)
        temporal, _ = self.temporal(temporal_input)
        temporal = temporal.reshape(batch, nodes, steps, self.hidden).permute(0, 2, 1, 3)
        features = temporal + self.body_embedding(self.node_indices)[None, None]
        features = torch.where(observed[..., None], features, torch.zeros_like(features))
        global_features = features.sum(dim=2) / observed.sum(dim=2, keepdim=True).clamp_min(1).to(features.dtype)
        member_mask = observed[:, :, None, :] & self.group_membership[None, None]
        local_features = (features[:, :, None] * member_mask[..., None].to(features.dtype)).sum(dim=3)
        local_features = local_features / member_mask.sum(dim=3, keepdim=True).clamp_min(1).to(features.dtype)
        expert_available = (observed[:, :, None, :] & self.availability_membership[None, None]).any(dim=-1)

        early_diagnostics = {}
        if self.early_film is not None:
            early_prior = self.encode_early_prior(prior, prior_mask)
            scale, shift = self.early_film(early_prior).chunk(2, dim=-1)
            early_scale = (0.1 * torch.tanh(scale))[:, None].expand_as(local_features)
            early_shift = (0.1 * torch.tanh(shift))[:, None].expand_as(local_features)
            local_features = (1 + early_scale) * local_features + early_shift
            local_features = torch.where(expert_available[..., None], local_features,
                                         torch.zeros_like(local_features))
            early_diagnostics = dict(
                early_scale=torch.where(expert_available[..., None], early_scale, torch.zeros_like(early_scale)),
                early_shift=torch.where(expert_available[..., None], early_shift, torch.zeros_like(early_shift)),
            )

        expert_features = self.expert_encoder(torch.cat((local_features,
            global_features[:, :, None].expand(-1, -1, 3, -1)), dim=-1))
        prior_features = encoded_prior[:, None].expand(-1, steps, -1, -1)
        conditioned = torch.cat((expert_features, prior_features), dim=-1)
        raw_correction = self.correction_scale * torch.tanh(self.correction_head(conditioned))
        gate_features = expert_features if self.gate_mode == "dynamic" else torch.zeros_like(expert_features)
        gate_logit = self.gate_head(torch.cat((gate_features, prior_features), dim=-1))
        observation_logit = torch.zeros_like(gate_logit)
        if self.observation_gate is not None:
            missing = observed.to(x.dtype) - 1
            global_pattern = missing[:, :, None].expand(-1, -1, 3, -1)
            local_pattern = global_pattern * self.group_membership[None, None].to(x.dtype)
            observation_logit = self.observation_gate(torch.cat((global_pattern, local_pattern), dim=-1))
            gate_logit = gate_logit + observation_logit
        gate = torch.sigmoid(gate_logit)
        correction = gate * raw_correction
        base_expert_velocity = self.velocity_head(expert_features)
        expert_velocity = base_expert_velocity + correction
        if self.fusion == "learned":
            logits = self.fusion_head(torch.cat((expert_features, expert_velocity), dim=-1)).squeeze(-1).float()
        else:
            logits = torch.zeros_like(expert_available, dtype=torch.float32)
        available = expert_available.any(dim=-1)
        logits = logits.masked_fill(~expert_available, -torch.inf)
        logits = torch.where(available[..., None], logits, torch.zeros_like(logits))
        weights = torch.softmax(logits, dim=-1)
        weights = torch.where(expert_available, weights, torch.zeros_like(weights))
        safe_expert_velocity = torch.where(expert_available[..., None], expert_velocity, torch.zeros_like(expert_velocity))
        velocity = (weights[..., None].to(expert_velocity.dtype) * safe_expert_velocity).sum(dim=2)
        velocity = torch.where(available[..., None], velocity, torch.full_like(velocity, torch.nan))
        expert_velocity = torch.where(expert_available[..., None], expert_velocity,
                                      torch.full_like(expert_velocity, torch.nan))
        base_expert_velocity = torch.where(expert_available[..., None], base_expert_velocity,
                                          torch.full_like(base_expert_velocity, torch.nan))
        return dict(
            velocity=velocity, available=available, expert_velocity=expert_velocity,
            expert_available=expert_available, fusion_weights=weights,
            base_expert_velocity=base_expert_velocity,
            expert_features=torch.where(expert_available[..., None], expert_features,
                                        torch.zeros_like(expert_features)),
            correction=torch.where(expert_available[..., None], correction, torch.zeros_like(correction)),
            gate=torch.where(expert_available[..., None], gate, torch.zeros_like(gate)),
            observation_gate_logit=torch.where(expert_available[..., None], observation_logit,
                                              torch.zeros_like(observation_logit)),
            **early_diagnostics,
        )


class TrainMeanExpertModel(FrozenExpertModel):
    """B's exact architecture, with active anthropometric values fixed at zero.

    The intervention lives at the model encoder entry and therefore applies in
    TRAIN, clean selection VAL, trajectory monitoring and final inference. The
    five active standardized values become their TRAIN mean; availability and
    anatomical routes remain exactly the caller's values. No layer, parameter
    or persistent buffer is introduced, and original B state dicts load strictly.
    """

    def _encode_prior(self, prior: Tensor, prior_mask: Tensor) -> Tensor:
        active = ((self.common_fields & self.use_common)
                  | (self.route.any(dim=0) & self.use_local))
        values = torch.where(active[None], torch.zeros_like(prior), prior)
        return super()._encode_prior(values, prior_mask)


def build_model(config: Mapping) -> nn.Module:
    """Construct one frozen family or one of the two registered interventions."""
    if not isinstance(config, Mapping) or not isinstance(config.get("model"), Mapping):
        raise ValueError("config must contain a model mapping")
    options = dict(config["model"])
    family = options.pop("family", None)
    extra_options = {
        "height_local_experts": set(),
        "train_mean_experts": set(),
        "availability_gated_experts": {"prior_information", "module_seed"},
        "early_film_experts": {"early_prior_values", "module_seed"},
    }
    if family not in extra_options:
        raise ValueError("Unknown model family " + str(family))
    unknown = set(options) - EXPERT_OPTIONS - extra_options[family]
    if unknown:
        raise ValueError("Unknown model options " + ", ".join(sorted(unknown)))
    if "sensor_indices" not in config:
        raise ValueError("sensor_indices are required")
    indices = config["sensor_indices"]
    if family == "height_local_experts":
        return FrozenExpertModel(indices, **options)
    if family == "train_mean_experts":
        if options.get('prior_mode', 'height_local') != 'height_local':
            raise ValueError('The matched mean control requires the five-field height/local route')
        return TrainMeanExpertModel(indices, **options)
    if family == "availability_gated_experts":
        return FeasibilityExpertModel(indices, observation_conditioning=True, **options)
    options.setdefault("early_prior_values", "individual")
    return FeasibilityExpertModel(indices, **options)
