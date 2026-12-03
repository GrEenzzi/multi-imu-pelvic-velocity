"""Causal limb experts with small anthropometric velocity corrections.

Every expert estimates the SAME normalized Pelvis1--4 reference-point velocity.
The left/right outputs are not velocities of their own limbs. The three experts
have shared trainable encoders and heads; only their observation groups differ.
The input and output normalization is fitted on TRAIN people outside this module.

The four modes form a common/local anthropometric information factorial.
Common fields are height, mass, and sex. Local fields are the ipsilateral thigh
and shank lengths. Every mode uses the same encoders and fixed anatomical route.
The mode controls only which individual values and availability masks enter
those encoders. Total leg length is excluded in every mode. Learned fusion
weights and gates are contribution coefficients.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
import math

import torch
from torch import Tensor, nn


NODE_NAMES = ("pelvis", "thigh_left", "thigh_right", "shank_left",
              "shank_right", "foot_left", "foot_right")
EXPERT_NAMES = ("pelvis", "left_chain", "right_chain")
SENSOR_SETS = {"S1": (0,), "S3F": (0, 5, 6), "S3S": (0, 3, 4), "S7": tuple(range(7))}
PRIOR_NAMES = ("height", "mass", "sex", "leg_length", "thigh_left",
               "thigh_right", "shank_left", "shank_right")
PRIOR_MODES = ("none", "common", "local", "common_local")
COMMON_PRIOR_INDICES = (0, 1, 2)


def _positive_integer(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _binary_mask(mask: Tensor, name: str) -> Tensor:
    if mask.dtype == torch.bool:
        return mask
    if not bool(torch.isfinite(mask).all()) or not bool(((mask == 0) | (mask == 1)).all()):
        raise ValueError(f"{name} must contain finite zero/one values")
    return mask.bool()


def anatomical_route() -> Tensor:
    """Fixed route shared by every arm; pelvis has no local length fields."""
    route = torch.zeros(3, 8, dtype=torch.bool)
    route[1, 4] = route[1, 6] = True
    route[2, 5] = route[2, 7] = True
    return route


class LimbExpertModel(nn.Module):
    """Shared causal encoders, pelvis-velocity experts, and bounded corrections.

    Side expert availability requires at least one observed ipsilateral sensor
    at the current time. A pelvis-only observation never creates two additional
    side experts. When a side sensor is available, observed pelvis features may
    join its local pool. All experts additionally receive pooled global motion.

    Correction heads predict normalized velocity residuals, bounded per axis by
    ``correction_scale`` before a sigmoid gate. Their final layer is initialized
    close to zero. The fusion scorer consumes dynamic features and the corrected
    velocity, so prior influence on fusion also passes through this small path.
    This initialization does not guarantee non-degradation after training.
    """

    uses_window_mean = False
    inference_timing = "causal"
    expert_supervision = "pelvis_velocity"

    def __init__(self, sensor_indices: Sequence[int], *, prior_mode: str = "none",
                 hidden: int = 64, num_layers: int = 2, dropout: float = .1,
                 prior_hidden: int = 16, correction_scale: float = .1,
                 gate_mode: str = "dynamic", fusion: str = "learned"):
        super().__init__()
        if prior_mode not in PRIOR_MODES:
            raise ValueError("unknown prior_mode")
        if gate_mode not in {"dynamic", "static"}:
            raise ValueError("unknown gate_mode")
        if fusion not in {"learned", "uniform"}:
            raise ValueError("unknown fusion mode")
        indices = tuple(sensor_indices)
        if (not indices or len(set(indices)) != len(indices)
                or any(isinstance(i, bool) or not isinstance(i, int) or i not in range(7) for i in indices)):
            raise ValueError("sensor_indices must be distinct integer anatomical IDs in [0, 6]")
        hidden = _positive_integer(hidden, "hidden")
        num_layers = _positive_integer(num_layers, "num_layers")
        prior_hidden = _positive_integer(prior_hidden, "prior_hidden")
        if not math.isfinite(float(dropout)) or not 0 <= dropout < 1:
            raise ValueError("dropout must lie in [0,1)")
        if not math.isfinite(float(correction_scale)) or not 0 <= correction_scale <= 1:
            raise ValueError("correction_scale must lie in [0,1]")
        self.sensor_indices = indices
        self.prior_mode = prior_mode
        self.use_common = prior_mode in ("common", "common_local")
        self.use_local = prior_mode in ("local", "common_local")
        self.hidden = hidden
        self.correction_scale = float(correction_scale)
        self.gate_mode = gate_mode
        self.fusion = fusion
        self.register_buffer("node_indices", torch.tensor(indices, dtype=torch.long), persistent=False)
        groups = ((0,), (0, 1, 3, 5), (0, 2, 4, 6))
        availability_groups = ((0,), (1, 3, 5), (2, 4, 6))
        self.register_buffer("group_membership", torch.tensor(
            [[i in group for i in indices] for group in groups]), persistent=False)
        self.register_buffer("availability_membership", torch.tensor(
            [[i in group for i in indices] for group in availability_groups]), persistent=False)
        self.register_buffer("route", anatomical_route(), persistent=False)
        common_fields = torch.zeros(8, dtype=torch.bool)
        common_fields[list(COMMON_PRIOR_INDICES)] = True
        self.register_buffer("common_fields", common_fields, persistent=False)

        self.temporal = nn.LSTM(7, hidden, num_layers=num_layers, batch_first=True,
                                dropout=dropout if num_layers > 1 else 0., bidirectional=False)
        self.body_embedding = nn.Embedding(7, hidden)
        # The exact same expert encoder and velocity head process all 3 groups.
        self.expert_encoder = nn.Sequential(nn.Linear(2 * hidden, hidden), nn.SiLU(),
                                             nn.Linear(hidden, hidden), nn.LayerNorm(hidden))
        self.velocity_head = nn.Sequential(nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, 3))
        self.global_prior = nn.Sequential(nn.Linear(16, prior_hidden), nn.SiLU())
        self.routed_prior = nn.Sequential(nn.Linear(24, prior_hidden), nn.SiLU())
        conditioned_width = hidden + 2 * prior_hidden
        self.correction_head = nn.Sequential(nn.Linear(conditioned_width, prior_hidden), nn.SiLU(),
                                             nn.Linear(prior_hidden, 3))
        self.gate_head = nn.Sequential(nn.Linear(conditioned_width, prior_hidden), nn.SiLU(),
                                       nn.Linear(prior_hidden, 1))
        self.fusion_head = nn.Sequential(nn.Linear(hidden + 3, prior_hidden), nn.SiLU(),
                                         nn.Linear(prior_hidden, 1))
        nn.init.normal_(self.correction_head[-1].weight, mean=0., std=1e-3)
        nn.init.zeros_(self.correction_head[-1].bias)
        nn.init.constant_(self.gate_head[-1].bias, -2.)

    def _encode_prior(self, prior: Tensor, prior_mask: Tensor) -> Tensor:
        allowed_fields = ((self.common_fields & self.use_common)
                          | (self.route.any(dim=0) & self.use_local))
        # Mask disallowed availability before validation. Ignored values and
        # even nonfinite ignored masks cannot convey individual information.
        selected_mask = torch.where(allowed_fields[None], prior_mask, torch.zeros_like(prior_mask))
        available = _binary_mask(selected_mask, "prior_mask")
        values = torch.where(available, prior, torch.zeros_like(prior))
        if not bool(torch.isfinite(values).all()):
            raise ValueError("available prior contains NaN or Inf")
        common_available = available & self.common_fields[None]
        common_values = torch.where(common_available, values, torch.zeros_like(values))
        global_input = torch.cat((common_values, common_available.to(prior.dtype)), dim=-1)
        global_features = self.global_prior(global_input)[:, None].expand(-1, 3, -1)
        selected = available[:, None] & self.route[None]
        local_values = torch.where(selected, values[:, None], torch.zeros_like(values[:, None]))
        local_input = torch.cat((local_values, selected.to(prior.dtype),
            self.route[None].expand(len(prior), -1, -1).to(prior.dtype)), dim=-1)
        return torch.cat((global_features, self.routed_prior(local_input)), dim=-1)

    def forward(self, x: Tensor, observation_mask: Tensor, prior: Tensor,
                prior_mask: Tensor) -> dict[str, Tensor]:
        """Return normalized velocities and explicit current-time availability.

        Shapes: x[B,T,N,6], observation_mask[B,T,N], prior/prior_mask[B,8].
        Unavailable expert velocities and all-unavailable final velocities are
        NaN; fusion coefficients and corrections for unavailable experts are 0.
        Historical observed input may influence later recurrent states. Missing
        numerical input is ignored before arithmetic, including NaN/Inf padding.
        """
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
        expert_features = self.expert_encoder(torch.cat((local_features,
            global_features[:, :, None].expand(-1, -1, 3, -1)), dim=-1))
        prior_features = encoded_prior[:, None].expand(-1, steps, -1, -1)
        conditioned = torch.cat((expert_features, prior_features), dim=-1)
        raw_correction = self.correction_scale * torch.tanh(self.correction_head(conditioned))
        gate_features = expert_features if self.gate_mode == "dynamic" else torch.zeros_like(expert_features)
        gate = torch.sigmoid(self.gate_head(torch.cat((gate_features, prior_features), dim=-1)))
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
        expert_velocity = torch.where(expert_available[..., None], expert_velocity, torch.full_like(expert_velocity, torch.nan))
        base_expert_velocity = torch.where(expert_available[..., None], base_expert_velocity,
                                          torch.full_like(base_expert_velocity, torch.nan))
        return dict(velocity=velocity, available=available, expert_velocity=expert_velocity,
                    expert_available=expert_available, fusion_weights=weights,
                    base_expert_velocity=base_expert_velocity,
                    expert_features=torch.where(expert_available[..., None], expert_features,
                                                torch.zeros_like(expert_features)),
                    correction=torch.where(expert_available[..., None], correction, torch.zeros_like(correction)),
                    gate=torch.where(expert_available[..., None], gate, torch.zeros_like(gate)))


def forward_model(model: nn.Module, x: Tensor, observation_mask: Tensor, prior: Tensor,
                  prior_mask: Tensor, dt: Tensor | None = None) -> dict[str, Tensor]:
    """Forward a causal model through the common evaluation interface."""
    return model(x, observation_mask, prior, prior_mask)


def build_model(config: Mapping) -> LimbExpertModel:
    """Build from a run config with ``sensor_indices`` and a ``model`` mapping."""
    if not isinstance(config, Mapping) or not isinstance(config.get("model"), Mapping):
        raise ValueError("config must contain a model mapping")
    options = dict(config["model"])
    if options.pop("family", None) != "limb_experts":
        raise ValueError("only family='limb_experts' is implemented")
    allowed = {"prior_mode", "hidden", "num_layers", "dropout", "prior_hidden",
               "correction_scale", "gate_mode", "fusion"}
    if set(options) - allowed:
        raise ValueError("unknown model options: " + ", ".join(sorted(set(options) - allowed)))
    if "sensor_indices" not in config:
        raise ValueError("sensor_indices are required")
    return LimbExpertModel(config["sensor_indices"], **options)
