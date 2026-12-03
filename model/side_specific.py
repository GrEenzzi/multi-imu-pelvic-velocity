"""Height plus ipsilateral lengths using the complete frozen v5 implementation.

The subclass only selects allowed common-prior fields. All layer definitions,
parameter initialization, forward operations and anatomical routes come from
the vendored v5 source. The local mode provides an exact compatibility control
for checking the completed v5 local model and training implementation.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence

from .base import (
    LimbExpertModel as V5LimbExpertModel,
    NODE_NAMES, EXPERT_NAMES, SENSOR_SETS, PRIOR_NAMES, anatomical_route, forward_model,
)


PRIOR_MODES = ("local", "height_local")
COMMON_PRIOR_INDICES = (0,)


class LimbExpertModel(V5LimbExpertModel):
    """Full-network v5 experts with height as the sole common attribute."""

    def __init__(self, sensor_indices: Sequence[int], *, prior_mode="height_local",
                 hidden=64, num_layers=2, dropout=.1, prior_hidden=16,
                 correction_scale=.1, gate_mode="dynamic", fusion="learned"):
        if prior_mode not in PRIOR_MODES:
            raise ValueError("prior_mode must be local or height_local")
        base_mode = "common_local" if prior_mode == "height_local" else "local"
        super().__init__(sensor_indices, prior_mode=base_mode, hidden=hidden,
            num_layers=num_layers, dropout=dropout, prior_hidden=prior_hidden,
            correction_scale=correction_scale, gate_mode=gate_mode, fusion=fusion)
        self.prior_mode = prior_mode
        if prior_mode == "height_local":
            self.common_fields.zero_()
            self.common_fields[0] = True


def build_model(config: Mapping) -> LimbExpertModel:
    if not isinstance(config, Mapping) or not isinstance(config.get("model"), Mapping):
        raise ValueError("config must contain a model mapping")
    options = dict(config["model"])
    if options.pop("family", None) != "height_local_experts":
        raise ValueError("only family='height_local_experts' is implemented")
    allowed = {"prior_mode", "hidden", "num_layers", "dropout", "prior_hidden",
               "correction_scale", "gate_mode", "fusion"}
    if set(options) - allowed:
        raise ValueError("unknown model options " + ", ".join(sorted(set(options) - allowed)))
    if "sensor_indices" not in config:
        raise ValueError("sensor_indices are required")
    return LimbExpertModel(config["sensor_indices"], **options)
