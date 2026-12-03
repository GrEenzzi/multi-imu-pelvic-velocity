"""Architecture entry points for the matched experimental arms."""

from .broadcast import LimbExpertModel as Broadcast
from .secondary import FeasibilityExpertModel, TrainMeanExpertModel
from .side_specific import LimbExpertModel as Local


class HeightOnly(Local):
    def _encode_prior(self, prior, prior_mask):
        values=prior.clone()
        values[...,4:8]=0
        return super()._encode_prior(values,prior_mask)

def build_model(arm="A", *, seed=11):
    """Initialize a study architecture on CPU. No weights or data are loaded.

    The caller sets torch.manual_seed for the ordinary network parameters.
    Seed selects the separate initialization stream of the early modulation layer.
    """
    nodes = tuple(range(7))
    options = dict(prior_mode="height_local", hidden=64, num_layers=2, dropout=0.1,
                   prior_hidden=16, correction_scale=0.1, gate_mode="dynamic", fusion="learned")
    if arm in ("A", "B"):
        return Local(nodes, **options)
    if arm == "H":
        return HeightOnly(nodes, **options)
    if arm == "G":
        return Broadcast(nodes, prior_values="individual", prior_routing="global", **options)
    if arm == "B_mean":
        return TrainMeanExpertModel(nodes, **options)
    if arm in ("E_person", "E_mean"):
        streams = {11: 2026111601, 23: 20261117023, 37: 20261117037}
        if seed not in streams:
            raise ValueError("The reported early-conditioning seeds are 11, 23, and 37")
        values = "individual" if arm == "E_person" else "train_mean"
        return FeasibilityExpertModel(nodes, early_prior_values=values, module_seed=streams[seed], **options)
    raise ValueError(f"Unknown study arm: {arm}")
