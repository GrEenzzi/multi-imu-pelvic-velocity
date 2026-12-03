"""Single-factor ablations of the frozen v8 height/local expert network."""
from collections.abc import Mapping

import torch

from .side_specific import (
    LimbExpertModel as HeightLocalModel,
    forward_model, NODE_NAMES, EXPERT_NAMES, SENSOR_SETS, PRIOR_NAMES,
    PRIOR_MODES, COMMON_PRIOR_INDICES, anatomical_route,
)


class LimbExpertModel(HeightLocalModel):
    """Keep every parameter while controlling measured values and routing.

    Priors are standardized with TRAIN-only statistics before this module.
    The TRAIN mean is therefore the zero vector. Availability and anatomical
    identities retain their original semantics in the mean-value arm.
    """

    def __init__(self, sensor_indices, *, prior_values='individual',
                 prior_routing='local', **options):
        if prior_values not in ('individual', 'train_mean'):
            raise ValueError('Unknown prior value policy')
        if prior_routing not in ('local', 'global'):
            raise ValueError('Unknown prior routing policy')
        super().__init__(sensor_indices, **options)
        self.prior_values = prior_values
        self.prior_routing = prior_routing
        if prior_routing == 'global':
            self.route.zero_()
            self.route[:, [4, 5, 6, 7]] = True

    def _encode_prior(self, prior, prior_mask):
        if self.prior_values == 'train_mean':
            prior = torch.zeros_like(prior)
        return super()._encode_prior(prior, prior_mask)


def build_model(config: Mapping) -> LimbExpertModel:
    if not isinstance(config, Mapping) or not isinstance(config.get('model'), Mapping):
        raise ValueError('config must contain a model mapping')
    options = dict(config['model'])
    if options.pop('family', None) != 'height_local_experts':
        raise ValueError("Only family='height_local_experts' is implemented")
    allowed = {'prior_mode', 'hidden', 'num_layers', 'dropout', 'prior_hidden',
               'correction_scale', 'gate_mode', 'fusion', 'prior_values', 'prior_routing'}
    if set(options) - allowed:
        raise ValueError('Unknown model options ' + ', '.join(sorted(set(options) - allowed)))
    if 'sensor_indices' not in config:
        raise ValueError('sensor_indices are required')
    return LimbExpertModel(config['sensor_indices'], **options)
