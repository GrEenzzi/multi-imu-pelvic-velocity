"""Participant/trial/segment sampler and collation of window groups."""
from __future__ import annotations

import torch
from torch.utils.data import Sampler

from .augmentation import keyed_rng


def segment_collate_fn(samples):
    """Flatten all windows once and retain a map to unique segment intervals."""
    if not samples:
        raise ValueError('Cannot collate an empty segment batch')
    names = ('x', 'observation_mask', 'prior', 'prior_mask', 'target_velocity', 'dt',
             'interval_target', 'interval_dt', 'prefix_fraction')
    batch = {name: torch.cat([sample[name] for sample in samples], dim=0) for name in names}
    lengths = torch.tensor([sample['length'] for sample in samples], dtype=torch.long)
    offsets = torch.cat((torch.zeros(1, dtype=torch.long), lengths.cumsum(0)))
    interval_indices, prefix_indices, prefix_segments = [], [], []
    for segment, sample in enumerate(samples):
        interval_indices.append(sample['window_interval_index'] + offsets[segment])
        prefix_indices.append(sample['prefix_interval_index'] + offsets[segment])
        prefix_segments.append(torch.full_like(sample['prefix_interval_index'], segment))
    batch.update(window_interval_index=torch.cat(interval_indices).flatten(),
        prefix_interval_index=torch.cat(prefix_indices), prefix_segment_index=torch.cat(prefix_segments),
        segment_offsets=offsets, segment_count=len(samples), segment_lengths=lengths)
    batch['interval_coverage'] = torch.bincount(batch['window_interval_index'], minlength=int(offsets[-1])).float()
    if not bool((batch['interval_coverage'] > 0).all()):
        raise ValueError('Segment window group has uncovered intervals')
    batch['prefix_counts'] = torch.bincount(batch['prefix_segment_index'], minlength=len(samples)).float()
    local = torch.arange(int(lengths.max()))[None].expand(len(samples), -1)
    batch['padded_interval_valid'] = local < lengths[:, None]
    batch['padded_interval_index'] = torch.where(batch['padded_interval_valid'], local + offsets[:-1, None], 0)
    for name in ('subject_id', 'trial_key', 'segment_id', 'index'):
        batch[name] = [sample[name] for sample in samples]
    return batch

class SegmentSampler(Sampler):
    """Uniform participant, trial, accepted segment with resumable fixed draws."""

    def __init__(self, rows, seed=11, draws_per_epoch=14080):
        self.seed = int(seed)
        self.n = int(draws_per_epoch)
        if self.n < 1 or not rows:
            raise ValueError('Segment sampler requires positive draws and nonempty rows')
        groups = {}
        for index, row in enumerate(rows):
            groups.setdefault(str(row['subject_id']), {}).setdefault(row['trial_key'], []).append(index)
        self.groups = [list(groups[subject].values()) for subject in sorted(groups)]
        self.identity = [(str(row['subject_id']), row['trial_key'], str(row['segment_id']),
                          int(row['start_interval']), int(row['stop_interval'])) for row in rows]
        self.set_epoch(0)

    def __len__(self):
        return self.n - self.position

    def set_epoch(self, epoch):
        self.epoch = int(epoch)
        self.position = 0
        self.rng = keyed_rng('v8_segment_sampler', self.seed, self.epoch)

    def __iter__(self):
        while self.position < self.n:
            person = self.groups[int(self.rng.integers(len(self.groups)))]
            trial = person[int(self.rng.integers(len(person)))]
            index = trial[int(self.rng.integers(len(trial)))]
            draw = self.position
            self.position += 1
            yield index, self.epoch, draw

    def state_dict(self):
        return dict(seed=self.seed, n=self.n, epoch=self.epoch, position=self.position,
                    identity=self.identity, rng=self.rng.bit_generator.state)

    def load_state_dict(self, state):
        if state['seed'] != self.seed or state['n'] != self.n or state['identity'] != self.identity:
            raise ValueError('Segment sampler identity mismatch')
        self.epoch, self.position = int(state['epoch']), int(state['position'])
        self.rng.bit_generator.state = state['rng']
