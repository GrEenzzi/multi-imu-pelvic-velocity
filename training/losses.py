"""Coordinatewise Huber objectives on predictions in physical units."""
from __future__ import annotations

import torch
import torch.nn.functional as F


def physical_prediction(output, velocity_mean, velocity_std):
    if not isinstance(output, dict) or 'velocity' not in output or 'available' not in output:
        raise ValueError('model must return velocity and availability')
    velocity, available = output['velocity'], output['available']
    if velocity.ndim != 3 or velocity.shape[-1] != 3 or available.shape != velocity.shape[:2]:
        raise ValueError('model output shape mismatch')
    if not bool(available.all()):
        raise ValueError('unavailable model output cannot be used as supervised prediction')
    pred = velocity.float() * velocity_std + velocity_mean
    if not bool(torch.isfinite(pred).all()):
        raise FloatingPointError('non-finite model prediction')
    return pred

def physical_losses(prediction, target, dt, training):
    """Float32 physical-unit Huber terms; no force_prior auxiliary objective."""
    pred, target, dt = prediction.float(), target.float(), dt.float()
    if pred.shape != target.shape or dt.shape != pred.shape[:2]:
        raise ValueError('physical loss shapes do not match')
    if not bool(torch.isfinite(target).all()) or not bool(torch.isfinite(dt).all()) or not bool((dt > 0).all()):
        raise ValueError('invalid data: non-finite target or nonpositive interval duration')
    if not bool(torch.isfinite(pred).all()):
        raise FloatingPointError('non-finite model prediction')
    velocity = F.huber_loss(pred, target, delta=float(training['velocity_huber_delta']))
    pred_displacement = torch.sum(pred * dt[..., None], dim=1)
    target_displacement = torch.sum(target * dt[..., None], dim=1)
    displacement = F.huber_loss(pred_displacement, target_displacement,
                               delta=float(training['displacement_huber_delta']))
    total = float(training['velocity_loss_weight']) * velocity + float(training['displacement_loss_weight']) * displacement
    if not bool(torch.isfinite(total)):
        raise FloatingPointError('non-finite physical loss')
    return total, velocity, displacement


def expert_velocity_loss(output, target, mean, std, delta=1.):
    """Huber on valid expert estimates of the common pelvis velocity, in m/s."""
    prediction = output['expert_velocity'].float()
    available = output['expert_available'].bool()
    if prediction.ndim != 4 or prediction.shape[:2] != target.shape[:2] or prediction.shape[-1] != 3:
        raise ValueError('expert velocity must have [batch,time,experts,3] shape')
    if available.shape != prediction.shape[:-1]:
        raise ValueError('expert availability shape mismatch')
    if not bool(available.any()):
        raise ValueError('no valid expert estimate for supervision')
    # Index before arithmetic: explicit invalid NaNs must not contaminate loss.
    physical = prediction[available] * std + mean
    truth = target[:, :, None, :].expand_as(prediction)[available].float()
    if not bool(torch.isfinite(physical).all()):
        raise FloatingPointError('nonfinite valid expert prediction')
    return F.huber_loss(physical, truth, delta=float(delta))


def main_objective(output, target, dt, mean, std):
    """Combined A/H/G/B loss using frozen physical-unit weights and thresholds."""
    pred = physical_prediction(output, mean, std)
    settings = dict(velocity_loss_weight=1.0, displacement_loss_weight=0.5,
                    velocity_huber_delta=1.0, displacement_huber_delta=1.0)
    core, velocity, displacement = physical_losses(pred, target, dt, settings)
    expert = expert_velocity_loss(output, target, mean, std)
    return core + 0.1 * expert, dict(velocity=velocity, displacement=displacement, expert=expert)
