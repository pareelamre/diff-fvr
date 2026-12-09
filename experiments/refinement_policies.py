"""Budgeted and successive-halving spatial polish for screened candidate pools.

Single-round schedules apply the same update as the frozen J34 polish
optimizers (Adam betas .8/.99, eps 1e-8, gradient clamps .25 rad / 2.5 mm,
cosine learning-rate floor .1) up to floating-point rounding: the update is
written out by hand, so it agrees with torch.optim.Adam to about 2e-5 rather
than bitwise. Every hybrid policy shares this implementation. Multi-round
schedules carry each survivor's Adam moments and the global cosine step across
eliminations, so halving changes only which candidates keep receiving updates.
"""
from dataclasses import dataclass, field
import math
from typing import Callable, List, Optional, Sequence, Tuple

import torch

from experiments.exp32_reviewer_rebuttal_gpu import _biplanar_edge_loss, _se3_exp

BETAS = (0.8, 0.99)
EPS = 1e-8
CLAMP_ROT = 0.25
CLAMP_TRANS = 2.5

# Polish policies applied to one shared Fourier-screened pool. ``survivors`` is
# the number of screened candidates handed to spatial refinement.
POLICIES = {
    'K4-P20': dict(survivors=4, schedule=[(4, 20)], note='frozen J34 hybrid polish'),
    'K4-P40': dict(survivors=4, schedule=[(4, 40)], note='2x spatial budget, same survivors'),
    'K8-P20': dict(survivors=8, schedule=[(8, 20)], note='2x spatial budget, wider survivors'),
    'K8-SH40': dict(survivors=8, schedule=[(8, 10), (4, 10), (2, 20)], note='2x budget, successive halving'),
    'K8-SH80': dict(survivors=8, schedule=[(8, 20), (4, 20), (2, 40)], note='4x budget, successive halving'),
}


def parse_schedule(schedule: Sequence[Tuple[int, int]], pool_size: int) -> List[Tuple[int, int]]:
    rounds = [(int(k), int(s)) for k, s in schedule]
    if not rounds:
        raise ValueError('Schedule needs at least one round')
    if any(k < 1 or s < 1 for k, s in rounds):
        raise ValueError('Each round needs a positive survivor count and step count')
    if any(b >= a for (a, _), (b, _) in zip(rounds, rounds[1:])):
        raise ValueError('Survivor counts must strictly decrease across rounds')
    if rounds[0][0] != pool_size:
        raise ValueError('First round must refine the whole pool; slice the pool to choose survivors')
    return rounds


def candidate_steps(policy) -> int:
    return sum(k * s for k, s in policy['schedule'])


@dataclass
class PolishResult:
    theta: torch.Tensor          # (K_final, 6), ascending final loss
    losses: torch.Tensor         # (K_final,)
    ids: List[int]               # indices into the input pool, same order
    rounds: List[dict] = field(default_factory=list)
    candidate_steps: int = 0


def _chunks(n: int, micro_batch: Optional[int]):
    size = n if not micro_batch or micro_batch >= n else micro_batch
    return [(start, min(n, start + size)) for start in range(0, n, size)]


def _losses(render_pair_fn, theta, xA, xB, micro_batch):
    with torch.no_grad():
        parts = [_biplanar_edge_loss(*render_pair_fn(_se3_exp(theta[a:b])), xA, xB)
                 for a, b in _chunks(len(theta), micro_batch)]
    return torch.cat(parts)


def budgeted_polish(
    render_pair_fn: Callable[[torch.Tensor], Tuple[torch.Tensor, torch.Tensor]],
    theta_init: torch.Tensor,
    xrayA: torch.Tensor,
    xrayB: torch.Tensor,
    schedule: Sequence[Tuple[int, int]],
    lr_rot: float,
    lr_trans: float,
    micro_batch: Optional[int] = None,
    total_schedule_steps: Optional[int] = None,
) -> PolishResult:
    rounds = parse_schedule(schedule, len(theta_init))
    horizon = max(1, total_schedule_steps or sum(s for _, s in rounds))

    def factor(step):  # LambdaLR value used for the update numbered ``step`` (0-based)
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(step, horizon) / horizon))

    theta = theta_init.detach().clone()
    exp_avg = torch.zeros_like(theta)
    exp_avg_sq = torch.zeros_like(theta)
    ids = list(range(len(theta)))
    base_lr = torch.tensor([lr_rot] * 3 + [lr_trans] * 3, dtype=theta.dtype, device=theta.device)
    previous = None
    trace = []
    step = 0
    spent = 0
    for keep, steps in rounds:
        if keep < len(ids):  # previous round's end losses; the first round always keeps the whole pool
            order = torch.argsort(previous, stable=True)[:keep]
            theta, exp_avg, exp_avg_sq = theta[order], exp_avg[order], exp_avg_sq[order]
            ids = [ids[i] for i in order.tolist()]
        survivor_ids = list(ids)
        for _ in range(steps):
            params = theta.clone().requires_grad_(True)
            for a, b in _chunks(len(params), micro_batch):
                images = render_pair_fn(_se3_exp(params[a:b]))
                _biplanar_edge_loss(*images, xrayA, xrayB).sum().backward()
            grad = params.grad.detach()
            grad = torch.cat([grad[:, :3].clamp(-CLAMP_ROT, CLAMP_ROT), grad[:, 3:].clamp(-CLAMP_TRANS, CLAMP_TRANS)], 1)
            lr = base_lr * factor(step)
            step += 1
            exp_avg = exp_avg.lerp(grad, 1 - BETAS[0])
            exp_avg_sq = exp_avg_sq * BETAS[1] + (1 - BETAS[1]) * grad * grad
            denom = exp_avg_sq.sqrt() / math.sqrt(1 - BETAS[1] ** step) + EPS
            theta = theta - (lr / (1 - BETAS[0] ** step)) * exp_avg / denom
        spent += len(ids) * steps
        previous = _losses(render_pair_fn, theta, xrayA, xrayB, micro_batch)
        trace.append(dict(kept=len(ids), steps=steps, survivor_ids=survivor_ids, end_losses=previous.tolist()))
    order = torch.argsort(previous, stable=True)
    return PolishResult(theta=theta[order].detach(), losses=previous[order].detach(),
                        ids=[ids[i] for i in order.tolist()], rounds=trace, candidate_steps=spent)
