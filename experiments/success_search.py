"""Threshold-free success levers for the Fourier-screened hybrid search (exp54/exp55).

* ``expanded_cloud``: the frozen candidate cloud followed by extra candidates
  drawn from an independent seed, so the larger screen contains every frozen
  candidate and any gain comes from the added candidates only.
* ``screen_chunked``: Fourier screening of a large cloud in independent chunks.
  Candidates never interact (per-candidate loss, elementwise clamp and Adam),
  so the merged top-k equals one batched screen up to rounding while peak
  memory stays at the chunk size.
* ``recentred_search``: loss-selected iterated search. Each extra round centres
  a fresh bounded-size cloud on the current best pose and keeps the new answer
  only if it lowers the registration loss by more than ``tol``; the first round
  that does not improve ends the search. No outcome-calibrated threshold is
  involved, and the answer is never worse (by loss) than the first search.
"""
from typing import Callable, Tuple

import torch

from experiments.exp32_reviewer_rebuttal_gpu import _sample_multistart_theta


def expanded_cloud(frozen: torch.Tensor, extra: int, seed: int, rot_deg: float, trans_mm: float) -> torch.Tensor:
    if extra <= 0:
        return frozen
    more = _sample_multistart_theta(extra, frozen.device, seed, rot_deg, trans_mm, keep_zero=False)
    return torch.cat([frozen, more.to(frozen.dtype)])


def screen_chunked(optimize: Callable[[torch.Tensor, int], Tuple[torch.Tensor, torch.Tensor]], seeds: torch.Tensor,
                   top_k: int, chunk: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """``optimize(chunk_seeds, k)`` returns the k lowest-loss survivors of that chunk."""
    if chunk < 1:
        raise ValueError('chunk must be positive')
    thetas, losses = [], []
    for start in range(0, len(seeds), chunk):
        part = seeds[start:start + chunk]
        theta, loss = optimize(part, min(top_k, len(part)))
        thetas.append(theta)
        losses.append(loss)
    theta, loss = torch.cat(thetas), torch.cat(losses)
    order = torch.argsort(loss, stable=True)[:top_k]
    return theta[order], loss[order]


def recentred_search(stage: Callable, first: Tuple[object, float], max_extra_rounds: int, tol: float = 1e-3):
    """``stage(centre_pose, round_index) -> (pose, loss, info)`` searches a fresh cloud centred on ``centre_pose``.

    Returns ``(best_pose, best_loss, trace)``; ``trace[0]`` is the first search.
    """
    if max_extra_rounds < 0 or tol < 0:
        raise ValueError('round budget and tolerance must be non-negative')
    best_pose, best_loss = first
    trace = [dict(round=0, loss=float(best_loss), accepted=True)]
    for round_index in range(1, max_extra_rounds + 1):
        pose, loss, info = stage(best_pose, round_index)
        accepted = loss < best_loss - tol
        trace.append(dict(info, round=round_index, loss=float(loss), accepted=accepted))
        if not accepted:
            break
        best_pose, best_loss = pose, loss
    return best_pose, best_loss, trace
