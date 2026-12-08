# Vendored and modified locally; see README.md. Upstream: File to edit: 01_batchbald.ipynb (unless otherwise specified).

__all__ = ['compute_conditional_entropy', 'compute_entropy', 'CandidateBatch', 'get_batchbald_batch', 'get_bald_batch']

# Cell
import math
from dataclasses import dataclass
from typing import List

import torch
from ._utils import chunked, nats, checked, validate_log_probs
from tqdm.auto import tqdm

from . import joint_entropy

# Cell


def compute_conditional_entropy(log_probs_N_K_C: torch.Tensor) -> torch.Tensor:
    log_probs_N_K_C = log_probs_N_K_C.to(dtype=torch.double)
    validate_log_probs(log_probs_N_K_C)
    N, K, C = log_probs_N_K_C.shape

    entropies_N = torch.empty(N, dtype=torch.double)

    pbar = tqdm(total=N, desc="Conditional Entropy", leave=False)

    @chunked(log_probs_N_K_C, 1024)
    def compute(log_probs_n_K_C, start: int, end: int):
        nats_n_K_C = nats(log_probs_n_K_C.exp())

        entropies_N[start:end].copy_(-torch.sum(nats_n_K_C, dim=(1, 2)) / K)
        pbar.update(end - start)

    pbar.close()

    return checked(entropies_N, 'entropy')


def compute_entropy(log_probs_N_K_C: torch.Tensor) -> torch.Tensor:
    log_probs_N_K_C = log_probs_N_K_C.to(dtype=torch.double)
    validate_log_probs(log_probs_N_K_C)
    N, K, C = log_probs_N_K_C.shape

    entropies_N = torch.empty(N, dtype=torch.double)

    pbar = tqdm(total=N, desc="Entropy", leave=False)

    @chunked(log_probs_N_K_C, 1024)
    def compute(log_probs_n_K_C, start: int, end: int):
        mean_log_probs_n_C = torch.logsumexp(log_probs_n_K_C, dim=1) - math.log(K)
        nats_n_C = nats(mean_log_probs_n_C.exp())

        entropies_N[start:end].copy_(-torch.sum(nats_n_C, dim=1))
        pbar.update(end - start)

    pbar.close()

    return checked(entropies_N, 'entropy')

# Cell


@dataclass
class CandidateBatch:
    scores: List[float]
    indices: List[int]


def get_batchbald_batch(
    log_probs_N_K_C: torch.Tensor, batch_size: int, num_samples: int, dtype=None, device=None
) -> CandidateBatch:
    log_probs_N_K_C = log_probs_N_K_C.to(dtype=torch.double)
    validate_log_probs(log_probs_N_K_C)
    N, K, C = log_probs_N_K_C.shape

    if batch_size < 0 or batch_size > N:
        raise ValueError('batch_size must be between 0 and N')
    batch_size = min(batch_size, N)

    candidate_indices = []
    candidate_scores = []

    if batch_size == 0:
        return CandidateBatch(candidate_scores, candidate_indices)

    if num_samples < K or num_samples % K:
        raise ValueError('num_samples must be >= K and divisible by K')
    dtype = torch.double
    conditional_entropies_N = compute_conditional_entropy(log_probs_N_K_C)

    batch_joint_entropy = joint_entropy.DynamicJointEntropy(
        num_samples, batch_size - 1, K, C, dtype=dtype, device=device
    )

    # We always keep these on the CPU.
    scores_N = torch.empty(N, dtype=torch.double, pin_memory=torch.cuda.is_available())

    for i in tqdm(range(batch_size), desc="BatchBALD", leave=False):
        if i > 0:
            latest_index = candidate_indices[-1]
            batch_joint_entropy.add_variables(log_probs_N_K_C[latest_index : latest_index + 1])

        shared_conditinal_entropies = conditional_entropies_N[candidate_indices].sum()

        if i == 0:
            # Empty-set joint entropy is marginal entropy. Use exactly the same
            # arithmetic as BALD so batch=1 also agrees on numerical ties.
            scores_N.copy_(compute_entropy(log_probs_N_K_C))
        else:
            batch_joint_entropy.compute_batch(log_probs_N_K_C, output_entropies_B=scores_N)

        scores_N -= conditional_entropies_N + shared_conditinal_entropies
        checked(scores_N, 'candidate scores')
        scores_N[candidate_indices] = -float("inf")

        candidate_score, candidate_index = scores_N.max(dim=0)

        candidate_indices.append(candidate_index.item())
        candidate_scores.append(candidate_score.item())

    return CandidateBatch(candidate_scores, candidate_indices)

# Cell


def get_bald_batch(log_probs_N_K_C: torch.Tensor, batch_size: int, dtype=None, device=None) -> CandidateBatch:
    log_probs_N_K_C = log_probs_N_K_C.to(dtype=torch.double)
    validate_log_probs(log_probs_N_K_C)
    N, K, C = log_probs_N_K_C.shape

    if batch_size < 0 or batch_size > N:
        raise ValueError('batch_size must be between 0 and N')
    batch_size = min(batch_size, N)

    candidate_indices = []
    candidate_scores = []

    scores_N = -compute_conditional_entropy(log_probs_N_K_C)
    scores_N += compute_entropy(log_probs_N_K_C)

    checked(scores_N, 'BALD scores')
    # Stable ordering makes BALD and BatchBALD(batch_size=1) agree even on ties.
    candidate_indices = torch.argsort(scores_N, descending=True, stable=True)[:batch_size]
    candiate_scores = scores_N[candidate_indices]

    return CandidateBatch(candiate_scores.tolist(), candidate_indices.tolist())
