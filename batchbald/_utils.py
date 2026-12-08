"""Local chunk scheduling and numerical guards (not part of upstream)."""
import torch


def chunked(tensor, initial_step=128, dimension=0):
    """Execute a decorated writer immediately on fixed, bounded-size chunks.

    Replaces toma.execute.chunked without its OOM retry/dependency. The entropy
    algorithm is unchanged; large computations use 128 candidates per chunk.
    """
    def execute(function):
        for start in range(0, tensor.shape[dimension], initial_step):
            end = min(start + initial_step, tensor.shape[dimension])
            function(tensor.narrow(dimension, start, end - start), start, end)
        return function
    return execute


def nats(probs):
    # xlogy(0, 0) == 0, including exactly zero posterior class probabilities.
    return torch.special.xlogy(probs, probs)


def checked(tensor, name):
    if not torch.isfinite(tensor).all():
        raise FloatingPointError(f'Non-finite {name} in BatchBALD entropy computation')
    return tensor


def validate_log_probs(log_probs):
    if log_probs.ndim != 3 or log_probs.shape[1] < 2 or log_probs.shape[2] < 2:
        raise ValueError('Expected log probabilities [N, K>=2, C>=2]')
    # -inf denotes a legitimate zero probability; NaN/+inf never do.
    if torch.isnan(log_probs).any() or torch.isposinf(log_probs).any():
        raise FloatingPointError('NaN/+Inf in MC log probabilities')
    normalizers = torch.logsumexp(log_probs, dim=-1)
    if not torch.isfinite(normalizers).all():
        raise FloatingPointError('MC sample has no finite class probability')
    if not torch.allclose(normalizers, torch.zeros_like(normalizers), atol=1e-5, rtol=0):
        raise ValueError('MC log probabilities are not normalized')
