import torch
import math

def cross_entropy(logits, targets):
    # Subtract max for numerical stability
    shifted = logits - logits.max(dim=-1, keepdim=True).values
    # Compute logsumexp over the class dimension
    logsumexp = torch.logsumexp(shifted, dim=-1)
    correct = shifted.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
    loss = logsumexp - correct
    return loss.mean()

def gradient_clipping(parameters, max_l2_norm: float, eps: float = 1e-6):
    grads = [p.grad for p in parameters if p.grad is not None]
    if len(grads) == 0:
        return
    # ||g||_2^2
    total_norm_sq = torch.zeros((), device=grads[0].device)
    for grad in grads:
        total_norm_sq += grad.pow(2).sum()
    total_norm = torch.sqrt(total_norm_sq)
    scale = max_l2_norm / (total_norm + eps)
    if scale < 1:
        for grad in grads:
            grad.mul_(scale)

def learning_rate_schedule(t: int, max_learning_rate: float, min_learning_rate: float, warmup_iters: int, cosine_cycle_iters: int):
    # Warm-up: 0 <= t < T_w
    if t < warmup_iters:
        return max_learning_rate * t / warmup_iters
    # Cosine annealing: T_w <= t <= T_c
    if t <= cosine_cycle_iters:
        progress = ((t - warmup_iters) / (cosine_cycle_iters - warmup_iters))
        return min_learning_rate + 0.5 * (1.0 + math.cos(math.pi * progress)) * (max_learning_rate - min_learning_rate)
    # Post-annealing: t > T_c
    return min_learning_rate