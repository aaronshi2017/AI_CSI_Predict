"""Non-AI prediction baselines (TR 38.843 benchmarks).

All operate on complex angular-delay CSI sequences
[B, T, rx, tx, F] and return predictions [B, K, rx, tx, F].
"""
import torch


def sample_and_hold(H_obs: torch.Tensor, K: int) -> torch.Tensor:
    """Benchmark 1: 'nearest historical CSI' — repeat the last observation."""
    last = H_obs[:, -1]
    return last.unsqueeze(1).expand(-1, K, *last.shape[1:]).clone()


def ar_predict(H_obs: torch.Tensor, K: int, order: int = 2,
               ridge: float = 1e-3) -> torch.Tensor:
    """Benchmark 2: per-coefficient complex AR(order) via ridge least squares.

    For each scalar coefficient c(t), fit c(t) = sum_p a_p c(t-p) on the
    observation window, then predict recursively K steps ahead.
    """
    B, N = H_obs.shape[:2]
    tail = H_obs.shape[2:]
    x = H_obs.reshape(B, N, -1).permute(0, 2, 1)   # [B, M, N]
    M = x.shape[1]

    # design matrix rows: [c(t-1) ... c(t-order)] -> target c(t)
    rows = N - order
    A = torch.stack([x[..., order - p - 1:order - p - 1 + rows]
                     for p in range(order)], dim=-1)   # [B, M, rows, order]
    y = x[..., order:].unsqueeze(-1)                    # [B, M, rows, 1]

    AH = A.conj().transpose(-2, -1)
    G = AH @ A + ridge * torch.eye(order, dtype=A.dtype, device=A.device)
    coef = torch.linalg.solve(G, AH @ y).squeeze(-1)    # [B, M, order]

    hist = x[..., -order:]                               # [B, M, order] oldest..newest
    preds = []
    for _ in range(K):
        # coef[..., p] multiplies c(t-1-p): newest history first
        c_next = (coef * hist.flip(-1)).sum(-1)          # [B, M]
        preds.append(c_next)
        hist = torch.cat([hist[..., 1:], c_next.unsqueeze(-1)], dim=-1)
    P = torch.stack(preds, dim=1)                        # [B, K, M]
    return P.reshape(B, K, *tail)
