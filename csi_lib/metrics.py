"""Evaluation metrics: NMSE and SGCS (TR 38.843 intermediate KPIs).

Inputs are complex CSI tensors in the *frequency/antenna* domain:
[..., rx, tx, F] (use from_angular_delay() first if needed).
"""
import torch


def nmse_db(H_pred: torch.Tensor, H_true: torch.Tensor) -> torch.Tensor:
    """NMSE in dB, averaged over batch. Shapes: [..., rx, tx, F]."""
    err = (H_pred - H_true).abs().pow(2).sum(dim=(-3, -2, -1))
    ref = H_true.abs().pow(2).sum(dim=(-3, -2, -1)).clamp_min(1e-12)
    return (10.0 * torch.log10(err / ref)).mean()


def _principal_eigvec(C: torch.Tensor) -> torch.Tensor:
    """Principal eigenvector of Hermitian [..., n, n] -> [..., n]."""
    _, V = torch.linalg.eigh(C)  # ascending eigenvalues
    return V[..., :, -1]


def sgcs(H_pred: torch.Tensor, H_true: torch.Tensor,
         subband_size: int = 4) -> torch.Tensor:
    """Rank-1 SGCS averaged over subbands and batch.

    For each subband (group of `subband_size` PRBs), compute the Tx-side
    channel covariance C = sum_f H_f^H H_f  ([tx, tx]), take the principal
    eigenvector v (the ideal rank-1 precoder), and score
        SGCS = |v_true^H v_pred|^2   (v's are unit-norm).

    Shapes: [..., rx, tx, F]. Returns scalar mean SGCS.
    """
    *lead, rx, tx, F = H_true.shape
    S = F // subband_size

    def eigvecs(H):
        Hs = H[..., :S * subband_size]
        Hs = Hs.reshape(*lead, rx, tx, S, subband_size)
        Hs = Hs.permute(*range(len(lead)), -2, -1, -4, -3)  # [..., S, sb, rx, tx]
        Hm = Hs.reshape(*lead, S, subband_size * rx, tx)
        # per-subband Tx covariance: keep the subband axis s
        C = torch.einsum("...sij,...sik->...sjk", Hm.conj(), Hm)
        return _principal_eigvec(C)  # [..., S, tx]

    v_t = eigvecs(H_true)
    v_p = eigvecs(H_pred)
    ip = torch.einsum("...i,...i->...", v_t.conj(), v_p).abs().pow(2)
    return ip.mean()
