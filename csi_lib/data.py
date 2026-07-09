"""Dataset utilities (PyTorch side, .venv-train).

Domain convention: the AE operates on angular-delay domain CSI, obtained by
unitary FFTs (norm='ortho') so MSE/power are identical in both domains.
Tensors handed to models are real-valued with real/imag stacked on the Rx
axis: [2*rx, tx, F].
"""
import h5py
import numpy as np
import torch
from torch.utils.data import Dataset


def to_angular_delay(H: torch.Tensor) -> torch.Tensor:
    """[..., rx, tx, F] freq/antenna domain -> angular-delay domain (unitary)."""
    H = torch.fft.fft(H, dim=-2, norm="ortho")    # tx ports -> "angle"
    H = torch.fft.ifft(H, dim=-1, norm="ortho")   # frequency -> delay
    return H


def from_angular_delay(H: torch.Tensor) -> torch.Tensor:
    """Inverse of to_angular_delay."""
    H = torch.fft.fft(H, dim=-1, norm="ortho")
    H = torch.fft.ifft(H, dim=-2, norm="ortho")
    return H


def complex_to_real(H: torch.Tensor) -> torch.Tensor:
    """[..., rx, tx, F] complex -> [..., 2*rx, tx, F] float32."""
    return torch.cat([H.real, H.imag], dim=-3).float()


def real_to_complex(x: torch.Tensor) -> torch.Tensor:
    """[..., 2*rx, tx, F] float -> [..., rx, tx, F] complex."""
    rx = x.shape[-3] // 2
    return torch.complex(x[..., :rx, :, :], x[..., rx:, :, :])


def split_drops(num_drops: int, split=(0.8, 0.1, 0.1), seed: int = 0):
    """Deterministic train/val/test split by drop index (never by time)."""
    rng = np.random.default_rng(seed)
    idx = rng.permutation(num_drops)
    n_tr = int(split[0] * num_drops)
    n_va = int(split[1] * num_drops)
    return idx[:n_tr], idx[n_tr:n_tr + n_va], idx[n_tr + n_va:]


class CSIFrames(Dataset):
    """Random single CSI frames for AE training.

    Returns [2*rx, tx, F] float32 in angular-delay domain, per-drop power
    normalized.
    """

    def __init__(self, h5_path: str, drop_indices, frames_per_drop: int = 20,
                 seed: int = 0):
        self.h5_path = h5_path
        self.drops = np.asarray(drop_indices)
        with h5py.File(h5_path, "r") as hf:
            self.T = hf["H"].shape[1]
        rng = np.random.default_rng(seed)
        self.t_idx = rng.integers(0, self.T, size=(len(self.drops), frames_per_drop))
        self.fpd = frames_per_drop
        self._hf = None

    def _file(self):
        if self._hf is None:  # lazy open (one handle per DataLoader worker)
            self._hf = h5py.File(self.h5_path, "r")
        return self._hf

    def __len__(self):
        return len(self.drops) * self.fpd

    def __getitem__(self, i):
        d, k = divmod(i, self.fpd)
        t = self.t_idx[d, k]
        H = torch.from_numpy(self._file()["H"][self.drops[d], t])  # [rx,tx,F]
        p = (H.abs() ** 2).mean().clamp_min(1e-12)
        H = H / torch.sqrt(p)
        return complex_to_real(to_angular_delay(H))


class CSISequences(Dataset):
    """Full time sequences (for latent caching / evaluation).

    Returns ([T, 2*rx, tx, F] float32 angular-delay, norm_factor).
    """

    def __init__(self, h5_path: str, drop_indices):
        self.h5_path = h5_path
        self.drops = np.asarray(drop_indices)
        self._hf = None

    def _file(self):
        if self._hf is None:
            self._hf = h5py.File(self.h5_path, "r")
        return self._hf

    def __len__(self):
        return len(self.drops)

    def __getitem__(self, i):
        H = torch.from_numpy(self._file()["H"][self.drops[i]])  # [T,rx,tx,F]
        p = (H.abs() ** 2).mean().clamp_min(1e-12)
        H = H / torch.sqrt(p)
        return complex_to_real(to_angular_delay(H)), torch.sqrt(p)
