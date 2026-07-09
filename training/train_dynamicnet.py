#!/usr/bin/env python3
"""Train the dynamicNet on cached latent sequences (TC-02/03, mitigation).

--h5 now accepts MULTIPLE files; latent sequences are pooled across them
(per-file train/val splits). Multi-file checkpoints get a "_mixed" suffix.

Run inside .venv-train from the project root:
    python training/train_dynamicnet.py --h5 data/a.h5 data/b.h5 \
        --ae checkpoints/ae_L256_w64_mixed.pt --arch gru
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import h5py
import torch
import yaml
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

from csi_lib.data import CSISequences, split_drops
from csi_lib.models import CSIAutoencoder, GRUDynamics, TransformerDynamics


@torch.no_grad()
def cache_latents(ae, h5_path, drops, dev, batch=16):
    """Encode all frames of the given drops -> [num_drops, T, L] (CPU)."""
    ds = CSISequences(h5_path, drops)
    dl = DataLoader(ds, batch_size=batch, num_workers=4)
    out = []
    for x, _ in dl:                     # x: [B, T, C, tx, F]
        B, T = x.shape[:2]
        z = ae.encode(x.flatten(0, 1).to(dev))
        out.append(z.view(B, T, -1).cpu())
    return torch.cat(out)


class LatentWindows(torch.utils.data.Dataset):
    """Sliding windows over cached latents [D, T, L] without materializing
    every window."""

    def __init__(self, Z, N, K):
        self.Z, self.N, self.K = Z, N, K
        self.offsets = Z.shape[1] - N - K + 1

    def __len__(self):
        return self.Z.shape[0] * self.offsets

    def __getitem__(self, i):
        d, s = divmod(i, self.offsets)
        return (self.Z[d, s:s + self.N],
                self.Z[d, s + self.N:s + self.N + self.K])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--h5", required=True, nargs="+",
                    help="one or more dataset files; latents are pooled")
    ap.add_argument("--ae", required=True)
    ap.add_argument("--config", default="configs/baseline.yaml")
    ap.add_argument("--arch", choices=["gru", "transformer"], default="gru")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--out", default="checkpoints")
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config))
    N = cfg["model"]["observation_window"]
    K = cfg["model"]["prediction_window"]
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    ck = torch.load(args.ae, map_location=dev, weights_only=False)
    ae = CSIAutoencoder(in_ch=2 * ck["rx"], tx=ck["tx"], freq=ck["F"],
                        latent_dim=ck["latent"],
                        width=ck.get("width", 32)).to(dev)
    ae.load_state_dict(ck["model"])
    ae.eval()

    Z_tr_parts, Z_va_parts = [], []
    for path in args.h5:
        with h5py.File(path, "r") as hf:
            n_drops = hf["H"].shape[0]
        tr, va, _ = split_drops(n_drops, cfg["eval"]["split"],
                                cfg["dataset"]["seed"])
        print(f"[cache] {path}: encoding {len(tr)} train / {len(va)} val drops")
        Z_tr_parts.append(cache_latents(ae, path, tr, dev))
        Z_va_parts.append(cache_latents(ae, path, va, dev))
    Z_tr = torch.cat(Z_tr_parts)
    Z_va = torch.cat(Z_va_parts)

    # normalize latents; store stats in checkpoint
    mu, sd = Z_tr.mean(), Z_tr.std()
    Z_tr, Z_va = (Z_tr - mu) / sd, (Z_va - mu) / sd

    dl_tr = DataLoader(LatentWindows(Z_tr, N, K), batch_size=args.batch,
                       shuffle=True)
    dl_va = DataLoader(LatentWindows(Z_va, N, K), batch_size=args.batch)

    L = ck["latent"]
    model = (GRUDynamics(L) if args.arch == "gru"
             else TransformerDynamics(L)).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs)
    tag = (f"dyn_{args.arch}_L{L}_N{N}_K{K}"
           + ("_mixed" if len(args.h5) > 1 else ""))
    tb = SummaryWriter(f"runs/{tag}")
    os.makedirs(args.out, exist_ok=True)
    best = float("inf")

    for ep in range(args.epochs):
        model.train()
        tot, n = 0.0, 0
        for x, y in dl_tr:
            x, y = x.to(dev), y.to(dev)
            pred = model.rollout_train(x, K)
            loss = torch.nn.functional.mse_loss(pred, y)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot += loss.item() * len(x)
            n += len(x)
        sched.step()

        model.eval()
        vtot, vn = 0.0, 0
        with torch.no_grad():
            for x, y in dl_va:
                x, y = x.to(dev), y.to(dev)
                vtot += torch.nn.functional.mse_loss(
                    model.rollout_train(x, K), y).item() * len(x)
                vn += len(x)
        tb.add_scalar("train/mse", tot / n, ep)
        tb.add_scalar("val/mse", vtot / vn, ep)
        print(f"ep {ep:3d}  train {tot/n:.5f}  val {vtot/vn:.5f}")

        if vtot / vn < best:
            best = vtot / vn
            torch.save({"model": model.state_dict(), "arch": args.arch,
                        "latent": L, "N": N, "K": K,
                        "z_mu": mu, "z_sd": sd, "ae_ckpt": args.ae,
                        "train_files": args.h5},
                       os.path.join(args.out, f"{tag}.pt"))
    print(f"best val latent-MSE: {best:.5f}  -> {args.out}/{tag}.pt")


if __name__ == "__main__":
    main()
