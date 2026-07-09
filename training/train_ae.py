#!/usr/bin/env python3
"""Train the CSI autoencoder (TC-01, and mixed-data mitigation).

--h5 now accepts MULTIPLE files; frames are pooled across them (per-file
train/val splits, so evaluation on any file's test split stays clean).
Checkpoints from multi-file runs get a "_mixed" suffix and record the
training files.

Run inside .venv-train from the project root:
    python training/train_ae.py --h5 data/a.h5 data/b.h5 --latent 256 --width 64
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import h5py
import torch
import yaml
from torch.utils.data import DataLoader, ConcatDataset
from torch.utils.tensorboard import SummaryWriter

from csi_lib.data import (CSIFrames, split_drops, real_to_complex,
                          from_angular_delay)
from csi_lib.metrics import sgcs
from csi_lib.models import CSIAutoencoder


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--h5", required=True, nargs="+",
                    help="one or more dataset files; frames are pooled")
    ap.add_argument("--config", default="configs/baseline.yaml")
    ap.add_argument("--latent", type=int, default=None)
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--width", type=int, default=32)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--out", default="checkpoints")
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config))
    latent = args.latent or cfg["model"]["latent_dim"]
    sb = cfg["eval"]["subband_size"]
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    # shapes must agree across files; per-file splits
    rx = tx = F = None
    ds_tr, ds_va = [], []
    for path in args.h5:
        with h5py.File(path, "r") as hf:
            n_drops, _, r, t, f = hf["H"].shape
        if rx is None:
            rx, tx, F = r, t, f
        assert (r, t, f) == (rx, tx, F), f"shape mismatch in {path}"
        tr, va, _ = split_drops(n_drops, cfg["eval"]["split"],
                                cfg["dataset"]["seed"])
        ds_tr.append(CSIFrames(path, tr))
        ds_va.append(CSIFrames(path, va, frames_per_drop=5))
        print(f"[data] {path}: {n_drops} drops "
              f"({len(tr)} train / {len(va)} val)")

    dl_tr = DataLoader(ConcatDataset(ds_tr), batch_size=args.batch,
                       shuffle=True, num_workers=4, persistent_workers=True)
    dl_va = DataLoader(ConcatDataset(ds_va), batch_size=args.batch,
                       num_workers=2)

    model = CSIAutoencoder(in_ch=2 * rx, tx=tx, freq=F, latent_dim=latent,
                           width=args.width).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs)
    tag = f"ae_L{latent}_w{args.width}" + ("_mixed" if len(args.h5) > 1 else "")
    tb = SummaryWriter(f"runs/{tag}")
    os.makedirs(args.out, exist_ok=True)
    best = -1.0

    for ep in range(args.epochs):
        model.train()
        tot, n = 0.0, 0
        for x in dl_tr:
            x = x.to(dev, non_blocking=True)
            loss = torch.nn.functional.mse_loss(model(x), x)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item() * len(x)
            n += len(x)
        sched.step()
        tb.add_scalar("train/mse", tot / n, ep)

        model.eval()
        s, m, nv = 0.0, 0.0, 0
        with torch.no_grad():
            for x in dl_va:
                x = x.to(dev)
                y = model(x)
                m += torch.nn.functional.mse_loss(y, x).item() * len(x)
                H_t = from_angular_delay(real_to_complex(x))
                H_p = from_angular_delay(real_to_complex(y))
                s += sgcs(H_p, H_t, sb).item() * len(x)
                nv += len(x)
        val_sgcs, val_mse = s / nv, m / nv
        tb.add_scalar("val/sgcs", val_sgcs, ep)
        tb.add_scalar("val/mse", val_mse, ep)
        print(f"ep {ep:3d}  train_mse {tot/n:.5f}  val_mse {val_mse:.5f}  "
              f"val_SGCS {val_sgcs:.4f}")

        if val_sgcs > best:
            best = val_sgcs
            torch.save({"model": model.state_dict(),
                        "latent": latent, "rx": rx, "tx": tx, "F": F,
                        "width": args.width,
                        "train_files": args.h5,
                        "val_sgcs": best},
                       os.path.join(args.out, f"{tag}.pt"))
    print(f"best val SGCS: {best:.4f}  -> {args.out}/{tag}.pt")


if __name__ == "__main__":
    main()
