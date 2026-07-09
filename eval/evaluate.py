#!/usr/bin/env python3
"""Evaluate prediction methods on the test split: SGCS/NMSE vs horizon
(TC-02/03/09) and save the headline plot + CSV.

Methods compared:
  - sample_hold : Benchmark 1 (nearest historical CSI, no prediction)
  - ar2         : Benchmark 2 (per-coefficient AR(2))
  - ae_dyn      : AE + dynamicNet (recursive latent rollout)
  - ae_only     : AE reconstruction of the *true* future frame
                  (upper bound imposed by AE compression alone)

Run inside .venv-train from the project root:
    python eval/evaluate.py --h5 data/csi_cdlB_30kmh_cdlB_2GHz.h5 \
        --dyn checkpoints/dyn_gru_L64_N10_K4.pt
"""
import argparse
import csv
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import yaml
from torch.utils.data import DataLoader

from csi_lib.baselines import ar_predict, sample_and_hold
from csi_lib.data import (CSISequences, from_angular_delay, real_to_complex,
                          complex_to_real, split_drops)
from csi_lib.metrics import nmse_db, sgcs
from csi_lib.models import CSIAutoencoder, GRUDynamics, TransformerDynamics


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--h5", required=True)
    ap.add_argument("--dyn", required=True)
    ap.add_argument("--config", default="configs/baseline.yaml")
    ap.add_argument("--out", default="eval/results")
    ap.add_argument("--max-drops", type=int, default=500)
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config))
    sb = cfg["eval"]["subband_size"]
    period_ms = cfg["sampling"]["csi_period"] * 1e3
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    dck = torch.load(args.dyn, map_location=dev, weights_only=False)
    N, K, L = dck["N"], dck["K"], dck["latent"]
    ack = torch.load(dck["ae_ckpt"], map_location=dev, weights_only=False)
    ae = CSIAutoencoder(in_ch=2 * ack["rx"], tx=ack["tx"], freq=ack["F"],
                        latent_dim=L, width=ack.get("width", 32)).to(dev)
    ae.load_state_dict(ack["model"])
    ae.eval()
    dyn = (GRUDynamics(L) if dck["arch"] == "gru"
           else TransformerDynamics(L)).to(dev)
    dyn.load_state_dict(dck["model"])
    dyn.eval()
    z_mu, z_sd = dck["z_mu"].to(dev), dck["z_sd"].to(dev)

    with h5py.File(args.h5, "r") as hf:
        n_drops, T = hf["H"].shape[:2]
    _, _, te = split_drops(n_drops, cfg["eval"]["split"], cfg["dataset"]["seed"])
    te = te[:args.max_drops]
    dl = DataLoader(CSISequences(args.h5, te), batch_size=8, num_workers=4)

    methods = ["sample_hold", "ar2", "ae_dyn", "ae_only"]
    acc = {m: {"sgcs": torch.zeros(K), "nmse": torch.zeros(K), "n": 0}
           for m in methods}

    with torch.no_grad():
        for x, _ in dl:                      # x: [B, T, C, tx, F] real, ang-delay
            x = x.to(dev)
            Hc = real_to_complex(x)          # [B, T, rx, tx, F] complex ang-delay
            B = x.shape[0]
            # evaluation windows: stride over time to use the whole sequence
            for s in range(0, T - N - K + 1, N):
                obs_c = Hc[:, s:s + N]
                fut_c = Hc[:, s + N:s + N + K]
                fut_f = from_angular_delay(fut_c)          # freq domain, truth

                preds = {}
                preds["sample_hold"] = sample_and_hold(obs_c, K)
                preds["ar2"] = ar_predict(obs_c, K)

                z = ae.encode(x[:, s:s + N].flatten(0, 1)).view(B, N, -1)
                z = (z - z_mu) / z_sd
                z_pred = dyn.rollout(z, K) * z_sd + z_mu   # [B, K, L]
                dec = ae.decode(z_pred.flatten(0, 1))
                preds["ae_dyn"] = real_to_complex(
                    dec.view(B, K, *dec.shape[1:]))

                rec = ae(complex_to_real(fut_c).flatten(0, 1))
                preds["ae_only"] = real_to_complex(
                    rec.view(B, K, *rec.shape[1:]))

                for m, P in preds.items():
                    Pf = from_angular_delay(P)
                    for k in range(K):
                        acc[m]["sgcs"][k] += sgcs(Pf[:, k], fut_f[:, k], sb).item() * B
                        acc[m]["nmse"][k] += nmse_db(Pf[:, k], fut_f[:, k]).item() * B
                    acc[m]["n"] += B
                    
    os.makedirs(args.out, exist_ok=True)
    stamp = __import__("datetime").datetime.now().strftime("%Y%m%d_%H%M")
    horizons = [(k + 1) * period_ms for k in range(K)]

    csv_path = os.path.join(args.out, f"horizon_results_{stamp}.csv")
    png_path = os.path.join(args.out, f"horizon_curves_{stamp}.png")
    txt_path = os.path.join(args.out, f"summary_{stamp}.txt")

    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["method", "horizon_ms", "sgcs", "nmse_db"])
        for m in methods:
            n = acc[m]["n"]
            for k in range(K):
                w.writerow([m, horizons[k],
                            f"{acc[m]['sgcs'][k].item()/n:.5f}",
                            f"{acc[m]['nmse'][k].item()/n:.3f}"])

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for m in methods:
        n = acc[m]["n"]
        axes[0].plot(horizons, (acc[m]["sgcs"] / n).numpy(), "o-", label=m)
        axes[1].plot(horizons, (acc[m]["nmse"] / n).numpy(), "o-", label=m)
    axes[0].set(xlabel="prediction horizon [ms]", ylabel="SGCS", title="SGCS vs horizon")
    axes[1].set(xlabel="prediction horizon [ms]", ylabel="NMSE [dB]", title="NMSE vs horizon")
    fig.suptitle(f"{os.path.basename(args.h5)} | {os.path.basename(args.dyn)} | {stamp}",
                 fontsize=9)
    for ax in axes:
        ax.grid(True, alpha=0.3)
        ax.legend()
    fig.tight_layout()
    fig.savefig(png_path, dpi=150)

    # summary note: everything needed to reproduce this evaluation
    with open(txt_path, "w") as f:
        f.write(f"evaluated : {stamp}\n")
        f.write(f"dataset   : {args.h5}\n")
        f.write(f"dyn ckpt  : {args.dyn} (arch={dck['arch']}, N={N}, K={K})\n")
        f.write(f"ae ckpt   : {dck['ae_ckpt']} (L={L}, "
                f"width={ack.get('width', 32)}, val_sgcs={ack.get('val_sgcs', '?')})\n")
        f.write(f"config    : {args.config}, test drops={len(te)}\n\n")
        for m in methods:
            n = acc[m]["n"]
            line = "  ".join(f"{horizons[k]:.0f}ms:{acc[m]['sgcs'][k].item()/n:.4f}"
                             for k in range(K))
            f.write(f"{m:12s} SGCS  {line}\n")
    print(f"[eval] wrote {csv_path}\n       {png_path}\n       {txt_path}")

    for m in methods:
        n = acc[m]["n"]
        line = "  ".join(f"{horizons[k]:.0f}ms:{acc[m]['sgcs'][k].item()/n:.4f}"
                         for k in range(K))
        print(f"{m:12s} SGCS  {line}")


if __name__ == "__main__":
    main()
