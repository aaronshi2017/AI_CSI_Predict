#!/usr/bin/env python3
"""TC-07: feedback overhead — latent quantization vs reconstruction SGCS.

Quantizes the AE latent uniformly to B bits per dimension (B in --bits),
measures test-set SGCS, and reports feedback bits per CSI report next to a
Rel-16 eType II reference range.

Place in eval/, run inside .venv-train from the project root:
    python eval/tc07_quantization.py --h5 data/csi_cdlB_30kmh_cdlB_2GHz.h5 \
        --ae checkpoints/ae_L256_w64.pt
"""
import argparse
import csv
import datetime
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import h5py
import torch
import yaml
from torch.utils.data import DataLoader

from csi_lib.data import (CSIFrames, from_angular_delay, real_to_complex,
                          split_drops)
from csi_lib.metrics import sgcs
from csi_lib.models import CSIAutoencoder

ETYPE2_REF_BITS = (300, 750)  # typical Rel-16 eType II payload range per report


def quantize(z, lo, hi, bits):
    """Uniform quantization of z to 2^bits levels within per-dim [lo, hi]."""
    levels = 2 ** bits - 1
    zc = z.clamp(lo, hi)
    q = torch.round((zc - lo) / (hi - lo) * levels)
    return q / levels * (hi - lo) + lo


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--h5", required=True)
    ap.add_argument("--ae", required=True)
    ap.add_argument("--config", default="configs/baseline.yaml")
    ap.add_argument("--bits", type=int, nargs="+", default=[2, 4, 6, 8])
    ap.add_argument("--out", default="eval/results/tc07")
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config))
    sb = cfg["eval"]["subband_size"]
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    ck = torch.load(args.ae, map_location=dev, weights_only=False)
    L = ck["latent"]
    ae = CSIAutoencoder(in_ch=2 * ck["rx"], tx=ck["tx"], freq=ck["F"],
                        latent_dim=L, width=ck.get("width", 32)).to(dev)
    ae.load_state_dict(ck["model"])
    ae.eval()

    with h5py.File(args.h5, "r") as hf:
        n_drops = hf["H"].shape[0]
    tr, va, te = split_drops(n_drops, cfg["eval"]["split"], cfg["dataset"]["seed"])

    # ---- calibration: per-dim latent range from the validation split
    dl_cal = DataLoader(CSIFrames(args.h5, va, frames_per_drop=5),
                        batch_size=256, num_workers=4)
    lo = torch.full((L,), float("inf"), device=dev)
    hi = torch.full((L,), float("-inf"), device=dev)
    with torch.no_grad():
        for x in dl_cal:
            z = ae.encode(x.to(dev))
            lo = torch.minimum(lo, z.min(0).values)
            hi = torch.maximum(hi, z.max(0).values)

    # ---- test-set SGCS per bit width (float32 = no quantization reference)
    dl_te = DataLoader(CSIFrames(args.h5, te, frames_per_drop=5),
                       batch_size=256, num_workers=4)
    variants = [("float32", None)] + [(f"{b}bit", b) for b in args.bits]
    scores = {name: [0.0, 0] for name, _ in variants}
    with torch.no_grad():
        for x in dl_te:
            x = x.to(dev)
            H_t = from_angular_delay(real_to_complex(x))
            z = ae.encode(x)
            for name, b in variants:
                zq = z if b is None else quantize(z, lo, hi, b)
                H_p = from_angular_delay(real_to_complex(ae.decode(zq)))
                scores[name][0] += sgcs(H_p, H_t, sb).item() * len(x)
                scores[name][1] += len(x)

    os.makedirs(args.out, exist_ok=True)
    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M")
    csv_path = os.path.join(args.out, f"tc07_results_{stamp}.csv")
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["variant", "bits_per_report", "sgcs",
                    "ratio_vs_etype2_min", "ratio_vs_etype2_max"])
        print(f"\nlatent dim L={L}; eType II reference: "
              f"{ETYPE2_REF_BITS[0]}-{ETYPE2_REF_BITS[1]} bits/report\n")
        print(f"{'variant':10s} {'bits/report':>12s} {'SGCS':>8s} {'vs eType II':>14s}")
        for name, b in variants:
            s = scores[name][0] / scores[name][1]
            bits = L * 32 if b is None else L * b
            r0, r1 = bits / ETYPE2_REF_BITS[0], bits / ETYPE2_REF_BITS[1]
            w.writerow([name, bits, f"{s:.5f}", f"{r0:.2f}", f"{r1:.2f}"])
            print(f"{name:10s} {bits:12d} {s:8.4f} {r0:6.2f}x-{r1:.2f}x")
    print(f"\n[tc07] wrote {csv_path}")
    print("note: the prediction use case amortizes one report over K future"
          " slots; divide bits/report by K for the effective overhead.")


if __name__ == "__main__":
    main()