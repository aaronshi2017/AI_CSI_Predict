#!/usr/bin/env python3
"""TC-08: model complexity — parameters, MACs, and inference latency.

Counts parameters and multiply-accumulates (Conv2d/ConvTranspose2d/Linear via
hooks, GRU analytically), then times single-CSI-report inference on GPU and
CPU (CPU as a rough UE-hardware proxy).

Place in eval/, run inside .venv-train from the project root:
    python eval/tc08_complexity.py --ae checkpoints/ae_L256_w64.pt \
        --dyn checkpoints/dyn_gru_L256_N10_K4.pt
"""
import argparse
import datetime
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn as nn

from csi_lib.models import CSIAutoencoder, GRUDynamics, TransformerDynamics


def count_macs(model, *inputs):
    """MACs for Conv2d / ConvTranspose2d / Linear via forward hooks."""
    macs = [0]

    def hook(mod, inp, out):
        if isinstance(mod, nn.Conv2d) or isinstance(mod, nn.ConvTranspose2d):
            k = mod.kernel_size[0] * mod.kernel_size[1]
            cin = mod.in_channels // mod.groups
            spatial = out.shape[-2] * out.shape[-1]
            macs[0] += k * cin * mod.out_channels * spatial
        elif isinstance(mod, nn.Linear):
            macs[0] += mod.in_features * mod.out_features * out[..., 0].numel() \
                if out.dim() > 2 else mod.in_features * mod.out_features * out.shape[0]

    hs = [m.register_forward_hook(hook) for m in model.modules()
          if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d, nn.Linear))]
    with torch.no_grad():
        model(*inputs)
    for h in hs:
        h.remove()
    return macs[0]


def gru_macs(gru: nn.GRU, seq_len: int):
    """Analytic MACs for an nn.GRU over seq_len steps (batch 1)."""
    total = 0
    inp = gru.input_size
    for layer in range(gru.num_layers):
        h = gru.hidden_size
        total += seq_len * 3 * h * (inp + h)
        inp = h
    return total


def timeit(fn, dev, reps=200, warmup=20):
    for _ in range(warmup):
        fn()
    if dev == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(reps):
        fn()
    if dev == "cuda":
        torch.cuda.synchronize()
    return (time.perf_counter() - t0) / reps * 1e3  # ms


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ae", required=True)
    ap.add_argument("--dyn", required=True)
    ap.add_argument("--N", type=int, default=10)
    ap.add_argument("--K", type=int, default=4)
    ap.add_argument("--out", default="eval/results/tc08")
    args = ap.parse_args()

    ack = torch.load(args.ae, map_location="cpu", weights_only=False)
    dck = torch.load(args.dyn, map_location="cpu", weights_only=False)
    L = ack["latent"]

    def build(dev):
        ae = CSIAutoencoder(in_ch=2 * ack["rx"], tx=ack["tx"], freq=ack["F"],
                            latent_dim=L, width=ack.get("width", 32)).to(dev)
        ae.load_state_dict(ack["model"])
        ae.eval()
        dyn = (GRUDynamics(L) if dck["arch"] == "gru"
               else TransformerDynamics(L)).to(dev)
        dyn.load_state_dict(dck["model"])
        dyn.eval()
        return ae, dyn

    ae, dyn = build("cpu")
    p_enc = sum(p.numel() for n, p in ae.named_parameters()
                if n.startswith(("enc", "fc_enc")))
    p_dec = sum(p.numel() for p in ae.parameters()) - p_enc
    p_dyn = sum(p.numel() for p in dyn.parameters())

    x1 = torch.zeros(1, 2 * ack["rx"], ack["tx"], ack["F"])
    z1 = torch.zeros(1, L)
    zN = torch.zeros(1, args.N, L)
    macs_enc = count_macs(ae.enc, x1) + L * ae.fc_enc.in_features
    macs_dec = count_macs(ae.dec, ae.fc_dec(z1).view(1, *ae._enc_shape)) \
        + L * ae.fc_dec.out_features
    macs_dyn = (gru_macs(dyn.gru, args.N) * args.K
                if dck["arch"] == "gru" else float("nan"))

    lines = [
        f"TC-08 complexity report  {datetime.datetime.now():%Y-%m-%d %H:%M}",
        f"ae ckpt : {args.ae} (L={L}, width={ack.get('width', 32)})",
        f"dyn ckpt: {args.dyn} (arch={dck['arch']}, N={args.N}, K={args.K})",
        "",
        f"{'component':16s} {'params':>12s} {'MACs/inference':>16s}",
        f"{'AE encoder':16s} {p_enc:12,d} {macs_enc:16,.0f}",
        f"{'AE decoder':16s} {p_dec:12,d} {macs_dec:16,.0f}",
        f"{'dynamicNet':16s} {p_dyn:12,d} {macs_dyn:16,.0f}  (K-step rollout)",
        "",
    ]

    for dev in (["cuda"] if torch.cuda.is_available() else []) + ["cpu"]:
        ae_d, dyn_d = build(dev)
        x = x1.to(dev)
        zn = zN.to(dev)
        with torch.no_grad():
            t_enc = timeit(lambda: ae_d.encode(x), dev)
            t_roll = timeit(lambda: dyn_d.rollout(zn, args.K), dev)
            zk = dyn_d.rollout(zn, args.K).flatten(0, 1)
            t_dec = timeit(lambda: ae_d.decode(zk), dev)
        lines.append(f"[{dev}] encode 1 frame: {t_enc:7.3f} ms | "
                     f"rollout K={args.K}: {t_roll:7.3f} ms | "
                     f"decode K frames: {t_dec:7.3f} ms | "
                     f"total: {t_enc + t_roll + t_dec:7.3f} ms")

    report = "\n".join(lines)
    print(report)
    os.makedirs(args.out, exist_ok=True)
    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M")
    path = os.path.join(args.out, f"tc08_report_{stamp}.txt")
    with open(path, "w") as f:
        f.write(report + "\n")
    print(f"\n[tc08] wrote {path}")


if __name__ == "__main__":
    main()