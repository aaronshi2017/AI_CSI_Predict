#!/usr/bin/env python3
"""Generate time-series CSI datasets with Sionna (TR 38.901 CDL).

Run inside the .venv-datagen environment:
    python datagen/generate_dataset.py --config configs/baseline.yaml

Output: one HDF5 file per UE speed in <out_dir>/, dataset "H" of shape
[num_drops, num_samples, num_rx_ant, num_tx_ports, num_prb], complex64.
Sampling period = csi_period (e.g. 5 ms). Config stored as file attrs.

Verified against Sionna 2.0.x API (sionna.phy.channel.tr38901).
"""
import argparse
import os
import time

import h5py
import numpy as np
import yaml
import tensorflow as tf
for _g in tf.config.list_physical_devices("GPU"):
    tf.config.experimental.set_memory_growth(_g, True)

from sionna.phy.channel import cir_to_ofdm_channel, subcarrier_frequencies
from sionna.phy.channel.tr38901 import CDL, PanelArray


def build_arrays(cfg):
    a = cfg["antennas"]
    fc = float(cfg["channel"]["carrier_frequency"])
    bs_array = PanelArray(
        num_rows_per_panel=a["bs_rows"], num_cols_per_panel=a["bs_cols"],
        polarization=a["bs_polarization"], polarization_type=a["bs_polarization_type"],
        antenna_pattern=a["bs_pattern"], carrier_frequency=fc)
    ut_array = PanelArray(
        num_rows_per_panel=a["ut_rows"], num_cols_per_panel=a["ut_cols"],
        polarization=a["ut_polarization"], polarization_type=a["ut_polarization_type"],
        antenna_pattern=a["ut_pattern"], carrier_frequency=fc)
    return bs_array, ut_array


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/baseline.yaml")
    args = ap.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    ch, ds, smp = cfg["channel"], cfg["dataset"], cfg["sampling"]
    seed = int(ds["seed"])
    tf.random.set_seed(seed)
    np.random.seed(seed)

    bs_array, ut_array = build_arrays(cfg)

    num_prb = int(ch["num_prb"])
    scs = float(ch["subcarrier_spacing"])
    # One representative tone per PRB (PRB spacing = 12 * SCS)
    frequencies = subcarrier_frequencies(num_prb, 12.0 * scs)

    T = int(smp["num_samples"])
    fs = 1.0 / float(smp["csi_period"])  # CSI sampling frequency, e.g. 200 Hz
    num_drops = int(ds["num_drops"])
    bsz = int(ds["gen_batch_size"])

    out_dir = ds.get("out_dir", "data")
    os.makedirs(out_dir, exist_ok=True)

    for speed_kmh in ds["speeds_kmh"]:
        speed_ms = float(speed_kmh) / 3.6
        cdl = CDL(model=ch["cdl_model"],
                  delay_spread=float(ch["delay_spread"]),
                  carrier_frequency=float(ch["carrier_frequency"]),
                  ut_array=ut_array, bs_array=bs_array,
                  direction=ch["direction"],
                  min_speed=speed_ms, max_speed=speed_ms)

        fname = os.path.join(
            out_dir, f"csi_cdl{ch['cdl_model']}_{speed_kmh}kmh_{cfg['scenario_name']}.h5")
        print(f"[gen] {fname}: {num_drops} drops x {T} samples @ {1e3/fs:.1f} ms, "
              f"speed {speed_kmh} km/h")

        with h5py.File(fname, "w") as hf:
            H_ds = None
            done = 0
            t0 = time.time()
            while done < num_drops:
                b = min(bsz, num_drops - done)
                # a: [b, num_rx, num_rx_ant, num_tx, num_tx_ant, num_paths, T]
                a, tau = cdl(b, T, fs)
                # h: [b, num_rx, num_rx_ant, num_tx, num_tx_ant, T, num_prb]
                h = cir_to_ofdm_channel(frequencies, a, tau, normalize=True)
                h = tf.squeeze(h, axis=[1, 3])          # [b, rx, tx, T, F]
                h = tf.transpose(h, [0, 3, 1, 2, 4])    # [b, T, rx, tx, F]
                h = h.numpy().astype(np.complex64)

                if H_ds is None:
                    shape = (num_drops,) + h.shape[1:]
                    H_ds = hf.create_dataset(
                        "H", shape=shape, dtype=np.complex64,
                        chunks=(1,1) + h.shape[2:])
                H_ds[done:done + b] = h
                done += b
                el = time.time() - t0
                print(f"  {done}/{num_drops} drops "
                      f"({el:.0f}s, {done/max(el,1e-9):.1f} drops/s)", flush=True)

            hf.attrs["config"] = yaml.dump(cfg)
            hf.attrs["speed_kmh"] = float(speed_kmh)
            hf.attrs["csi_period_s"] = float(smp["csi_period"])
            hf.attrs["shape_doc"] = "H[drop, time, rx_ant, tx_port, prb] complex64"
        print(f"[gen] wrote {fname}")


if __name__ == "__main__":
    main()
