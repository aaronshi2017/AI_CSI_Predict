# ai_csi_predict — AI/ML CSI Prediction Lab (3GPP Rel-18 / TR 38.843)

Latent-space CSI prediction: autoencoder (AE) + dynamicNet, evaluated with
3GPP intermediate KPIs (SGCS, NMSE) against non-AI baselines.
See the companion Lab Design document for objectives and test cases.

## Layout

```
configs/baseline.yaml        # TR 38.843-aligned assumptions (Section 4.1)
datagen/generate_dataset.py  # Sionna 2.x, TR 38.901 CDL -> HDF5   [.venv-datagen]
csi_lib/data.py              # datasets, domain transforms          [.venv-train]
csi_lib/models.py            # CSIAutoencoder, GRU/Transformer dynamicNet
csi_lib/baselines.py         # sample-and-hold, AR(2)
csi_lib/metrics.py           # SGCS, NMSE
training/train_ae.py         # TC-01
training/train_dynamicnet.py # TC-02/03
eval/evaluate.py             # horizon curves (headline plot)
```

## Workflow

```bash
# 1. generate data (~min on RTX 4070; ~9 GB for 10k drops)
source .venv-datagen/bin/activate
python datagen/generate_dataset.py --config configs/baseline.yaml
deactivate

# 2. train AE (TC-01; repeat with --latent 32/128 for the sweep)
source .venv-train/bin/activate
python training/train_ae.py --h5 data/csi_cdlB_30kmh_cdlB_2GHz.h5 --latent 64

# 3. train dynamicNet (GRU baseline; --arch transformer for variant 2)
python training/train_dynamicnet.py --h5 data/csi_cdlB_30kmh_cdlB_2GHz.h5 \
    --ae checkpoints/ae_L64.pt --arch gru

# 4. evaluate: SGCS/NMSE vs horizon, all methods
python eval/evaluate.py --h5 data/csi_cdlB_30kmh_cdlB_2GHz.h5 \
    --dyn checkpoints/dyn_gru_L64_N10_K4.pt
# -> eval/results/horizon_curves.png, horizon_results.csv

tensorboard --logdir runs   # training curves
```

## What to expect (sanity anchors)

- `sample_hold` SGCS must decay with horizon, faster at higher speed
  (2 GHz / 30 km/h: Doppler ~55 Hz). If it doesn't, data generation is wrong.
- `ae_only` is the ceiling any latent method can reach at that latent dim.
- `ae_dyn` should sit between `ar2` and `ae_only`; error grows with
  recursive rollout depth.

## Notes / gotchas

- **Two venvs**: datagen scripts need Sionna+TF (`.venv-datagen`); everything
  else needs PyTorch (`.venv-train`). HDF5 files are the only interface.
- `import sionna.phy` (not `import sionna`) — avoids the ray-tracing/LLVM
  dependency.
- Angular-delay transforms are unitary (`norm="ortho"`), so MSE in that
  domain equals MSE in the frequency/antenna domain.
- At 120 km/h and 5 ms CSI periodicity the fading process is undersampled
  (Doppler 222 Hz > Nyquist 100 Hz). Real systems face the same; interpret
  those results accordingly.
- Speed/scenario generalization (TC-04/05): edit `speeds_kmh` /
  `cdl_model` in a copy of the config, regenerate, evaluate a model trained
  on the baseline set against the new file.
