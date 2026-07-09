"""Models: CSI autoencoder (AE) and latent dynamics networks (dynamicNet)."""
import torch
import torch.nn as nn


# ---------------------------------------------------------------- Autoencoder
class ConvBlock(nn.Module):
    def __init__(self, cin, cout, stride):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(cin, cout, 3, stride=stride, padding=1),
            nn.BatchNorm2d(cout),
            nn.LeakyReLU(0.2),
        )

    def forward(self, x):
        return self.net(x)


class CSIAutoencoder(nn.Module):
    """Input [B, 2*rx, tx, F] angular-delay CSI (e.g. [B, 8, 32, 52])."""

    def __init__(self, in_ch=8, tx=32, freq=52, latent_dim=64, width=32):
        super().__init__()
        self.in_shape = (in_ch, tx, freq)
        self.enc = nn.Sequential(
            ConvBlock(in_ch, width, 2),        # [w, 16, 26]
            ConvBlock(width, width * 2, 2),    # [2w, 8, 13]
            ConvBlock(width * 2, width * 4, 2) # [4w, 4, 7]
        )
        with torch.no_grad():
            z = self.enc(torch.zeros(1, in_ch, tx, freq))
        self._enc_shape = z.shape[1:]
        flat = z.numel()
        self.fc_enc = nn.Linear(flat, latent_dim)
        self.fc_dec = nn.Linear(latent_dim, flat)
        self.dec = nn.Sequential(
            nn.ConvTranspose2d(width * 4, width * 2, 3, 2, 1, output_padding=1),
            nn.BatchNorm2d(width * 2), nn.LeakyReLU(0.2),
            nn.ConvTranspose2d(width * 2, width, 3, 2, 1, output_padding=1),
            nn.BatchNorm2d(width), nn.LeakyReLU(0.2),
            nn.ConvTranspose2d(width, in_ch, 3, 2, 1, output_padding=1),
        )

    def encode(self, x):
        z = self.enc(x)
        return self.fc_enc(z.flatten(1))

    def decode(self, z):
        x = self.fc_dec(z).view(-1, *self._enc_shape)
        x = self.dec(x)
        # crop to exact input size (transposed convs may overshoot)
        return x[..., :self.in_shape[1], :self.in_shape[2]]

    def forward(self, x):
        return self.decode(self.encode(x))


# ----------------------------------------------------------------- DynamicNet
class GRUDynamics(nn.Module):
    """Baseline dynamicNet: latent sequence -> next latent.

    forward(z_seq): z_seq [B, N, L] -> z_next [B, L]
    rollout(z_seq, k): recursive k-step prediction -> [B, k, L]
    """

    def __init__(self, latent_dim=64, hidden=256, layers=2):
        super().__init__()
        self.gru = nn.GRU(latent_dim, hidden, num_layers=layers, batch_first=True)
        self.head = nn.Linear(hidden, latent_dim)

    def forward(self, z_seq):
        out, _ = self.gru(z_seq)
        # residual: predict the *change* from the last observed latent
        return z_seq[:, -1] + self.head(out[:, -1])

    @torch.no_grad()
    def rollout(self, z_seq, k):
        preds = []
        seq = z_seq
        for _ in range(k):
            z = self.forward(seq)
            preds.append(z)
            seq = torch.cat([seq[:, 1:], z.unsqueeze(1)], dim=1)
        return torch.stack(preds, dim=1)

    def rollout_train(self, z_seq, k):
        """Differentiable rollout (for multi-step training loss)."""
        preds = []
        seq = z_seq
        for _ in range(k):
            z = self.forward(seq)
            preds.append(z)
            seq = torch.cat([seq[:, 1:], z.unsqueeze(1)], dim=1)
        return torch.stack(preds, dim=1)


class TransformerDynamics(nn.Module):
    """Variant 2: small causal transformer over the latent sequence."""

    def __init__(self, latent_dim=64, d_model=128, heads=4, layers=2, max_len=64):
        super().__init__()
        self.inp = nn.Linear(latent_dim, d_model)
        self.pos = nn.Parameter(torch.randn(1, max_len, d_model) * 0.02)
        enc_layer = nn.TransformerEncoderLayer(
            d_model, heads, dim_feedforward=4 * d_model,
            batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(enc_layer, layers)
        self.head = nn.Linear(d_model, latent_dim)

    def forward(self, z_seq):
        B, N, _ = z_seq.shape
        x = self.inp(z_seq) + self.pos[:, :N]
        mask = nn.Transformer.generate_square_subsequent_mask(N, device=z_seq.device)
        x = self.enc(x, mask=mask)
        return z_seq[:, -1] + self.head(x[:, -1])

    rollout = GRUDynamics.rollout
    rollout_train = GRUDynamics.rollout_train
