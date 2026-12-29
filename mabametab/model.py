import torch
from torch import nn


class Encoder(nn.Module):
    def __init__(self, width, hidden, latent):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(width, hidden), nn.BatchNorm1d(hidden), nn.LeakyReLU(0.2), nn.Identity(),
            nn.Linear(hidden, hidden // 2), nn.BatchNorm1d(hidden // 2), nn.LeakyReLU(0.2),
            nn.Identity(), nn.Linear(hidden // 2, latent),
        )

    def forward(self, x):
        return self.net(x)


class Decoder(nn.Module):
    def __init__(self, width, hidden, latent):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(latent, hidden // 2), nn.BatchNorm1d(hidden // 2), nn.LeakyReLU(0.2),
            nn.Identity(), nn.Linear(hidden // 2, hidden), nn.BatchNorm1d(hidden),
            nn.LeakyReLU(0.2), nn.Identity(), nn.Linear(hidden, width),
        )

    def forward(self, z):
        return self.net(z)


class MLPDiffusion(nn.Module):
    def __init__(self, latent, hidden):
        super().__init__()
        self.proj = nn.Linear(latent, hidden)
        self.mlp = nn.Sequential(
            nn.Linear(hidden, hidden * 2), nn.SiLU(), nn.Identity(),
            nn.Linear(hidden * 2, hidden * 2), nn.SiLU(), nn.Identity(),
            nn.Linear(hidden * 2, hidden), nn.SiLU(), nn.Identity(),
            nn.Linear(hidden, latent),
        )
        self.time_embed = nn.Sequential(nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, hidden))

    def forward(self, x, noise_labels):
        half = self.proj.out_features // 2
        freqs = (1 / 10000) ** (torch.arange(half, dtype=torch.float32, device=x.device) / half)
        angles = torch.outer(noise_labels, freqs)
        emb = self.time_embed(torch.cat([angles.cos(), angles.sin()], dim=1))
        return self.mlp(self.proj(x) + emb)


class Precond(nn.Module):
    def __init__(self, latent, hidden, sigma_data):
        super().__init__()
        self.sigma_data = sigma_data
        self.denoise_fn_F = MLPDiffusion(latent, hidden)

    def forward(self, z, sigma):
        sigma = sigma.expand(len(z), 1)
        denom = self.sigma_data**2 + sigma**2
        c_skip = self.sigma_data**2 / denom
        c_out = sigma * self.sigma_data / denom.sqrt()
        c_in = 1 / denom.sqrt()
        noise = self.denoise_fn_F(c_in * z, (sigma.log() / 4).flatten())
        return c_skip * z + c_out * noise


class MABAmetab(nn.Module):
    def __init__(self, width, n_batches, params):
        super().__init__()
        hidden, latent = params["hidden"], params["latent"]
        self.aemmd = nn.Module()
        self.aemmd.encoder = Encoder(width, hidden, latent)
        self.aemmd.decoders = nn.ModuleList(
            Decoder(width, hidden, latent) for _ in range(n_batches)
        )
        self.precond_denoiser = Precond(latent, hidden, params["sigma_data"])

    def forward(self, x, reference):
        return self.aemmd.decoders[reference](self.aemmd.encoder(x))
