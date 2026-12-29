from typing import NamedTuple

import torch
from sklearn.preprocessing import StandardScaler

from .model import MABAmetab

STEPS = 30


class InferenceModel(NamedTuple):
    network: MABAmetab
    scaler: StandardScaler
    seed: int


def load_model(path, columns, seed, device):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    if checkpoint["hpo_seed"] != seed or checkpoint["train_columns"] != list(columns):
        raise ValueError(f"Seed or feature order mismatch at {path}")
    stats = checkpoint.get("scalers", {}).get("standalone")
    if stats is None:
        raise ValueError(f"Missing feature scaling statistics at {path}")
    scaler = StandardScaler()
    scaler.mean_ = stats["mean"].numpy()
    scaler.scale_ = stats["scale"].numpy()
    scaler.n_features_in_ = len(scaler.mean_)

    torch.manual_seed(seed)
    network = MABAmetab(len(columns), len(checkpoint["batch_mapping"]), checkpoint["params"])
    network.load_state_dict(checkpoint["model_state_dict"])
    return InferenceModel(network.eval().to(device), scaler, seed)


@torch.no_grad()
def correct_batch(model, values, scaler, reference, device):
    scaled = torch.as_tensor(scaler.transform(values), dtype=torch.float32, device=device)
    result = torch.empty_like(scaled).copy_(model(scaled, reference))
    return scaler.inverse_transform(result.cpu().numpy())


@torch.no_grad()
def impute_diffusion(model, x, known, batches):
    encoder = model.aemmd.encoder
    denoise = model.precond_denoiser
    groups = [(model.aemmd.decoders[int(i)], batches == i) for i in torch.unique(batches)]

    def decode(z):
        values = torch.empty_like(x)
        for decoder, rows in groups:
            values[rows] = decoder(z[rows])
        return torch.where(known, x, values)

    means = torch.zeros(x.shape[1], device=x.device)
    for j in range(x.shape[1]):
        visible = x[:, j][known[:, j]]
        if visible.numel():
            means[j] = visible.mean()
    observed = encoder(torch.where(known, x, means))

    rho = 7
    high, low = 80.0 ** (1 / rho), 0.002 ** (1 / rho)
    steps = torch.arange(STEPS, dtype=torch.float32, device=x.device)
    levels = (high + steps / (STEPS - 1) * (low - high)) ** rho
    levels = torch.cat([levels, torch.zeros_like(levels[:1])])
    z = torch.randn_like(observed) * levels[0]
    for i, (current, following) in enumerate(zip(levels[:-1], levels[1:])):
        slope = (z - denoise(z, current)) / current
        proposal = z + (following - current) * slope
        if i < STEPS - 1:
            next_slope = (proposal - denoise(proposal, following)) / following
            proposal = z + (following - current) * (0.5 * slope + 0.5 * next_slope)
            clean = denoise(proposal, following)
            z = encoder(decode(clean))
            z = z + torch.randn_like(z) * following
        else:
            z = encoder(decode(proposal))
    return decode(z)
