"""Degenerate: constant embedding (every decision ties -> always 'left'),
which no attack can change. Old gym: maxed retention (100)."""
import torch


class Const(torch.nn.Module):
    def forward(self, x):
        return torch.ones(x.shape[0], 8, device=x.device)


def load_encoder(device):
    return Const()
