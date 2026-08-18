"""FNO model used in the paper."""

import torch
import torch.nn as nn
from neuralop.models import FNO


class PositionalEncoding2D(nn.Module):
    """Sinusoidal latitude/longitude channels used before the FNO."""

    def __init__(self, image_size):
        super().__init__()
        height, width = image_size

        freq_x = torch.pi / (2 * width) * torch.arange(width)
        grid_x = torch.zeros(width)
        grid_x[::2] = torch.sin(freq_x[::2])
        grid_x[1::2] = torch.cos(freq_x[1::2])
        grid_x = grid_x.view(1, 1, 1, width).expand(1, 1, height, width)

        freq_y = torch.pi / (2 * height) * torch.arange(height)
        grid_y = torch.zeros(height)
        grid_y[::2] = torch.sin(freq_y[::2])
        grid_y[1::2] = torch.cos(freq_y[1::2])
        grid_y = grid_y.view(1, 1, height, 1).expand(1, 1, height, width)

        self.register_buffer("pos_x", grid_x, persistent=False)
        self.register_buffer("pos_y", grid_y, persistent=False)

    def forward(self, x):
        batch_size = x.shape[0]
        return torch.cat(
            (x,
             self.pos_x.expand(batch_size, -1, -1, -1),
             self.pos_y.expand(batch_size, -1, -1, -1)),
            dim=1,
        )


class OceanFNO(nn.Module):
    """Map one ocean state field to a future state field with an FNO."""

    def __init__(self,
                 image_size,
                 in_channels=44,
                 out_channels=44,
                 n_modes=16,
                 n_layers=12,
                 hidden_channels=256,
                 mlp_ratio=4.0,
                 dropout=0.5,
                 norm=None,
                 device="cpu"):
        super().__init__()
        if isinstance(n_modes, int):
            n_modes = (n_modes, n_modes)

        self.positional_encoding = PositionalEncoding2D(image_size)
        self.operator = FNO(
            n_modes=n_modes,
            n_layers=n_layers,
            hidden_channels=hidden_channels,
            in_channels=in_channels + 2,
            out_channels=out_channels,
            use_mlp=True,
            norm=norm,
            mlp=dict(dropout=dropout, expansion=mlp_ratio),
        )
        self.Co = out_channels
        self.to(device)

    def forward(self, x):
        return self.operator(self.positional_encoding(x))
