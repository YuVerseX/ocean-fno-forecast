"""Load a trained experiment and generate autoregressive forecasts."""

import json
import os

import numpy as np
import torch

from ocean_fno_forecast.data import OceanDataset
from ocean_fno_forecast.models import OceanFNO, UNet


class Experiment:
    """Recreate a trained model from its output directory."""

    def __init__(self, expt_dir):
        self.expt_dir = expt_dir
        with open(os.path.join(expt_dir, "logfile.json"), encoding="utf-8") as stream:
            logs = json.load(stream)
        for key, value in logs.items():
            setattr(self, key, value)

    def recreate_model(self, epoch=None, device="cpu"):
        if epoch is None:
            epoch = self.best_vloss_epoch
        if self.modelstr == "fno":
            model = OceanFNO(
                image_size=[self.image_height, self.image_width],
                in_channels=self.in_channels,
                out_channels=self.out_channels,
                n_modes=self.nfmodes,
                n_layers=self.depth,
                hidden_channels=self.embed_dims,
                mlp_ratio=self.mlp_ratio,
                dropout=self.drop_rate,
                norm=getattr(self, "fnonorm", None),
                device=device,
            )
        elif self.modelstr == "unet":
            model = UNet(
                n_channels=self.in_channels,
                n_classes=self.out_channels,
                device=device,
            )
        else:
            raise ValueError(f"Unsupported model: {self.modelstr}")

        checkpoint = os.path.join(self.expt_dir, f"model_epoch_{epoch}")
        model.load_state_dict(torch.load(checkpoint, map_location=device))
        model.eval()
        self.model = model
        return model

    @torch.no_grad()
    def forecast(self, initial_time, timesteps, data_file, device="cpu"):
        """Return ``timesteps`` future states in the original physical units."""
        if timesteps < 1:
            raise ValueError("timesteps must be positive")
        dataset = OceanDataset(
            data_file,
            tslag=self.tslag,
            spinupts=self.spinupts,
            device=device,
        )
        if initial_time < 0 or initial_time >= len(dataset):
            raise IndexError("initial_time is outside the available forecast range")
        state = dataset[initial_time][0].unsqueeze(0).to(device)
        predictions = []
        for _ in range(timesteps):
            state = self.model(state)
            physical_state = (
                state.squeeze(0).cpu().numpy() * dataset.stdevs + dataset.means
            )
            predictions.append(physical_state.astype(np.float32, copy=False))
        return np.stack(predictions, axis=0)
