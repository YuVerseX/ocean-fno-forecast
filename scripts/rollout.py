"""Generate autoregressive forecasts from a trained experiment."""

from pathlib import Path

import click
import numpy as np
import torch

from ocean_fno_forecast.evaluation import Experiment


@click.command()
@click.option(
    "--expt-dir",
    required=True,
    type=click.Path(exists=True, file_okay=False, path_type=Path),
)
@click.option(
    "--data-file",
    required=True,
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
)
@click.option("--initial-times", required=True, help="Comma-separated dataset indices.")
@click.option("--timesteps", default=10, show_default=True, type=int)
@click.option("--output-dir", default=None, type=click.Path(file_okay=False, path_type=Path))
@click.option("--device", default="auto", show_default=True, type=click.Choice(["auto", "cpu", "cuda"]))
def main(expt_dir, data_file, initial_times, timesteps, output_dir, device):
    """Save one ``forecast_<index>.npy`` file per initial state."""
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        raise click.UsageError("CUDA was requested but is not available.")

    experiment = Experiment(expt_dir)
    experiment.recreate_model(device=device)
    output_dir = output_dir or expt_dir / "forecasts"
    output_dir.mkdir(parents=True, exist_ok=True)
    indices = [int(value.strip()) for value in initial_times.split(",") if value.strip()]
    if not indices:
        raise click.UsageError("At least one initial time is required.")

    for initial_time in indices:
        forecast = experiment.forecast(
            initial_time,
            timesteps,
            data_file,
            device=device,
        )
        output_file = output_dir / f"forecast_{initial_time}.npy"
        np.save(output_file, forecast)
        print(f"Saved {output_file}")


if __name__ == "__main__":
    main()
