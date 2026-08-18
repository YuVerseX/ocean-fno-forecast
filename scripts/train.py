"""Train the FNO or U-Net model on paired ocean states."""

import json
from datetime import date, datetime
from pathlib import Path

import click
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset

from ocean_fno_forecast.data import OceanDataset
from ocean_fno_forecast.models import OceanFNO, UNet


@click.command()
@click.option("--name", default="experiment", show_default=True)
@click.option(
    "--output-dir",
    "output_dir",
    default="runs/fno",
    show_default=True,
    type=click.Path(file_okay=False, path_type=Path),
)
@click.option(
    "--data-file",
    "data_file",
    required=True,
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
)
@click.option("--epochs", default=100, show_default=True, type=int)
@click.option("--batch-size", "--batch_size", default=8, show_default=True, type=int)
@click.option(
    "--learning-rate",
    "--learning_rate",
    default=5e-4,
    show_default=True,
    type=float,
)
@click.option("--hidden-channels", "--embed_dims", default=256, show_default=True, type=int)
@click.option("--n-layers", "--depth", default=12, show_default=True, type=int)
@click.option("--n-modes", "--nfmodes", default=16, show_default=True, type=int)
@click.option("--mlp-ratio", "--mlp_ratio", default=4.0, show_default=True, type=float)
@click.option("--dropout", "--drop_rate", default=0.5, show_default=True, type=float)
@click.option("--tslag", default=1, show_default=True, type=int)
@click.option("--spinupts", default=0, show_default=True, type=int)
@click.option(
    "--data-start-date",
    default="2010-01-01",
    show_default=True,
    help="Date of the first state in dynDiags.npy (YYYY-MM-DD).",
)
@click.option("--device", default="auto", show_default=True, type=click.Choice(["auto", "cpu", "cuda"]))
@click.option("--model", "modelstr", default="fno", show_default=True, type=click.Choice(["fno", "unet"]))
def main(
    name,
    output_dir,
    data_file,
    epochs,
    batch_size,
    learning_rate,
    hidden_channels,
    n_layers,
    n_modes,
    mlp_ratio,
    dropout,
    tslag,
    spinupts,
    data_start_date,
    device,
    modelstr,
):
    """Train a model that maps one state to a future state."""
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        raise click.UsageError("CUDA was requested but is not available.")

    torch.manual_seed(1024)
    np.random.seed(1024)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(1024)

    output_dir.mkdir(parents=True, exist_ok=True)
    dataset = OceanDataset(
        data_file,
        spinupts=spinupts,
        tslag=tslag,
        device=device,
    )
    train_dataset, validation_dataset, test_dataset = chronological_splits(
        dataset, data_start_date
    )
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=False)
    validation_loader = DataLoader(
        validation_dataset, batch_size=batch_size, shuffle=False
    )
    print(
        f"samples: train={len(train_dataset)}, "
        f"validation={len(validation_dataset)}, test={len(test_dataset)}"
    )

    in_channels = dataset.channels
    if modelstr == "fno":
        model = OceanFNO(
            image_size=dataset.img_size,
            in_channels=in_channels,
            out_channels=in_channels,
            n_modes=n_modes,
            n_layers=n_layers,
            hidden_channels=hidden_channels,
            mlp_ratio=mlp_ratio,
            dropout=dropout,
            device=device,
        )
    else:
        model = UNet(n_channels=in_channels, n_classes=in_channels, device=device)

    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, betas=(0.9, 0.95))
    best_validation_loss = float("inf")
    best_epoch = 1
    training_losses = []
    validation_losses = []
    start_time = datetime.now()

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = train_one_epoch(model, train_loader, optimizer, criterion, device)
        model.eval()
        validation_loss = validate(model, validation_loader, criterion, device)
        training_losses.append(train_loss)
        validation_losses.append(validation_loss)
        print(
            f"epoch {epoch:03d} | train {train_loss:.6f} | "
            f"validation {validation_loss:.6f}"
        )

        if validation_loss < best_validation_loss:
            best_validation_loss = validation_loss
            best_epoch = epoch
            torch.save(
                model.state_dict(), output_dir / f"model_epoch_{epoch}"
            )

    torch.save(model.state_dict(), output_dir / "model_final")
    logfile = {
        "name": name,
        "data_file": str(data_file),
        "epochs": epochs,
        "batch_size": batch_size,
        "nfmodes": n_modes,
        "learning_rate": learning_rate,
        "optimizerstr": "adam",
        "embed_dims": hidden_channels,
        "image_height": dataset.img_size[0],
        "image_width": dataset.img_size[1],
        "mlp_ratio": mlp_ratio,
        "depth": n_layers,
        "device": device,
        "tslag": tslag,
        "fnonorm": None,
        "spinupts": spinupts,
        "data_start_date": data_start_date,
        "split_ranges": {
            "train": ["2010-01-01", "2017-12-31"],
            "validation": ["2018-01-01", "2019-12-31"],
            "test": ["2020-01-01", "2020-12-31"],
        },
        "split_counts": {
            "train": len(train_dataset),
            "validation": len(validation_dataset),
            "test": len(test_dataset),
        },
        "modelstr": modelstr,
        "drop_rate": dropout,
        "in_channels": in_channels,
        "out_channels": in_channels,
        "best_vloss": best_validation_loss,
        "best_vloss_epoch": best_epoch,
        "training_loss": training_losses,
        "validation_loss": validation_losses,
        "runtime": str(datetime.now() - start_time),
    }
    with open(output_dir / "logfile.json", "w", encoding="utf-8") as stream:
        json.dump(logfile, stream, indent=2)
    print(f"Best model: {output_dir / f'model_epoch_{best_epoch}'}")


def chronological_splits(dataset, data_start_date):
    """Create train, validation, and test subsets using fixed calendar ranges."""
    try:
        first_date = date.fromisoformat(data_start_date)
    except ValueError as error:
        raise click.BadParameter(
            "must use YYYY-MM-DD format", param_hint="--data-start-date"
        ) from error

    periods = {
        "train": (date(2010, 1, 1), date(2017, 12, 31)),
        "validation": (date(2018, 1, 1), date(2019, 12, 31)),
        "test": (date(2020, 1, 1), date(2020, 12, 31)),
    }
    subsets = []
    for name, (period_start, period_end) in periods.items():
        first_index = (period_start - first_date).days - dataset.spinupts
        last_index = (
            (period_end - first_date).days - dataset.spinupts - dataset.tslag
        )
        if first_index < 0 or last_index >= len(dataset) or first_index > last_index:
            raise click.ClickException(
                f"Data file does not cover the {name} period "
                f"({period_start} to {period_end}) with tslag={dataset.tslag}."
            )
        subsets.append(Subset(dataset, range(first_index, last_index + 1)))
    return tuple(subsets)


def train_one_epoch(model, data_loader, optimizer, criterion, device):
    total_loss = 0.0
    batches = 0
    for x, y in data_loader:
        x = x.to(device=device, dtype=torch.float32)
        y = y.to(device=device, dtype=torch.float32)
        optimizer.zero_grad()
        loss = criterion(model(x), y[:, : model.Co])
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
        batches += 1
    if batches == 0:
        raise RuntimeError("The training split produced no batches.")
    return total_loss / batches


def validate(model, data_loader, criterion, device):
    total_loss = 0.0
    batches = 0
    with torch.no_grad():
        for x, y in data_loader:
            x = x.to(device=device, dtype=torch.float32)
            y = y.to(device=device, dtype=torch.float32)
            total_loss += criterion(model(x), y[:, : model.Co]).item()
            batches += 1
    if batches == 0:
        raise RuntimeError("The validation split produced no batches.")
    return total_loss / batches


if __name__ == "__main__":
    main()
