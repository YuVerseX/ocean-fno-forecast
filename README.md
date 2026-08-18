# Ocean FNO Forecast

Code for **Prediction of three-dimensional ocean temperature, salinity and current fields based on Fourier neural operators**, published in *Ocean Modelling*.

- Article: [10.1016/j.ocemod.2025.102674](https://doi.org/10.1016/j.ocemod.2025.102674)
- License: [MIT](LICENSE)

This repository contains the reusable FNO and U-Net models, the training entry point, NetCDF preprocessing utilities, and a small autoregressive rollout entry point. Full ocean data, trained weights, logs, and generated outputs are not included. A tiny real-data sample is provided only for checking the data-loading and model-forward path.

## Layout

```text
src/ocean_fno_forecast/       models, dataset, and rollout support
scripts/train.py              model training
scripts/rollout.py            autoregressive forecasts
scripts/preprocess/            NetCDF depth interpolation
data/README.md                external data contract
data/demo/                    tiny real-data sample (no weights)
```

## Installation

```bash
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows: .venv\Scripts\Activate.ps1
python -m pip install -e .
```

Install the optional NetCDF conversion dependencies only when needed:

```bash
python -m pip install -e ".[preprocess]"
```

Conda users can create an equivalent environment with:

```bash
conda create -n ocean-fno python=3.10 pip
conda activate ocean-fno
python -m pip install -e ".[preprocess]"
```

For an NVIDIA GPU, install the CUDA build of the pinned PyTorch versions before
installing this project:

```bash
python -m pip install torch==2.0.1+cu118 torchvision==0.15.2+cu118 --index-url https://download.pytorch.org/whl/cu118
python -m pip install -e ".[preprocess]"
```

## Data

Prepare the external files described in [`data/README.md`](data/README.md). The training file is a NumPy array with shape `[time, 44, 144, 144]`; the normalization file must be named `dynDiagsStats1.npz` and contain `timemeans` and `timestdevs` arrays with shape `[44, 144, 144]`.

## Train

```bash
python scripts/train.py \
  --data-file /path/to/dynDiags.npy \
  --output-dir runs/fno
```

The default model is the FNO. Select the U-Net baseline with `--model unet`. Each sample maps one normalized ocean state to the state `tslag` time steps later. Training uses mean squared error and saves the best model, the final model, and `logfile.json` under the output directory.

The default chronological split is 2010-2017 for training, 2018-2019 for validation, and 2020 for the held-out test period. The first state in the NumPy file is assumed to be `2010-01-01`; override it with `--data-start-date` when preparing an equivalent daily time axis.

## Demo

`data/demo/demo.npy` contains four consecutive real states with shape `[4, 44, 32, 32]`; `data/demo/dynDiagsStats1.npz` contains the matching normalization statistics. The sample is intentionally small and is not suitable for the calendar-based training split or for reproducing paper results. No model weights are included.

Run a lightweight forward pass with a randomly initialized FNO:

```bash
python -c "import torch; from ocean_fno_forecast.data import OceanDataset; from ocean_fno_forecast.models import OceanFNO; d=OceanDataset('data/demo/demo.npy'); x,_=d[0]; m=OceanFNO(image_size=d.img_size,in_channels=d.channels,out_channels=d.channels,n_modes=4,n_layers=2,hidden_channels=16,dropout=0.0); print(m(x.unsqueeze(0)).shape)"
```

The expected output shape is `torch.Size([1, 44, 32, 32])`.

## Rollout

```bash
python scripts/rollout.py \
  --expt-dir runs/fno \
  --data-file /path/to/dynDiags.npy \
  --initial-times 0,10,20 \
  --timesteps 10
```

Each initial time produces `forecast_<index>.npy` with shape `[timesteps, 44, 144, 144]` in the original physical units.

## NetCDF preprocessing

For an interpolated NetCDF file containing `uo`, `vo`, `thetao`, and `so`:

```bash
python scripts/preprocess/interpolate_ocean_data.py \
  --input-file /path/to/raw.nc \
  --output-file /path/to/interpolated.nc

python -m ocean_fno_forecast.data.numpy_dataset \
  --xarray-data-file /path/to/interpolated.nc
```

The conversion command writes `dynDiags.npy` and `dynDiagsStats1.npz` next to the NetCDF file by default. See [`data/README.md`](data/README.md) for the channel order and depth levels.

## Citation

Please cite the associated article when using this code. The metadata is also available in [`CITATION.cff`](CITATION.cff).
