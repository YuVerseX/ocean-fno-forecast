"""Convert interpolated ocean data and load paired NumPy states."""

import os

import click
import numpy as np
import torch
from torch.utils.data import Dataset


VARIABLES = ("uo", "vo", "thetao", "so")
TARGET_DEPTHS = (0.5, 10, 20, 30, 50, 75, 100, 150, 200, 250, 300)
TARGET_GRID = (144, 144)


@click.command()
@click.option(
    "--xarray-data-file",
    required=True,
    type=click.Path(exists=True, dir_okay=False),
)
@click.option(
    "--output-file",
    default=None,
    type=click.Path(dir_okay=False),
    help="Output NumPy file (default: dynDiags.npy next to the input).",
)
@click.option(
    "--stats-file",
    default=None,
    type=click.Path(dir_okay=False),
    help="Output statistics file (default: dynDiagsStats1.npz next to the input).",
)
@click.option(
    "--target-depths",
    default=",".join(str(depth) for depth in TARGET_DEPTHS),
    show_default=True,
    help="Comma-separated depth levels expected in the interpolated NetCDF file.",
)
def save_numpy_file_from_xarray(
    xarray_data_file, output_file, stats_file, target_depths
):
    """Create the NumPy array and normalization statistics used by training."""
    data_dir = os.path.dirname(xarray_data_file)
    output_file = output_file or os.path.join(data_dir, "dynDiags.npy")
    stats_file = stats_file or os.path.join(data_dir, "dynDiagsStats1.npz")
    for path in (output_file, stats_file):
        parent = os.path.dirname(os.path.abspath(path))
        os.makedirs(parent, exist_ok=True)

    try:
        import xarray as xr
    except ImportError as error:
        raise click.ClickException(
            "xarray is required for NetCDF conversion; install the preprocess extras."
        ) from error

    try:
        expected_depths = np.asarray(
            [float(value.strip()) for value in target_depths.split(",")], dtype=float
        )
    except ValueError as error:
        raise click.BadParameter("must be comma-separated numbers", param_hint="--target-depths") from error
    if expected_depths.size != len(TARGET_DEPTHS):
        raise click.BadParameter(
            f"must contain exactly {len(TARGET_DEPTHS)} levels",
            param_hint="--target-depths",
        )

    with xr.open_dataset(xarray_data_file, decode_times=False) as dataset:
        if "depth" not in dataset:
            raise ValueError("The NetCDF file must contain a depth coordinate")
        actual_depths = np.asarray(dataset["depth"].values, dtype=float)
        if actual_depths.shape != expected_depths.shape or not np.allclose(
            actual_depths, expected_depths
        ):
            raise ValueError(
                "The NetCDF depth coordinate does not match --target-depths. "
                "Run the interpolation step with the same depth list."
            )
        channels = []
        for variable in VARIABLES:
            field = dataset[variable]
            if "depth" not in field.dims:
                raise ValueError(f"{variable!r} has no depth dimension")
            if field.sizes["depth"] != expected_depths.size:
                raise ValueError(
                    f"{variable!r} has {field.sizes['depth']} depth levels; "
                    f"run the interpolation step first to create {expected_depths.size} levels."
                )
            try:
                field = field.transpose("time", "latitude", "longitude", "depth")
            except ValueError as error:
                raise ValueError(
                    f"{variable!r} must contain time, latitude, longitude, and depth dimensions"
                ) from error
            for depth_index in range(expected_depths.size):
                channel = np.ma.asarray(
                    field.isel(depth=depth_index).values, dtype=np.float32
                ).filled(np.nan)
                if channel.ndim != 3:
                    raise ValueError(
                        f"{variable!r} depth slice must have [time, height, width], "
                        f"got {channel.shape}"
                    )
                channels.append(channel)

    data = np.stack(channels, axis=1)
    height, width = data.shape[-2:]
    target_height, target_width = TARGET_GRID
    if height < target_height or width < target_width:
        raise ValueError(
            f"Input grid {height}x{width} is smaller than the required "
            f"{target_height}x{target_width} grid."
        )
    y_start = (height - target_height) // 2
    x_start = (width - target_width) // 2
    data = data[
        :, :, y_start : y_start + target_height, x_start : x_start + target_width
    ]
    data = np.nan_to_num(data).astype(np.float32, copy=False)

    means = np.mean(data, axis=(0, 2, 3))
    stdevs = np.std(data, axis=(0, 2, 3))
    timemeans = np.mean(data, axis=0)
    timestdevs = np.std(data, axis=0)
    np.save(output_file, data)
    np.savez(
        stats_file,
        means=means,
        stdevs=stdevs,
        timemeans=timemeans,
        timestdevs=timestdevs,
    )
    print(f"Saved data: {output_file}")
    print(f"Saved statistics: {stats_file}")


class OceanDataset(Dataset):
    """Pair one state with a future state separated by ``tslag`` samples."""

    def __init__(
        self,
        data_file,
        tslag=1,
        spinupts=0,
        device="cpu",
        mmap_mode=None,
    ):
        if tslag < 1:
            raise ValueError("tslag must be a positive integer")
        if spinupts < 0:
            raise ValueError("spinupts must be non-negative")
        self.tslag = tslag
        self.spinupts = spinupts
        data_dir = os.path.dirname(data_file)
        if getattr(device, "type", device) == "cpu":
            mmap_mode = "r"

        self.data = np.load(data_file, mmap_mode=mmap_mode)[spinupts:]
        with np.load(os.path.join(data_dir, "dynDiagsStats1.npz")) as stats_file:
            self.means = stats_file["timemeans"]
            self.stdevs = stats_file["timestdevs"]
        if self.data.ndim != 4 or self.data.shape[1] != len(VARIABLES) * len(TARGET_DEPTHS):
            raise ValueError("dynDiags.npy must have shape [time, 44, height, width]")
        expected_shape = (self.data.shape[1], *self.data.shape[2:])
        if self.means.shape != expected_shape or self.stdevs.shape != expected_shape:
            raise ValueError(
                "timemeans and timestdevs must match the data shape [44, height, width]"
            )
        self.img_size = [self.data.shape[-2], self.data.shape[-1]]
        self.channels = self.data.shape[1]
        self.length = self.data.shape[0] - tslag
        if self.length <= 0:
            raise ValueError("The data file is shorter than tslag.")

    def __len__(self):
        return self.length

    def _normalize(self, array):
        return (array - self.means) / (self.stdevs + 1e-5)

    def __getitem__(self, index):
        state = torch.as_tensor(self._normalize(self.data[index]), dtype=torch.float32)
        target = torch.as_tensor(
            self._normalize(self.data[index + self.tslag]), dtype=torch.float32
        )
        return state, target


if __name__ == "__main__":
    save_numpy_file_from_xarray()
