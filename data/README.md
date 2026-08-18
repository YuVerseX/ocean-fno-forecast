# External data contract

完整训练数据不随代码仓库发布。运行训练或 rollout 前，请在本地准备以下文件：

- `dynDiags.npy`：`float32` 数组，形状为 `[time, 44, 144, 144]`；
- `dynDiagsStats1.npz`：包含 `timemeans` 和 `timestdevs`，形状均为 `[44, 144, 144]`。

`dynDiags.npy` 应按连续日序排列，默认第一条记录对应 `2010-01-01`。训练脚本按日历切分为：2010-2017 训练集、2018-2019 验证集、2020 测试集。测试集只用于保留和记录，不参与训练或最佳模型选择。

## Channel order

44 个通道按变量分组，每个变量依次使用以下 11 个深度层（米）：

```text
uo:      0.5, 10, 20, 30, 50, 75, 100, 150, 200, 250, 300
vo:      0.5, 10, 20, 30, 50, 75, 100, 150, 200, 250, 300
thetao:  0.5, 10, 20, 30, 50, 75, 100, 150, 200, 250, 300
so:      0.5, 10, 20, 30, 50, 75, 100, 150, 200, 250, 300
```

The source fields are zonal velocity (`uo`), meridional velocity (`vo`), potential temperature (`thetao`), and practical salinity (`so`). The expected spatial grid is `144 x 144`.

## Conversion behavior

`scripts/preprocess/interpolate_ocean_data.py` linearly interpolates the source NetCDF fields to the 11 depths above. `python -m ocean_fno_forecast.data.numpy_dataset` then:

1. reads the four variables in the order above;
2. takes the centered `144 x 144` crop from the input grid;
3. replaces NaN values with zero;
4. saves the array and per-channel, per-grid-cell temporal statistics.

If you use `--target-depths`, pass the same 11-value list to both commands. The converter rejects files whose depth coordinate does not match the requested list.

The resulting statistics are used by `OceanDataset` to normalize each state. The dataset pairs `data[t]` with `data[t + tslag]`; `tslag` is a forecast interval, not a history-window length.

The paper experiments use GLORYS12V1/CMEMS fields for the South China Sea. Obtain the full source product independently; the small demo sample below is the only data included in this repository.

## Demo sample

`data/demo/demo.npy` is a four-state real-data sample with shape `[4, 44, 32, 32]`. It is a centered spatial crop intended only to verify loading, normalization, and a model forward pass. The matching `data/demo/dynDiagsStats1.npz` file contains the normalization arrays required by `OceanDataset`. It is not a replacement for the full `[time, 44, 144, 144]` training data.
