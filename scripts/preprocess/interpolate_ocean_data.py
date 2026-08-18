# interpolate_ocean_data.py

import netCDF4
import numpy as np
from scipy.interpolate import interp1d
import os
import argparse


def check_depths(nc_file):
    """检查并打印原始深度"""
    with netCDF4.Dataset(nc_file, 'r') as nc:
        orig_depths = nc.variables['depth'][:]
        print("原始深度层（米）：")
        print(orig_depths)
        return orig_depths


def interpolate_profile(orig_depths, profile, target_depths, method='linear'):
    """对深度剖面进行插值"""
    target_depths = np.asarray(target_depths, dtype=float)
    orig_depths = np.ma.asarray(orig_depths, dtype=float).filled(np.nan)
    profile = np.ma.asarray(profile, dtype=float).filled(np.nan)
    valid_mask = np.isfinite(orig_depths) & np.isfinite(profile)
    if np.count_nonzero(valid_mask) < 2:
        return np.full(target_depths.shape, np.nan, dtype=float)

    valid_depths = orig_depths[valid_mask]
    valid_values = profile[valid_mask]
    order = np.argsort(valid_depths)
    valid_depths = valid_depths[order]
    valid_values = valid_values[order]
    unique_depths, unique_indices = np.unique(valid_depths, return_index=True)
    if unique_depths.size < 2:
        return np.full(target_depths.shape, np.nan, dtype=float)
    valid_values = valid_values[unique_indices]

    valid_targets = (target_depths >= unique_depths[0]) & (
        target_depths <= unique_depths[-1]
    )
    result = np.full(target_depths.shape, np.nan, dtype=float)
    if np.any(valid_targets):
        f = interp1d(
            unique_depths,
            valid_values,
            kind=method,
            bounds_error=False,
            fill_value=np.nan,
        )
        result[valid_targets] = f(target_depths[valid_targets])
    return result


def interpolate_nc_file(input_file, output_file, target_depths, method='linear'):
    """主插值函数"""
    if os.path.abspath(input_file) == os.path.abspath(output_file):
        raise ValueError("input-file and output-file must be different files")
    with netCDF4.Dataset(input_file, 'r') as src, \
            netCDF4.Dataset(output_file, 'w') as dst:

        required_dimensions = {'time', 'depth', 'latitude', 'longitude'}
        missing_dimensions = required_dimensions.difference(src.dimensions)
        if missing_dimensions:
            raise ValueError(
                f"Input file is missing dimensions: {sorted(missing_dimensions)}"
            )
        missing_variables = set(['so', 'uo', 'vo', 'thetao']).difference(src.variables)
        if missing_variables:
            raise ValueError(
                f"Input file is missing variables: {sorted(missing_variables)}"
            )

        # 复制全局属性
        for name in src.ncattrs():
            dst.setncattr(name, src.getncattr(name))

        # 创建维度
        dst.createDimension('time', src.dimensions['time'].size)
        dst.createDimension('depth', len(target_depths))
        dst.createDimension('latitude', src.dimensions['latitude'].size)
        dst.createDimension('longitude', src.dimensions['longitude'].size)

        # 复制并创建变量
        for name, variable in src.variables.items():
            # 检查原变量是否有_FillValue属性
            fill_value = variable._FillValue if hasattr(variable, '_FillValue') else None

            if name == 'depth':
                # 对深度变量的处理
                var = dst.createVariable(name, variable.dtype, variable.dimensions,
                                         fill_value=fill_value)
                var[:] = target_depths

                for attr_name in variable.ncattrs():
                    if attr_name not in ['valid_min', 'valid_max', '_FillValue']:
                        var.setncattr(attr_name, variable.getncattr(attr_name))

                var.valid_min = float(np.min(target_depths))
                var.valid_max = float(np.max(target_depths))

            elif name in ['so', 'uo', 'vo', 'thetao']:
                print(f"处理变量: {name}")
                var = dst.createVariable(name, variable.dtype, variable.dimensions,
                                         fill_value=fill_value)

                for attr_name in variable.ncattrs():
                    if attr_name != '_FillValue':  # 跳过_FillValue，因为已经在创建时设置
                        var.setncattr(attr_name, variable.getncattr(attr_name))

                orig_depths = src.variables['depth'][:]

                for t in range(src.dimensions['time'].size):
                    print(f"处理时间步: {t + 1}/{src.dimensions['time'].size}")
                    data = variable[t]
                    result = np.full((len(target_depths),
                                      src.dimensions['latitude'].size,
                                      src.dimensions['longitude'].size), np.nan)

                    for lat in range(src.dimensions['latitude'].size):
                        for lon in range(src.dimensions['longitude'].size):
                            result[:, lat, lon] = interpolate_profile(
                                orig_depths,
                                data[:, lat, lon],
                                target_depths,
                                method
                            )

                    var[t] = result

            else:
                var = dst.createVariable(name, variable.dtype, variable.dimensions,
                                         fill_value=fill_value)
                var[:] = variable[:]
                for attr_name in variable.ncattrs():
                    if attr_name != '_FillValue':
                        var.setncattr(attr_name, variable.getncattr(attr_name))


def main():
    parser = argparse.ArgumentParser(description="Interpolate ocean fields to selected depth levels.")
    parser.add_argument("--input-file", required=True, help="Input NetCDF file")
    parser.add_argument("--output-file", required=True, help="Output NetCDF file")
    parser.add_argument(
        "--target-depths",
        default="0.5,10,20,30,50,75,100,150,200,250,300",
        help="Comma-separated target depths in metres",
    )
    args = parser.parse_args()
    input_file = args.input_file
    output_file = args.output_file
    target_depths = np.array([float(value) for value in args.target_depths.split(",")])

    if not os.path.exists(input_file):
        parser.error(f"Input file does not exist: {input_file}")
    if os.path.abspath(input_file) == os.path.abspath(output_file):
        parser.error("--output-file must be different from --input-file")
    os.makedirs(os.path.dirname(os.path.abspath(output_file)), exist_ok=True)

    # 检查并打印原始深度
    print("检查原始深度数据...")
    orig_depths = check_depths(input_file)

    # 检查目标深度是否在原始深度范围内
    if np.min(target_depths) < np.min(orig_depths) or \
            np.max(target_depths) > np.max(orig_depths):
        print("警告：部分目标深度超出原始深度范围，这些位置将被填充为NaN")

    print("\n开始插值处理...")
    interpolate_nc_file(input_file, output_file, target_depths, method='linear')
    print(f"\n处理完成！结果保存在：{output_file}")


if __name__ == "__main__":
    main()
