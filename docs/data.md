# Data requirements

Training reads five CSV files from `data/processed_multiyear_2023_2025/`.

| File | How to prepare it |
|---|---|
| `water_tide_residual_long.csv` | [Subtract the tide prediction from the observed level](../src/data/make_noaa_multiyear_residual.py) |
| `era5_station_hourly.csv` | [Match ERA5 grid points to stations](../src/data/make_era5_multiyear_station_features.py) |
| `surface_currents_station_daily.csv` | [Extract daily current components](../src/data/make_copernicus_multiyear_station_features.py) |
| `wave_direction_speed_station_3hourly.csv` | [Prepare wave features every three hours](../src/data/make_copernicus_multiyear_station_features.py) |
| `noaa_coops_met_station_hourly.csv` | [Collect local weather](../src/data/download_noaa_ndbc_enhanced_forcing.py) |

Start with water levels. That step also writes `station_order.csv`, which the weather script reads. The [station list](stations.csv) and [water depths](gebco_station_depth.csv) are included. Run `python src/scripts/check_data.py` to check the files.

## Sources

| Input | Source |
|---|---|
| Hourly water levels, predicted tides and local weather | [NOAA CO-OPS](https://api.tidesandcurrents.noaa.gov/api/prod/) and [station metadata](https://api.tidesandcurrents.noaa.gov/mdapi/prod/) |
| Buoy observations | [NOAA NDBC](https://www.ndbc.noaa.gov/) |
| Wind and pressure (`u10`, `v10`, `msl`) | [ERA5 hourly single levels](https://cds.climate.copernicus.eu/datasets/reanalysis-era5-single-levels) |
| Daily surface currents (`uo`, `vo`) | [Copernicus Marine GLOBAL_MULTIYEAR_PHY_001_030](https://data.marine.copernicus.eu/product/GLOBAL_MULTIYEAR_PHY_001_030/description) |
| Wave height, period and direction (`VHM0`, `VTPK`, `VTM10`, `VMDR`) | [Copernicus Marine GLOBAL_MULTIYEAR_WAV_001_032](https://data.marine.copernicus.eu/product/GLOBAL_MULTIYEAR_WAV_001_032/description) |
| Water depth | [GEBCO gridded bathymetry](https://www.gebco.net/data-products/gridded-bathymetry-data) |

The [data scripts](../src/data/) prepare the hourly inputs. Install the extra packages with `python -m pip install -r src/requirements-data.txt` if you need these scripts. ERA5 and Copernicus Marine require accounts and access to the relevant products.

For the 2023–2025 data, we used observations on both sides of some gaps to estimate hourly ocean conditions. In real time, the later observations would still be missing. See the [results guide](evidence.md) for details.
