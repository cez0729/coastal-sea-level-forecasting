"""Fail before training if any required processed input is unavailable."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REQUIRED = [
    'data/processed_multiyear_2023_2025/water_tide_residual_long.csv',
    'data/processed_multiyear_2023_2025/era5_station_hourly.csv',
    'data/processed_multiyear_2023_2025/surface_currents_station_daily.csv',
    'data/processed_multiyear_2023_2025/wave_direction_speed_station_3hourly.csv',
    'data/processed_multiyear_2023_2025/noaa_coops_met_station_hourly.csv',
    'docs/gebco_station_depth.csv',
    'docs/stations.csv',
]

if __name__ == '__main__':
    missing = [p for p in REQUIRED if not (ROOT / p).is_file()]
    print(f'{len(REQUIRED) - len(missing)}/{len(REQUIRED)} input files found.')
    if missing:
        for path in missing:
            print(f'Missing: {path}')
        raise SystemExit('See docs/data.md before training. Unit tests can run without these files.')
