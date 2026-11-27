import os
import urllib.request
import pandas as pd
import numpy as np

DATA_RAW_DIR = "/workspace/data/raw"
DATA_PROCESSED_DIR = "/workspace/data/processed"

os.makedirs(DATA_RAW_DIR, exist_ok=True)
os.makedirs(DATA_PROCESSED_DIR, exist_ok=True)

SST_URL = "https://psl.noaa.gov/data/correlation/nina34.anom.data"
WWV_URL = "https://www.pmel.noaa.gov/tao/wwv/data/wwv.dat"

sst_path = os.path.join(DATA_RAW_DIR, "nina34.anom.data")
wwv_path = os.path.join(DATA_RAW_DIR, "wwv.dat")

print("1. Downloading NOAA Niño 3.4 SST Anomaly...")
urllib.request.urlretrieve(SST_URL, sst_path)
print(f"Saved to {sst_path}")

print("2. Downloading NOAA PMEL Warm Water Volume (WWV)...")
urllib.request.urlretrieve(WWV_URL, wwv_path)
print(f"Saved to {wwv_path}")

# Parse SST Anomaly
# Format: Year followed by 12 monthly values, missing values are -99.99
sst_records = []
with open(sst_path, "r") as f:
    lines = f.readlines()
    
# First line has start_year end_year
header = lines[0].strip().split()
start_year, end_year = int(header[0]), int(header[1])

for line in lines[1:]:
    parts = line.strip().split()
    if not parts:
        continue
    try:
        year = int(parts[0])
        if year < start_year or year > end_year:
            continue
        # Monthly values (up to 12)
        vals = [float(x) for x in parts[1:13]]
        for month_idx, val in enumerate(vals, start=1):
            if val < -90.0:  # missing
                val = np.nan
            sst_records.append({"year": year, "month": month_idx, "sst_anom": val})
    except ValueError:
        # Reached footer/comments
        break

df_sst = pd.DataFrame(sst_records)

# Parse WWV
# Header lines, then: date (YYYYMM) Volume Anomaly
wwv_records = []
with open(wwv_path, "r") as f:
    for line in f:
        line = line.strip()
        if not line or line.startswith("#") or not line[0].isdigit():
            continue
        parts = line.split()
        if len(parts) >= 3:
            try:
                date_str = parts[0]
                year = int(date_str[:4])
                month = int(date_str[4:6])
                volume = float(parts[1])
                anom = float(parts[2])
                wwv_records.append({
                    "year": year,
                    "month": month,
                    "wwv_vol": volume,
                    "wwv_anom": anom
                })
            except (ValueError, IndexError):
                continue

df_wwv = pd.DataFrame(wwv_records)

# Merge datasets on Year and Month
df_merged = pd.merge(df_sst, df_wwv, on=["year", "month"], how="inner")
df_merged["date"] = pd.to_datetime(df_merged[["year", "month"]].assign(day=1))
df_merged = df_merged.sort_values("date").reset_index(drop=True)

# Filter 1980 to 2024 (full 45 years of continuous calibrated data)
df_merged = df_merged[(df_merged["year"] >= 1980) & (df_merged["year"] <= 2024)].copy()

# Add continuous time coordinate in months or years
df_merged["time_months"] = np.arange(len(df_merged))
df_merged["time_years"] = df_merged["year"] + (df_merged["month"] - 0.5) / 12.0

# Normalize / Scale Warm Water Volume for numerical stability:
# WWV anomaly is ~ 1e14 m^3, scale to units of 10^14 m^3
df_merged["wwv_anom_scaled"] = df_merged["wwv_anom"] / 1e14

out_csv = os.path.join(DATA_PROCESSED_DIR, "enso_monthly_1980_2024.csv")
df_merged.to_csv(out_csv, index=False)

print(f"\nSuccessfully processed and merged {len(df_merged)} monthly records!")
print(f"Date range: {df_merged['date'].min().strftime('%Y-%m')} to {df_merged['date'].max().strftime('%Y-%m')}")
print(f"Columns: {list(df_merged.columns)}")
print(f"Saved to: {out_csv}")
print("\nFirst 5 rows:")
print(df_merged[["year", "month", "sst_anom", "wwv_anom_scaled"]].head())
print("\nMissing values check:")
print(df_merged.isna().sum())
