r"""
Build a single Colab-friendly dataset for PatchTST signal separation.

Input : G:\Focus_Meeting\Stations_residuals\<STA>.csv
        (date, gnss_up, ntal, ntol, hydl, residuals)
Coords: G:\GNSS\NGL_Data\GNSS_Selected_200\station_selection_all_features.csv
Output: G:\Focus_Meeting\patchformer_dataset.npz
        G:\Focus_Meeting\patchformer_split.csv
        G:\Focus_Meeting\patchformer_split_map.png

Layout (time axis regular, station axis = plain list of irregular locations):
  data     float32 [S, T, 5]  channels = gnss_up, ntal, ntol, hydl, residuals (mm), NaN = missing
  mask     bool    [S, T]     True where the day is observed
  dates    str     [T]        2000-01-01 ... 2022-12-31 (daily)
  stations str     [S]
  lat, lon float64 [S]
  split    str     [S]        train / val / test  (spatial 5x5 deg blocks, per continent)
  block_id str     [S]
  is_focus bool    [S]        one of the 134 stations in 134_stations_cleaned (always test)
  is_buffer bool   [S]        within FOCUS_BUFFER_KM of a focus station (also forced to test)
  mean, std float32 [5]       per-channel stats from TRAIN stations only
"""
import numpy as np
import pandas as pd
from pathlib import Path

IN_DIR = Path(r"G:\Focus_Meeting\Stations_residuals")
META = Path(r"G:\GNSS\NGL_Data\GNSS_Selected_200\station_selection_all_features.csv")
OUT = Path(r"G:\Focus_Meeting")
CHANNELS = ["gnss_up", "ntal", "ntol", "hydl", "residuals"]
BLOCK_DEG = 5.0
FRAC_TEST, FRAC_VAL = 0.20, 0.10
SEED = 42
FOCUS_COORDS = Path(r"G:\Focus_Meeting\134_stations_cleaned\station_coords.csv")  # always test
FOCUS_BUFFER_KM = 50.0

dates = pd.date_range("2000-01-01", "2022-12-31", freq="D")
T = len(dates)

files = sorted(p for p in IN_DIR.glob("*.csv") if not p.name.startswith("_"))
meta = pd.read_csv(META, usecols=["Station", "Latitude", "Longitude", "Region_Continent"]).set_index("Station")
stations = [p.stem for p in files if p.stem in meta.index]
missing = [p.stem for p in files if p.stem not in meta.index]
print(f"{len(stations)} stations with coords, {len(missing)} without: {missing[:10]}")

S = len(stations)
data = np.full((S, T, len(CHANNELS)), np.nan, dtype=np.float32)
date_index = pd.Series(np.arange(T), index=dates)
for i, sta in enumerate(stations):
    df = pd.read_csv(IN_DIR / f"{sta}.csv", parse_dates=["date"])
    df = df[(df.date >= dates[0]) & (df.date <= dates[-1])]
    data[i, date_index[df.date].values] = df[CHANNELS].values.astype(np.float32)
    if i % 500 == 0:
        print(f"  {i}/{S}")
mask = ~np.isnan(data).any(axis=2)

# ---- spatial block split: shuffle 5x5 deg blocks within each continent, fill test then val
lat = meta.loc[stations, "Latitude"].values.astype(float)
lon = meta.loc[stations, "Longitude"].values.astype(float)
lon = ((lon + 180) % 360) - 180
cont = meta.loc[stations, "Region_Continent"].fillna("Unknown").values
bi = np.floor((lat + 90) / BLOCK_DEG).astype(int)
bj = np.floor((lon + 180) / BLOCK_DEG).astype(int)
block_id = np.array([f"{a}_{b}" for a, b in zip(bi, bj)])

rng = np.random.default_rng(SEED)
split = np.full(S, "train", dtype=object)
# a block belongs to one continent group (its majority) so it is never split
blk = pd.DataFrame({"block": block_id, "cont": cont})
blk_cont = blk.groupby("block")["cont"].agg(lambda s: s.mode()[0])
blk_size = blk.groupby("block").size()
for c, blocks in blk_cont.groupby(blk_cont):
    b = np.array(sorted(blocks.index.tolist()), dtype=object)
    rng.shuffle(b)
    n_c = blk_size[b].sum()
    acc, assign = 0, {}
    for name in b:
        if acc < FRAC_TEST * n_c:
            assign[name] = "test"
        elif acc < (FRAC_TEST + FRAC_VAL) * n_c:
            assign[name] = "val"
        else:
            assign[name] = "train"
        acc += blk_size[name]
    for name, s in assign.items():
        split[block_id == name] = s
split = split.astype(str)
# every block must sit wholly in one split
assert (pd.DataFrame({"b": block_id, "s": split}).groupby("b").s.nunique() == 1).all()

# ---- force the 134 focus stations into test, plus every station within FOCUS_BUFFER_KM
# of one of them (neighbours share nearly the same 0.5 deg loading series -> leakage)
focus_names = set(pd.read_csv(FOCUS_COORDS)["station"])
is_focus = np.array([s in focus_names for s in stations])
assert is_focus.sum() == len(focus_names), "some focus stations are missing from the dataset"
la, lo = np.radians(lat), np.radians(lon)
fa, fo = la[is_focus], lo[is_focus]
hav = (np.sin((la[:, None] - fa[None]) / 2) ** 2
       + np.cos(la[:, None]) * np.cos(fa[None]) * np.sin((lo[:, None] - fo[None]) / 2) ** 2)
near_km = (2 * 6371 * np.arcsin(np.sqrt(hav))).min(1)
is_buffer = (near_km <= FOCUS_BUFFER_KM) & ~is_focus
print(f"focus: {is_focus.sum()} stations ({(split[is_focus] != 'test').sum()} moved to test); "
      f"buffer <= {FOCUS_BUFFER_KM} km: {is_buffer.sum()} stations ({(split[is_buffer] != 'test').sum()} moved to test)")
split[is_focus | is_buffer] = "test"

# ---- normalisation from train stations only
tr = split == "train"
mean = np.nanmean(data[tr].reshape(-1, len(CHANNELS)), axis=0).astype(np.float32)
std = np.nanstd(data[tr].reshape(-1, len(CHANNELS)), axis=0).astype(np.float32)

np.savez_compressed(
    OUT / "patchformer_dataset.npz",
    data=data, mask=mask, dates=np.array(dates.strftime("%Y-%m-%d").tolist(), dtype="U10"),
    stations=np.array(stations, dtype="U"), lat=lat, lon=lon, split=np.array(split, dtype="U"), block_id=np.array(block_id, dtype="U"),
    channels=np.array(CHANNELS, dtype="U"), mean=mean, std=std, is_focus=is_focus, is_buffer=is_buffer,
)

summary = pd.DataFrame({"station": stations, "lat": lat, "lon": lon, "continent": cont,
                        "block_id": block_id, "split": split, "is_focus": is_focus, "is_buffer": is_buffer,
                        "n_days": mask.sum(1)})
summary.to_csv(OUT / "patchformer_split.csv", index=False)

print("\nstations per split:\n", summary.split.value_counts())
print("\nobserved days per split:\n", summary.groupby("split").n_days.sum())
print("\nsplit x continent:\n", pd.crosstab(summary.continent, summary.split))
print("\nlargest blocks:\n", summary.block_id.value_counts().head(5))
print("\nmean:", dict(zip(CHANNELS, mean.round(3))), "\nstd:", dict(zip(CHANNELS, std.round(3))))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
fig, ax = plt.subplots(figsize=(14, 7))
for s, col in [("train", "tab:blue"), ("val", "tab:orange"), ("test", "tab:red")]:
    m = split == s
    ax.scatter(lon[m], lat[m], s=3, c=col, label=f"{s} ({m.sum()})")
ax.scatter(lon[is_focus], lat[is_focus], s=30, facecolors="none", edgecolors="k", lw=0.8,
           label=f"134 focus stations (test)")
ax.set_xticks(np.arange(-180, 181, 30)); ax.set_yticks(np.arange(-90, 91, 30))
ax.grid(alpha=0.3); ax.set_xlim(-180, 180); ax.set_ylim(-90, 90)
ax.set_xlabel("lon"); ax.set_ylabel("lat"); ax.legend(markerscale=4)
ax.set_title(f"PatchTST station split — {BLOCK_DEG:.0f}°x{BLOCK_DEG:.0f}° spatial blocks per continent")
fig.tight_layout(); fig.savefig(OUT / "patchformer_split_map.png", dpi=150)
print("done")
