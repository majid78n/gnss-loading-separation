r"""
run_igs_real_gnss.py -- real-GNSS application of the FINAL closed-loop Patch-based Transformer to IGS station series
(supervisor request, 26 Nov 2026: use IGS instead of NGL station series for the Fig. 7 examples).

GNSS input
  IGS combined daily station positions of the IGS Reference Frame Coordinator (IGN):
  ftp://igs-rf.ign.fr/pub/crd/<STA>_igs.plh  -- repro3 combination up to GPS week 2237, operational combination
  afterwards, positions in the IGc20 frame (README_crd). Up = ellipsoidal height (m -> mm). Only the paper's
  5,044 stations that have such a file are considered; a station is kept only if the IGS position agrees with the
  paper's station coordinates within 0.02 deg (guards against 4-character ID collisions).

Preprocessing (Data Sect. 2.4.2, same implementation as post2022_validation/step1_preprocess_inventory.py) on
2000-01-01 ... 2022-12-31:
  1. documented discontinuities -> fixed-date Heaviside steps, IGS metadata only: union of the position-solution
     breaks of the IGS discontinuity file soln_IGc20.snx (includes earthquakes) and the equipment events (receiver
     type, antenna type/radome, antenna offset) of the IGS combination's site-log SINEX sitelogs.snx;
  2. robust fit of mean + trend + annual + semi-annual + steps (iterative 4 x MAD clip, <= 8 iterations);
  3. outliers removed only if flagged by BOTH the global 4 x MAD criterion and the local Hampel filter
     (half-window 7 d, 4 sigma) on the residuals of the final fit; no interpolation;
  4. refit on the kept epochs; mean, trend and steps removed, seasonal terms kept.
  Selection criteria of Data Sect. 2.2 applied to the 2000-2022 IGS record: completeness > 90 % between first and
  last solution, record span > 3 years.

Inference and statistics: unchanged functions of run_real_gnss_separation_2models.py (rr.separate, rr.stats_vs),
final checkpoint, full 8,401-day calendar-aligned input. References are the same station series as in the paper
(EOST Loading Service): HYDL MERRA-2, NTAL ERA5 + inverted barometer, NTOL ECCO2 -- read with the paper's readers but
cached in this folder only (the paper's NGL caches are not touched).
Classes and representative-station rule: identical to plot_tier_examples_3x3_final_v3.py.

Outputs (G:\Focus_Meeting\igs_real_gnss\): igs_inventory.csv, series_igs_2000_2022.npz, igs_stats.csv,
igs_tier_examples.csv, fig07_igs_station_examples.png (PNG only).
"""
import os, sys, re
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, r"G:\Focus_Meeting")
import run_real_gnss_separation_2models as rr
import compare_ntal_ntol_eost_134 as ce
from run_real_gnss_final_merra2 import CKPT

HERE = Path(r"G:\Focus_Meeting\igs_real_gnss")
IGS = Path(r"G:\ESMGFZ\IGS_combination_crd")
T0, T1 = pd.Timestamp("2000-01-01"), pd.Timestamp("2022-12-31")
MJD0 = pd.Timestamp("1858-11-17")


# ------------------------------------------------------------------ IGS discontinuities
def igs_steps():
    steps, on = {}, False
    for line in open(IGS / "soln_IGc20.snx"):
        if line.startswith("+SOLUTION/DISCONTINUITY"):
            on = True; continue
        if line.startswith("-SOLUTION/DISCONTINUITY"):
            break
        if not on or line.startswith("*") or len(line) < 40:
            continue
        sta, soln, typ, start = line[1:5], line[9:13].strip(), line[14:15], line[16:28]
        if typ != "P" or start == "00:000:00000":
            continue
        yy, doy, sec = int(start[0:2]), int(start[3:6]), int(start[7:12])
        year = 1900 + yy if yy > 50 else 2000 + yy
        t = pd.Timestamp(year=year, month=1, day=1) + pd.Timedelta(days=doy - 1, seconds=sec)
        steps.setdefault(sta.upper(), set()).add(t.normalize())
    return {k: sorted(v) for k, v in steps.items()}


def sitelog_steps():
    """Documented equipment events from the IGS combination's site-log SINEX (IGN, sitelogs.snx): start epochs of
    SITE/RECEIVER records with a new receiver type, SITE/ANTENNA records with a new antenna type or radome, and
    SITE/ECCENTRICITY records with a new antenna offset. Firmware- or serial-only changes are not counted."""
    def ep(t):
        yy, doy = int(t[0:2]), int(t[3:6])
        if yy == 0 and doy == 0:
            return None
        return (pd.Timestamp(year=1900 + yy if yy > 50 else 2000 + yy, month=1, day=1) + pd.Timedelta(days=doy - 1)).normalize()
    ev, block, prev = {}, None, {}
    for line in open(IGS / "sitelogs.snx", encoding="latin-1"):
        if line.startswith("+SITE/"):
            block = line[6:].strip(); prev = {}; continue
        if line.startswith("-SITE/"):
            block = None; continue
        if block not in ("RECEIVER", "ANTENNA", "ECCENTRICITY") or line.startswith("*") or len(line) < 40:
            continue
        sta, start = line[1:5].upper(), ep(line[16:28])
        if block == "ECCENTRICITY":
            f = line[42:].split(); key = tuple(f[1:4])
        else:
            key = line[42:62].strip()
        if sta in prev and key != prev[sta] and start is not None:
            ev.setdefault(sta, set()).add(start)
        prev[sta] = key
    return ev


def all_steps():
    """IGS-only documented discontinuities: union of the IGS discontinuity file (soln_IGc20.snx; includes earthquakes)
    and the equipment events of the IGS site logs (sitelogs.snx)."""
    a, b = igs_steps(), sitelog_steps()
    return {k: sorted(set(a.get(k, [])) | set(b.get(k, set()))) for k in set(a) | set(b)}


def hampel_flags(r, hw=7, ns=4.0):
    s = pd.Series(r); med = s.rolling(2 * hw + 1, center=True, min_periods=1).median()
    d = (s - med).abs(); mad = 1.4826 * d.rolling(2 * hw + 1, center=True, min_periods=1).median()
    return (d > (ns * mad).clip(lower=1e-6)).values


def preprocess(sta, steps, lat0, lon0):
    a = pd.read_csv(IGS / "plh" / f"{sta}_igs.plh", sep=r"\s+", header=None,
                    names=["week", "d", "mjd", "epoch", "lat", "lon", "h", "slat", "slon", "sh", "c1", "c2", "c3"])
    a = a.sort_values("mjd").drop_duplicates("mjd")
    date = (MJD0 + pd.to_timedelta(np.floor(a.mjd.values), unit="D")).normalize()
    keep_t = (date >= T0) & (date <= T1)
    a, date = a[keep_t], date[keep_t]
    info = dict(station=sta, igs_lat=float(a.lat.median()) if len(a) else np.nan,
                igs_lon=float(((a.lon.median() + 180) % 360) - 180) if len(a) else np.nan)
    if len(a) < 365:
        return None, dict(info, status="too few epochs in 2000-2022")
    dlat, dlon = abs(info["igs_lat"] - lat0), abs(((info["igs_lon"] - lon0 + 180) % 360) - 180)
    if dlat > 0.02 or dlon > 0.02:
        return None, dict(info, status=f"position mismatch ({dlat:.3f}, {dlon:.3f} deg)")
    y = a.h.values.astype(float) * 1000.0
    dy = date.year + (date.dayofyear - 0.5) / 365.25
    dy = np.asarray(dy, float); t = dy - dy[0]
    cols = [np.ones_like(t), t, np.sin(2 * np.pi * dy), np.cos(2 * np.pi * dy), np.sin(4 * np.pi * dy), np.cos(4 * np.pi * dy)]
    stp = [s for s in steps if date[0] < s <= date[-1]]
    for s in stp:
        cols.append((date >= s).astype(float))
    A = np.column_stack(cols); nb = 6
    ok = np.isfinite(y); mask = ok.copy()
    for _ in range(8):
        coef, *_ = np.linalg.lstsq(A[mask], y[mask], rcond=None); r = y - A @ coef
        med = np.median(r[mask]); mad = 1.4826 * np.median(np.abs(r[mask] - med))
        new = ok & (np.abs(r - med) <= 4 * mad)
        if new.sum() == mask.sum():
            break
        mask = new
    r = y - A @ coef
    med = np.median(r[ok]); mad = 1.4826 * np.median(np.abs(r[ok] - med))
    keep = ok & ~((np.abs(r - med) > 4 * mad) & hampel_flags(r))
    coef, *_ = np.linalg.lstsq(A[keep], y[keep], rcond=None)
    det = y - coef[0] - coef[1] * t - (A[:, nb:] @ coef[nb:] if stp else 0.0)
    d = pd.DatetimeIndex(date[keep])
    span = (d[-1] - d[0]).days + 1
    info.update(first=str(d[0].date()), last=str(d[-1].date()), n_obs=int(len(d)), span_years=span / 365.25,
                completeness=len(d) / span, n_steps=len(stp), n_outliers=int((ok & ~keep).sum()))
    sel = info["completeness"] > 0.90 and info["span_years"] > 3
    info["status"] = "ok" if sel else "fails selection criteria"
    return (pd.Series(det[keep], index=d) if sel else None), info


def build():
    z = np.load(rr.NPZ, allow_pickle=True)
    stations = [str(s) for s in z["stations"]]
    lat, lon, dates = z["lat"], z["lon"], pd.to_datetime(z["dates"])
    assert dates[0] == T0 and dates[-1] == T1 and len(dates) == 8401
    have = {p.name[:4].upper() for p in (IGS / "plh").glob("*_igs.plh")}
    steps = all_steps()
    rows, series = [], {}
    for i, s in enumerate(stations):
        if s.upper() not in have:
            continue
        ser, info = preprocess(s.upper(), steps.get(s.upper(), []), float(lat[i]), float(lon[i]))
        info.update(paper_index=i, lat=float(lat[i]), lon=float(lon[i]))
        rows.append(info)
        if ser is not None:
            series[s] = ser
    inv = pd.DataFrame(rows); inv.to_csv(HERE / "igs_inventory.csv", index=False)
    print(inv.status.value_counts().to_string(), flush=True)
    keep = [s for s in stations if s in series]
    idx = np.array([stations.index(s) for s in keep])
    pos = pd.Series(np.arange(len(dates)), index=dates)
    data = np.full((len(keep), len(dates), 1), np.nan, np.float32); mask = np.zeros((len(keep), len(dates)), bool)
    for j, s in enumerate(keep):
        k = pos.reindex(series[s].index).values.astype(int)
        data[j, k, 0] = series[s].values; mask[j, k] = True
    np.savez_compressed(HERE / "series_igs_2000_2022.npz", data=data, mask=mask, stations=np.array(keep),
                        lat=lat[idx], lon=lon[idx], dates=z["dates"])
    return dict(data=data, mask=mask, stations=np.array(keep), lat=lat[idx], lon=lon[idx], time=dates)


def hydl_refs(D):
    cache = HERE / "refs_HYDL_MERRA2.npz"
    if cache.exists():
        c = np.load(cache)
        if np.array_equal(c["stations"], D["stations"]):
            return c["ref"]
    S, T = D["mask"].shape; ref = np.full((S, T), np.nan, np.float32)
    pos = pd.Series(np.arange(T), index=D["time"])
    for i, sta in enumerate(D["stations"]):
        f = rr.REF_DIR / f"{sta}_source_separation.csv"
        if not f.exists():
            continue
        df = pd.read_csv(f, usecols=["date", "MERRA2_HYDL_up_mm"], parse_dates=["date"])
        k = pos.reindex(df["date"]).values; ok = ~np.isnan(k)
        ref[i, k[ok].astype(int)] = df.loc[ok, "MERRA2_HYDL_up_mm"].values
    np.savez_compressed(cache, ref=ref, stations=D["stations"])
    return ref


def eost_refs(comp, ds, D):
    cache = HERE / f"refs_{comp}_{ds}.npz"
    if cache.exists():
        c = np.load(cache)
        if np.array_equal(c["stations"], D["stations"]):
            return c["ref"]
    folder, pattern = {d: (f, p) for d, f, p in ce.REFS[comp]}[ds]
    S, T = D["mask"].shape; ref = np.full((S, T), np.nan, np.float32)
    pos = pd.Series(np.arange(T), index=D["time"])
    for i, sta in enumerate(D["stations"]):
        s, _ = ce.best_eost(sta, folder, pattern, D["time"][D["mask"][i]])
        if s is not None:
            k = pos.reindex(s.index).values; ok = ~np.isnan(k)
            ref[i, k[ok].astype(int)] = s.values[ok]
    np.savez_compressed(cache, ref=ref, stations=D["stations"])
    return ref


def main():
    D = build()
    print(f"[data] {len(D['stations'])} IGS stations kept", flush=True)
    P = rr.separate(dict(kind="grid", ckpt=CKPT, n_src=4), D)            # (S, 4, T) mm, NaN on gap days
    np.save(HERE / "pred_igs.npy", P)
    refs = {"HYDL": hydl_refs(D), "NTAL": eost_refs("NTAL", "ERA5_IB", D), "NTOL": eost_refs("NTOL", "ECCO2", D)}
    t = pd.DataFrame({"station": D["stations"], "lat": D["lat"], "lon": D["lon"]})
    for comp, key, ch in (("HYDL", "HYDL_vs_MERRA2", 2), ("NTAL", "NTAL_vs_ERA5_IB", 0), ("NTOL", "NTOL_vs_ECCO2", 1)):
        n, corr, rms, rel = rr.stats_vs(P[:, ch], refs[comp])
        t[f"{key}_n"], t[f"{key}_corr"], t[f"{key}_rms_mm"], t[f"{key}_rel_rmse"] = n, corr, rms, rel
        print(f"[stats] {key}: {int(np.isfinite(corr).sum())} stations, median r {np.nanmedian(corr):.3f}, "
              f"rel. RMSE {np.nanmedian(rel):.3f}, RMSE {np.nanmedian(rms):.2f} mm", flush=True)
    t.to_csv(HERE / "igs_stats.csv", index=False)


if __name__ == "__main__":
    main()
