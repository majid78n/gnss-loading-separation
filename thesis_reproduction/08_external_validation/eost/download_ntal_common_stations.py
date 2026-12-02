"""
download_ntal_common_stations.py

Downloads NTAL (non-tidal atmospheric loading) reference series -- the
DAILY-averaged variants of ATMIB, ERA5_IB and ERA5_TUGO -- from the
EOST/ITES Loading Service, for every station common to:

[Scope note: the user originally asked for all 4 of ATMIB / ERA5_IB /
ERA5_TUGO / MERRA2_atm, but those non-"_daily" folders turned out to hold
much larger per-file series (up to ~19 MB/station, ~300 GB total across
all 4 for our ~5,061 stations -- vs. ~4.8 GB for the earlier NTOL/ECCO2+
GLORYS job). After flagging the size, the user chose instead: the
"_daily" variants of ATMIB, ERA5_IB and ERA5_TUGO only (MERRA2_atm
dropped entirely) -- each ~0.3-0.7 MB/station, ~8.6 GB total.]

for every station common to:
  (a) the station list derived from the GLDAS2 folder
      (G:\\ESMGFZ\\EOST\\gldas2_station_names.csv, station = first 4
      characters of each GLDAS2 filename), and
  (b) the files actually available in each dataset's Apache directory
      listing on the server.

[Direct extension of NTOL\\download_ntol_common_stations.py (ECCO2/GLORYS),
same server, same station list, same resolved-DOMES preference and
skip-if-already-downloaded logic -- only DATASETS is different, and the
filename regex is relaxed to also match MERRA2_atm's "..._NEU_ib.merra2"
pattern (an extra "_ib" segment between NEU and the extension that ATMIB/
ERA5 filenames don't have).]

Source directories (Apache autoindex):
    http://loading.u-strasbg.fr/ITRF/CF/ATMIB_daily/<STATION>_<DOMES>_NEU_daily.atmib
    http://loading.u-strasbg.fr/ITRF/CF/ERA5_IB_daily/<STATION>_<DOMES>_NEU_daily.era5
    http://loading.u-strasbg.fr/ITRF/CF/ERA5_TUGO_daily/<STATION>_<DOMES>_NEU_daily.era5

Note: ERA5_IB_daily and ERA5_TUGO_daily both use the ".era5" filename
suffix -- they are only distinguished by which server directory (and
therefore which local output folder) they were downloaded from, not by
filename. Local output folders keep the short names the user originally
specified (ATMIB / ERA5_IB / ERA5_TUGO), matching the same
short-name-locally / "_daily"-source-on-server convention already used
for GLDAS2 (see NTOL job).

Output:
    G:\\ESMGFZ\\EOST\\NTAL\\ATMIB\\<STATION>_<DOMES>_NEU_daily.atmib
    G:\\ESMGFZ\\EOST\\NTAL\\ERA5_IB\\<STATION>_<DOMES>_NEU_daily.era5
    G:\\ESMGFZ\\EOST\\NTAL\\ERA5_TUGO\\<STATION>_<DOMES>_NEU_daily.era5
    G:\\ESMGFZ\\EOST\\NTAL\\download_log.csv   (dataset, station, filename, status)

Re-runnable: a file already present on disk with a non-zero size matching
the server's reported size is skipped (no re-download).
"""

import csv
import os
import re

import pandas as pd
import requests

BASE_URL = "http://loading.u-strasbg.fr/ITRF/CF"
STATIONS_CSV = r"G:\ESMGFZ\EOST\gldas2_station_names.csv"
OUT_ROOT = r"G:\ESMGFZ\EOST\NTAL"

# (server folder name (daily variant), local subfolder name)
DATASETS = [
    ("ATMIB_daily", "ATMIB"),
    ("ERA5_IB_daily", "ERA5_IB"),
    ("ERA5_TUGO_daily", "ERA5_TUGO"),
]

# relaxed vs. the NTOL version: allows an extra "_ib" (or similar) segment
# between "_NEU" and the extension, e.g. "..._NEU_ib.merra2"
LISTING_RE = re.compile(
    r'href="([0-9A-Za-z]{4}_[0-9A-Za-z]+_NEU[0-9A-Za-z_]*\.\w+)"[^<]*</a>\s*</td>'
    r'<td align="right">[^<]*</td>\s*<td align="right">\s*([0-9.]+[KMG]?)\s*</td>',
)


def parse_listing(html):
    """Return {station(4 chars): [(filename, size_str), ...]} from an
    Apache autoindex HTML page."""
    by_station = {}
    for fname, size in LISTING_RE.findall(html):
        station = fname[:4]
        by_station.setdefault(station, []).append((fname, size))
    return by_station


def pick_best(candidates):
    """Prefer a resolved DOMES filename; fall back to first alphabetically."""
    resolved = [c for c in candidates
                if "XXXXXXXXX" not in c[0] and "YYYYYYYYY" not in c[0]]
    pool = resolved if resolved else candidates
    return sorted(pool)[0]


def size_str_to_bytes(size_str):
    size_str = size_str.strip()
    mult = {"K": 1024, "M": 1024 ** 2, "G": 1024 ** 3}
    if size_str and size_str[-1] in mult:
        return int(float(size_str[:-1]) * mult[size_str[-1]])
    try:
        return int(float(size_str))
    except ValueError:
        return None


def main():
    stations = set(pd.read_csv(STATIONS_CSV)["station"].astype(str).str.strip())
    print(f"{len(stations)} stations in {STATIONS_CSV}")

    session = requests.Session()
    log_rows = []

    for server_dir, local_dir in DATASETS:
        out_dir = os.path.join(OUT_ROOT, local_dir)
        os.makedirs(out_dir, exist_ok=True)

        listing_url = f"{BASE_URL}/{server_dir}/"
        print(f"\n=== {local_dir}: fetching listing from {listing_url} ===")
        resp = session.get(listing_url, timeout=60)
        resp.raise_for_status()
        by_station = parse_listing(resp.text)
        print(f"{local_dir}: {len(by_station)} unique stations available on server")

        common = sorted(stations & by_station.keys())
        missing = sorted(stations - by_station.keys())
        print(f"{local_dir}: {len(common)} common stations to download "
              f"({len(missing)} in our list not found on server)")

        downloaded = skipped = failed = 0
        for i, station in enumerate(common, 1):
            fname, size_str = pick_best(by_station[station])
            expected_bytes = size_str_to_bytes(size_str)
            out_path = os.path.join(out_dir, fname)

            if os.path.exists(out_path) and os.path.getsize(out_path) > 0:
                if expected_bytes is None or abs(os.path.getsize(out_path) - expected_bytes) < 2048:
                    skipped += 1
                    log_rows.append((local_dir, station, fname, "skipped_existing"))
                    continue

            url = f"{BASE_URL}/{server_dir}/{fname}"
            try:
                r = session.get(url, timeout=60)
                r.raise_for_status()
                with open(out_path, "wb") as f:
                    f.write(r.content)
                downloaded += 1
                log_rows.append((local_dir, station, fname, "downloaded"))
            except Exception as e:
                failed += 1
                log_rows.append((local_dir, station, fname, f"FAILED: {e}"))

            if i % 250 == 0:
                print(f"  {local_dir}: {i}/{len(common)} processed "
                      f"(downloaded={downloaded}, skipped={skipped}, failed={failed})")

        for station in missing:
            log_rows.append((local_dir, station, "", "NOT_ON_SERVER"))

        print(f"{local_dir} done: downloaded={downloaded}, skipped={skipped}, "
              f"failed={failed}, not_on_server={len(missing)} -> {out_dir}")

    log_path = os.path.join(OUT_ROOT, "download_log.csv")
    with open(log_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["dataset", "station", "filename", "status"])
        w.writerows(log_rows)
    print(f"\nLog written: {log_path}")


if __name__ == "__main__":
    main()
