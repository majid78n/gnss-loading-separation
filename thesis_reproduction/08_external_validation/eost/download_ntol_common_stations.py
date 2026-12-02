"""
download_ntol_common_stations.py

Downloads NTOL (non-tidal ocean loading) reference series -- ECCO2 and
GLORYS -- from the EOST/ITES Loading Service, for every station that is
common to:
  (a) the station list already derived from the GLDAS2 folder
      (G:\\ESMGFZ\\EOST\\gldas2_station_names.csv, station = first 4
      characters of each GLDAS2 filename), and
  (b) the files actually available in each dataset's Apache directory
      listing on the server.

Source directories (Apache autoindex, confirmed reachable directly --
no need to scrape the listdata.php HTML page):
    http://loading.u-strasbg.fr/ITRF/CF/ECCO2/<STATION>_<DOMES>_NEU.ecco2
    http://loading.u-strasbg.fr/ITRF/CF/GLORYS/<STATION>_<DOMES>_NEU.glorys

Where a station has more than one candidate DOMES number available
(resolved code vs "XXXXXXXXX"/"YYYYYYYYY" placeholder), the resolved one
is preferred -- same convention already used by pick_file() in
EOST\\Comapre_200_Stations_Plot\\plot_hydl_comparison_200.py.

Output:
    G:\\ESMGFZ\\EOST\\NTOL\\ECCO2\\<STATION>_<DOMES>_NEU.ecco2
    G:\\ESMGFZ\\EOST\\NTOL\\GLORYS\\<STATION>_<DOMES>_NEU.glorys
    G:\\ESMGFZ\\EOST\\NTOL\\download_log.csv   (dataset, station, filename, status)

Re-runnable: a file already present on disk with a non-zero size matching
the server's reported size is skipped (no re-download).
"""

import csv
import os
import re
import time

import pandas as pd
import requests

BASE_URL = "http://loading.u-strasbg.fr/ITRF/CF"
STATIONS_CSV = r"G:\ESMGFZ\EOST\gldas2_station_names.csv"
OUT_ROOT = r"G:\ESMGFZ\EOST\NTOL"

# (dataset folder name on server, local subfolder, file suffix)
DATASETS = [
    ("ECCO2", "ECCO2", ".ecco2"),
    ("GLORYS", "GLORYS", ".glorys"),
]

LISTING_RE = re.compile(
    r'href="([0-9A-Za-z]{4}_[0-9A-Za-z]+_NEU\.\w+)"[^<]*</a>\s*</td>'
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

    for server_dir, local_dir, suffix in DATASETS:
        out_dir = os.path.join(OUT_ROOT, local_dir)
        os.makedirs(out_dir, exist_ok=True)

        listing_url = f"{BASE_URL}/{server_dir}/"
        print(f"\n=== {server_dir}: fetching listing from {listing_url} ===")
        resp = session.get(listing_url, timeout=60)
        resp.raise_for_status()
        by_station = parse_listing(resp.text)
        print(f"{server_dir}: {len(by_station)} unique stations available on server")

        common = sorted(stations & by_station.keys())
        missing = sorted(stations - by_station.keys())
        print(f"{server_dir}: {len(common)} common stations to download "
              f"({len(missing)} in our list not found on server)")

        downloaded = skipped = failed = 0
        for i, station in enumerate(common, 1):
            fname, size_str = pick_best(by_station[station])
            expected_bytes = size_str_to_bytes(size_str)
            out_path = os.path.join(out_dir, fname)

            if os.path.exists(out_path) and os.path.getsize(out_path) > 0:
                if expected_bytes is None or abs(os.path.getsize(out_path) - expected_bytes) < 2048:
                    skipped += 1
                    log_rows.append((server_dir, station, fname, "skipped_existing"))
                    continue

            url = f"{BASE_URL}/{server_dir}/{fname}"
            try:
                r = session.get(url, timeout=60)
                r.raise_for_status()
                with open(out_path, "wb") as f:
                    f.write(r.content)
                downloaded += 1
                log_rows.append((server_dir, station, fname, "downloaded"))
            except Exception as e:
                failed += 1
                log_rows.append((server_dir, station, fname, f"FAILED: {e}"))

            if i % 250 == 0:
                print(f"  {server_dir}: {i}/{len(common)} processed "
                      f"(downloaded={downloaded}, skipped={skipped}, failed={failed})")

        for station in missing:
            log_rows.append((server_dir, station, "", "NOT_ON_SERVER"))

        print(f"{server_dir} done: downloaded={downloaded}, skipped={skipped}, "
              f"failed={failed}, not_on_server={len(missing)} -> {out_dir}")

    log_path = os.path.join(OUT_ROOT, "download_log.csv")
    with open(log_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["dataset", "station", "filename", "status"])
        w.writerows(log_rows)
    print(f"\nLog written: {log_path}")


if __name__ == "__main__":
    main()
