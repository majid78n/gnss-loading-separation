"""
Download EOST/ITES GLDAS2_daily loading-displacement series
(Center-of-Figure, ITRF frame) for every station that matched between
the NGL station list and EOST's ERA5_hydro_daily station list.

Station list  : G:\\ESMGFZ\\EOST\\ERA5\\ngl_era5_station_matches.csv
Source        : http://loading.u-strasbg.fr/listdata.php?dirn=dicf  (folder listing)
                http://loading.u-strasbg.fr/ITRF/CF/GLDAS2_daily/<STATION>_<DOMES>_NEU_daily.gldas2
Output        : G:\\ESMGFZ\\EOST\\GLDAS2\\<STATION>_<DOMES>_NEU_daily.gldas2

Reuses the cached recursive directory listing from the earlier
GRACE/ERA5/MERRA2 downloads if present (avoids re-fetching the ~40 MB
listing page). Idempotent: files already present with nonzero size are
skipped on rerun.
"""

import csv
import os
import re
import sys
import time
import urllib.request
import urllib.error

BASE = "http://loading.u-strasbg.fr"
LIST_URL = BASE + "/listdata.php?dirn=dicf"
FILE_PREFIX = BASE + "/ITRF/CF/GLDAS2_daily/"

STATIONS_CSV = r"G:\ESMGFZ\EOST\ERA5\ngl_era5_station_matches.csv"
OUT_DIR = r"G:\ESMGFZ\EOST\GLDAS2"
LISTING_CACHE_CANDIDATES = [
    os.path.join(OUT_DIR, "_dicf_listing_cache.html"),
    r"G:\ESMGFZ\EOST\Grace\_dicf_listing_cache.html",
    r"G:\ESMGFZ\EOST\ERA5\_dicf_listing_cache.html",
    r"G:\ESMGFZ\EOST\Merra2\_dicf_listing_cache.html",
]

HEADERS = {"User-Agent": "Mozilla/5.0 (research data download script)"}
REQUEST_DELAY = 0.2


def fetch(url, timeout=120):
    req = urllib.request.Request(url, headers=HEADERS)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def get_listing_html():
    for path in LISTING_CACHE_CANDIDATES:
        if os.path.exists(path):
            print(f"Using cached directory listing: {path}")
            with open(path, "r", encoding="utf-8", errors="ignore") as f:
                return f.read()
    print("No cached listing found. Fetching full directory listing from EOST "
          "(large, ~40 MB, may take a while)...")
    data = fetch(LIST_URL).decode("utf-8", errors="ignore")
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(os.path.join(OUT_DIR, "_dicf_listing_cache.html"), "w", encoding="utf-8") as f:
        f.write(data)
    return data


def build_station_map(html):
    files = re.findall(
        r'href="\./ITRF/CF//GLDAS2_daily/([^"]*_NEU_daily\.gldas2)"', html
    )
    files = sorted(set(files))
    mapping = {}
    for fn in files:
        code = fn.split("_")[0]
        mapping.setdefault(code, []).append(fn)
    return mapping


def read_stations(csv_path):
    with open(csv_path, newline="") as f:
        reader = csv.DictReader(f)
        return [row["station"].strip() for row in reader]


def download_file(filename, out_dir, retries=3, delay=1.0):
    url = FILE_PREFIX + filename
    dest = os.path.join(out_dir, filename)
    if os.path.exists(dest) and os.path.getsize(dest) > 0:
        return "skipped (already exists)"
    last_err = None
    for attempt in range(1, retries + 1):
        try:
            data = fetch(url)
            with open(dest, "wb") as f:
                f.write(data)
            return f"downloaded ({len(data)} bytes)"
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return f"HTTP 404 not found: {url}"
            last_err = f"HTTP {e.code}"
        except Exception as e:
            last_err = str(e)
        time.sleep(delay)
    return f"FAILED after {retries} attempts: {last_err}"


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    start = time.time()

    html = get_listing_html()
    station_map = build_station_map(html)
    print(f"GLDAS2_daily listing: {sum(len(v) for v in station_map.values())} files "
          f"for {len(station_map)} unique station codes.")

    stations = read_stations(STATIONS_CSV)
    print(f"{len(stations)} matched stations requested from {STATIONS_CSV}")

    missing, ambiguous, results = [], {}, []

    log_path = os.path.join(OUT_DIR, "download_log.csv")
    with open(log_path, "w", newline="") as logf:
        logf.write("station,filename,status\n")

        for i, st in enumerate(stations, 1):
            matches = station_map.get(st)
            if not matches:
                missing.append(st)
                logf.write(f"{st},,NOT FOUND on EOST server\n")
                continue
            if len(matches) > 1:
                ambiguous[st] = matches
            for fn in matches:
                status = download_file(fn, OUT_DIR)
                results.append((st, fn, status))
                logf.write(f"{st},{fn},{status}\n")
                logf.flush()
                time.sleep(REQUEST_DELAY)

            if i % 100 == 0 or i == len(stations):
                elapsed = time.time() - start
                print(f"[{i}/{len(stations)}] downloaded={len(results)} "
                      f"missing={len(missing)} elapsed={elapsed/60:.1f} min")

    elapsed = time.time() - start
    print("\n--- Summary ---")
    print(f"Requested stations : {len(stations)}")
    print(f"Files downloaded/checked : {len(results)}")
    print(f"Stations with no match on EOST : {len(missing)}")
    if missing:
        print("  " + ", ".join(missing[:50]) + (" ..." if len(missing) > 50 else ""))
    if ambiguous:
        print(f"Stations with multiple GLDAS2 files : {len(ambiguous)}")
        for st, fns in ambiguous.items():
            print(f"  {st}: {fns}")
    print(f"Elapsed : {elapsed/60:.1f} min")
    print(f"Log written to {log_path}")


if __name__ == "__main__":
    sys.exit(main())
