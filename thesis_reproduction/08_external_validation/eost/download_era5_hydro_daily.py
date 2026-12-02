"""
Bulk-download every station file in EOST/ITES' ERA5_hydro_daily loading
product (Center-of-Figure, ITRF frame) -- i.e. the daily hydrological
loading displacement series driven by ERA5 reanalysis, for ALL ~10,700
stations EOST publishes (ITRF2014 + RENAG + GRGS site list), not just a
subset.

Source : http://loading.u-strasbg.fr/listdata.php?dirn=dicf  (folder listing)
         http://loading.u-strasbg.fr/ITRF/CF/ERA5_hydro_daily/<STATION>_<DOMES>_NEU_daily.era5
Output : G:\\ESMGFZ\\EOST\\ERA5\\<STATION>_<DOMES>_NEU_daily.era5

Reruns are idempotent: any file already present with nonzero size is
skipped. Progress and a full per-file log are written as the run
proceeds, so if it's interrupted you can see exactly how far it got and
just rerun to pick up where it left off.
"""

import os
import re
import sys
import time
import urllib.request
import urllib.error

BASE = "http://loading.u-strasbg.fr"
LIST_URL = BASE + "/listdata.php?dirn=dicf"
FILE_PREFIX = BASE + "/ITRF/CF/ERA5_hydro_daily/"

OUT_DIR = r"G:\ESMGFZ\EOST\ERA5"
# Reuse the big recursive listing already fetched for the GRACE download if
# present, otherwise cache our own copy here.
LISTING_CACHE_CANDIDATES = [
    os.path.join(OUT_DIR, "_dicf_listing_cache.html"),
    r"G:\ESMGFZ\EOST\Grace\_dicf_listing_cache.html",
]

HEADERS = {"User-Agent": "Mozilla/5.0 (research data download script)"}
REQUEST_DELAY = 0.1  # seconds between downloads, be polite to the server
PROGRESS_EVERY = 100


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
    cache_path = os.path.join(OUT_DIR, "_dicf_listing_cache.html")
    with open(cache_path, "w", encoding="utf-8") as f:
        f.write(data)
    return data


def list_era5_hydro_daily_files(html):
    files = re.findall(
        r'href="\./ITRF/CF//ERA5_hydro_daily/([^"]*_NEU_daily\.era5)"', html
    )
    return sorted(set(files))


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
    start_time = time.time()

    html = get_listing_html()
    files = list_era5_hydro_daily_files(html)
    print(f"{len(files)} ERA5_hydro_daily files listed on EOST.")

    log_path = os.path.join(OUT_DIR, "download_log.csv")
    downloaded = failed = skipped = notfound = 0

    with open(log_path, "w", newline="") as logf:
        logf.write("filename,status\n")
        for i, fn in enumerate(files, 1):
            status = download_file(fn, OUT_DIR)
            logf.write(f"{fn},{status}\n")
            logf.flush()

            if status.startswith("downloaded"):
                downloaded += 1
            elif status.startswith("skipped"):
                skipped += 1
            elif "404" in status:
                notfound += 1
            else:
                failed += 1

            if i % PROGRESS_EVERY == 0 or i == len(files):
                elapsed = time.time() - start_time
                print(f"[{i}/{len(files)}] downloaded={downloaded} skipped={skipped} "
                      f"notfound={notfound} failed={failed}  elapsed={elapsed/60:.1f} min")

            time.sleep(REQUEST_DELAY)

    elapsed = time.time() - start_time
    print("\n--- Summary ---")
    print(f"Total files listed : {len(files)}")
    print(f"Downloaded         : {downloaded}")
    print(f"Already present    : {skipped}")
    print(f"Not found (404)    : {notfound}")
    print(f"Failed             : {failed}")
    print(f"Elapsed            : {elapsed/60:.1f} min")
    print(f"Log written to     : {log_path}")


if __name__ == "__main__":
    sys.exit(main())
