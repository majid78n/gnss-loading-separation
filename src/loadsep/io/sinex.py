"""Documented discontinuities from IGS SINEX files (thesis Sect. 1.4.2).

  discontinuity_steps(soln_file)  position breaks ('P') of +SOLUTION/DISCONTINUITY (e.g. soln_IGc20.snx; includes
                                  earthquakes)
  sitelog_steps(sitelog_file)     equipment events of the IGS combination's site-log SINEX (sitelogs.snx): start
                                  epochs of SITE/RECEIVER records with a new receiver type, SITE/ANTENNA records with a
                                  new antenna type or radome, SITE/ECCENTRICITY records with a new antenna offset.
                                  Firmware- or serial-number-only changes are not counted.
  all_steps(...)                  union of both, per station (4-character ID, upper case) -> sorted list of dates

Origin: `igs_steps`, `sitelog_steps`, `all_steps` of run_igs_real_gnss.py; only the file paths became arguments.
"""
from __future__ import annotations

import pandas as pd


def _sinex_epoch(t: str):
    yy, doy, sec = int(t[0:2]), int(t[3:6]), int(t[7:12])
    year = 1900 + yy if yy > 50 else 2000 + yy
    return pd.Timestamp(year=year, month=1, day=1) + pd.Timedelta(days=doy - 1, seconds=sec)


def discontinuity_steps(soln_file) -> dict:
    steps, on = {}, False
    with open(soln_file) as fh:
        for line in fh:
            if line.startswith("+SOLUTION/DISCONTINUITY"):
                on = True; continue
            if line.startswith("-SOLUTION/DISCONTINUITY"):
                break
            if not on or line.startswith("*") or len(line) < 40:
                continue
            sta, typ, start = line[1:5], line[14:15], line[16:28]
            if typ != "P" or start == "00:000:00000":
                continue
            steps.setdefault(sta.upper(), set()).add(_sinex_epoch(start).normalize())
    return {k: sorted(v) for k, v in steps.items()}


def sitelog_steps(sitelog_file) -> dict:
    def ep(t):
        yy, doy = int(t[0:2]), int(t[3:6])
        if yy == 0 and doy == 0:
            return None
        return (pd.Timestamp(year=1900 + yy if yy > 50 else 2000 + yy, month=1, day=1)
                + pd.Timedelta(days=doy - 1)).normalize()

    ev, block, prev = {}, None, {}
    with open(sitelog_file, encoding="latin-1") as fh:
        for line in fh:
            if line.startswith("+SITE/"):
                block = line[6:].strip(); prev = {}; continue
            if line.startswith("-SITE/"):
                block = None; continue
            if block not in ("RECEIVER", "ANTENNA", "ECCENTRICITY") or line.startswith("*") or len(line) < 40:
                continue
            sta, start = line[1:5].upper(), ep(line[16:28])
            key = tuple(line[42:].split()[1:4]) if block == "ECCENTRICITY" else line[42:62].strip()
            if sta in prev and key != prev[sta] and start is not None:
                ev.setdefault(sta, set()).add(start)
            prev[sta] = key
    return {k: sorted(v) for k, v in ev.items()}


def all_steps(soln_file=None, sitelog_file=None) -> dict:
    a = discontinuity_steps(soln_file) if soln_file else {}
    b = sitelog_steps(sitelog_file) if sitelog_file else {}
    return {k: sorted(set(a.get(k, [])) | set(b.get(k, []))) for k in set(a) | set(b)}
