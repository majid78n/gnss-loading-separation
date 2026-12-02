r"""
compare_offset_sources.py -- (1) documented equipment events from the IGS combination's site-log SINEX
(ftp://igs-rf.ign.fr/pub/sitelogs/sitelogs.snx: SITE/RECEIVER, SITE/ANTENNA, SITE/ECCENTRICITY) versus the NGL step
database (code 1) and the IGS discontinuity file, for the 629 IGS stations of the real-data set;
(2) coverage of the IGS combined-series stations in the NGL archive (DataHoldings.txt) and in the paper's 5,044.

IGS equipment event = start epoch of a SITE/RECEIVER record whose receiver TYPE differs from the previous record,
of a SITE/ANTENNA record whose antenna type or radome differs from the previous one, or of a SITE/ECCENTRICITY record
whose up/north/east offset differs from the previous one (mirrors the NGL event types: antenna, radome, receiver
make/model; firmware- or serial-only changes are not counted).
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
sys.stdout.reconfigure(encoding="utf-8")
IGS = Path(r"G:\ESMGFZ\IGS_combination_crd"); HERE = Path(r"G:\Focus_Meeting\igs_real_gnss")


def ep(s):
    yy, doy = int(s[0:2]), int(s[3:6])
    if yy == 0 and doy == 0:
        return None
    y = 1900 + yy if yy > 50 else 2000 + yy
    return (pd.Timestamp(year=y, month=1, day=1) + pd.Timedelta(days=doy - 1)).normalize()


def sitelog_events():
    ev, block, prev = {}, None, {}
    for line in open(IGS / "sitelogs.snx", encoding="latin-1"):
        if line.startswith("+SITE/"):
            block = line[6:].strip(); prev = {}; continue
        if line.startswith("-SITE/"):
            block = None; continue
        if block not in ("RECEIVER", "ANTENNA", "ECCENTRICITY") or line.startswith("*") or len(line) < 40:
            continue
        sta, start = line[1:5].upper(), ep(line[16:28])
        if block == "RECEIVER":
            key = line[42:62].strip()
        elif block == "ANTENNA":
            key = line[42:62].strip()                      # antenna type + radome
        else:
            key = line[42:].split()[1:4] if len(line[42:].split()) >= 4 else line[42:].strip()
            key = tuple(key) if isinstance(key, list) else key
        p = prev.get(sta)
        if p is not None and key != p and start is not None:
            ev.setdefault(sta, set()).add((start, block.lower()))
        prev[sta] = key
    return ev


def ngl_events(code):
    ev = {}
    for line in open(r"G:/GNSS/NGL_Data/_meta/steps.txt"):
        q = line.split()
        if len(q) >= 3 and q[2] == code:
            try:
                ev.setdefault(q[0].upper(), set()).add(pd.to_datetime(q[1], format="%y%b%d"))
            except Exception:
                pass
    return ev


sl = sitelog_events()
ngl1 = ngl_events("1")
sys.path.insert(0, str(HERE)); import run_igs_real_gnss as R
soln = R.igs_steps()
inv = pd.read_csv(HERE / "igs_inventory.csv"); ok = inv[inv.status == "ok"]
rows = []
for _, r in ok.iterrows():
    s = r.station; a, b = pd.Timestamp(r["first"]), pd.Timestamp(r["last"])
    I = sorted({t for t, _ in sl.get(s, set()) if a < t <= b})
    N = sorted({t for t in ngl1.get(s, set()) if a < t <= b})
    S = sorted({t for t in soln.get(s, []) if a < t <= b})
    near = lambda t, L: any(abs((t - u).days) <= 2 for u in L)
    rows.append(dict(station=s, in_sitelogs=s in sl or any(l[1:5].upper() == s for l in []), n_sitelog=len(I), n_ngl=len(N), n_soln=len(S),
                     ngl_found_in_sitelog=sum(near(t, I) for t in N), sitelog_found_in_ngl=sum(near(t, N) for t in I),
                     soln_found_in_sitelog=sum(near(t, I) for t in S)))
c = pd.DataFrame(rows)
ids = set()
on = False
for line in open(IGS / "sitelogs.snx", encoding="latin-1"):
    if line.startswith("+SITE/ID"): on = True; continue
    if line.startswith("-SITE/ID"): break
    if on and not line.startswith("*") and len(line) > 5: ids.add(line[1:5].upper())
c["in_sitelogs"] = c.station.isin(ids)
c.to_csv(HERE / "offset_sources_comparison.csv", index=False)
print(f"(1) 629 IGS stations: in sitelogs.snx {c.in_sitelogs.sum()}; documented events within each 2000-2022 record:")
print(f"    sitelogs.snx {c.n_sitelog.sum()} | NGL code-1 {c.n_ngl.sum()} | IGS discontinuities {c.n_soln.sum()}")
print(f"    NGL events also in sitelogs (+-2 d): {c.ngl_found_in_sitelog.sum()}/{c.n_ngl.sum()} "
      f"({100 * c.ngl_found_in_sitelog.sum() / max(c.n_ngl.sum(), 1):.0f}%)")
print(f"    sitelog events also in NGL (+-2 d): {c.sitelog_found_in_ngl.sum()}/{c.n_sitelog.sum()} "
      f"({100 * c.sitelog_found_in_ngl.sum() / max(c.n_sitelog.sum(), 1):.0f}%)")
print(f"    IGS-discontinuity breaks also in sitelogs: {c.soln_found_in_sitelog.sum()}/{c.n_soln.sum()}")
print(f"    stations with NGL events but none in sitelogs: {int(((c.n_ngl > 0) & (c.n_sitelog == 0)).sum())}; "
      f"with sitelog events but none in NGL: {int(((c.n_sitelog > 0) & (c.n_ngl == 0)).sum())}")
for s in ("CRAO", "UNB3", "SUTH", "WTZZ", "KOUC"):
    if s in sl:
        print(f"    {s}: sitelogs {sorted(str(t.date()) + ' ' + k for t, k in sl[s])}")
        print(f"          NGL     {sorted(str(t.date()) for t in ngl1.get(s, []))}")

# (2) coverage
crd = {p.name[:4].upper() for p in (IGS / "plh").glob("*_igs.plh")}
allcrd = {l.strip()[:4].upper() for l in open(r"C:/Users/Majid/AppData/Local/Temp/claude/fd90663083a80ed3/f86ccc14-6fd4-4591-8bc9-9e9697944cce/scratchpad/igs_crd_list.txt") if l.strip().endswith("_igs.plh")}
dh = pd.read_csv(r"G:/GNSS/NGL_Data/_meta/DataHoldings.txt", sep=r"\s+", usecols=[0, 7, 8], names=["sta", "beg", "end"], skiprows=1)
ngl_all = set(dh.sta.str.upper())
z = np.load(r"G:/Focus_Meeting/patchformer_dataset.npz", allow_pickle=True); paper = {str(s).upper() for s in z["stations"]}
print(f"\n(2) IGS combined-series stations (crd): {len(allcrd)}")
print(f"    in the NGL archive (DataHoldings, {len(ngl_all)} stations): {len(allcrd & ngl_all)} ({100 * len(allcrd & ngl_all) / len(allcrd):.0f}%)")
print(f"    in the paper's 5,044: {len(allcrd & paper)}; in NGL but not in the 5,044: {len(allcrd & ngl_all - paper)}; not in NGL at all: {len(allcrd - ngl_all)}")
pd.Series(sorted(allcrd - ngl_all)).to_csv(HERE / "igs_stations_not_in_ngl.csv", index=False, header=["station"])
pd.Series(sorted((allcrd & ngl_all) - paper)).to_csv(HERE / "igs_stations_in_ngl_not_in_paper.csv", index=False, header=["station"])
