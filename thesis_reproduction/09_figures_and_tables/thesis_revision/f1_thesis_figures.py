r"""f1_thesis_figures.py -- figure updates for the thesis revision. Plotting only: every figure is drawn from
existing result files; no model is run.

  fig06_percell_maps.png        Fig. 3.3, re-tiled from the original image (3 x 2 -> rows = components) for legibility
  fig03_framework.png           Fig. 2.1, Stage-2 label "a few selected stations" replaced by "625 IGS stations"
  fig08_igs625_tiers_main.png   Fig. 4.1 (new main-text map): combined agreement classes (IGS625 report script, I2)
  figD1_metric_maps.png         Fig. D.1: correlation and relative RMSE shown separately, legend as display bins
  fig08_grace_maps.png          Fig. 4.4, legend as display bins (same data and bins as before)
  fig09_grace_comparison.png    Fig. 4.5, panel (d) adds the ESMGFZ HYDL (training product, diagnostic) and the GNSS input
  figD5_amplitude_tracking.png  new: std of the estimate vs std of the reference at the 625 IGS stations (log-log)
"""
import json
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont

R = Path(r"G:\Thesis\PoliMi_Thesis\revision")
FIG = R / "figures_rev"
ORIG = Path(r"G:\Thesis\PoliMi_Thesis\thesis_figures")
OUT = R / "analysis" / "out"

# ------------------------------------------------------------------ Fig. 3.3 re-tiling
im = Image.open(ORIG / "fig06_percell_maps.png").convert("RGB")
W, H = im.size
a = np.asarray(im).astype(int)
nonwhite = (a < 245).any(2)
cols = np.where(nonwhite.any(0))[0]; rows = np.where(nonwhite.any(1))[0]
# split into 3 columns and 2 rows at the widest white gaps
def gaps(profile, n):
    blank = ~profile
    runs, start = [], None
    for i, b in enumerate(blank):
        if b and start is None:
            start = i
        if (not b or i == len(blank) - 1) and start is not None:
            runs.append((start, i)); start = None
    inner = [r for r in runs if r[0] > 0 and r[1] < len(blank) - 1]
    inner = sorted(inner, key=lambda r: r[1] - r[0], reverse=True)[:n]
    return sorted([(r[0] + r[1]) // 2 for r in inner])
xc = gaps(nonwhite.any(0), 2); yc = gaps(nonwhite.any(1), 1)
xs = [0] + xc + [W]; ys = [0] + yc + [H]
tiles = [[im.crop((xs[c], ys[r], xs[c + 1], ys[r + 1])) for c in range(3)] for r in range(2)]
tw = max(t.size[0] for row in tiles for t in row); th = max(t.size[1] for row in tiles for t in row)
canvas = Image.new("RGB", (2 * tw, 3 * th), "white")
for comp in range(3):                       # rows of the new figure = NTAL, NTOL, HYDL
    for metric in range(2):                 # columns = correlation, relative RMSE
        t = tiles[metric][comp]
        canvas.paste(t, (metric * tw + (tw - t.size[0]) // 2, comp * th))
canvas.save(FIG / "fig06_percell_maps.png", dpi=(300, 300))
print("Fig 3.3 re-tiled:", canvas.size, "cuts", xc, yc)

# ------------------------------------------------------------------ Fig. 2.1 label
im = Image.open(ORIG / "fig03_framework.png").convert("RGB")
a = np.asarray(im)
print("framework size", im.size)
im.save(OUT / "_framework_original_copy.png")

# ------------------------------------------------------------------ IGS maps (Fig. 4.1 main, Fig. D.1)
code = Path(r"G:\Thesis\IGS625_RealGNSS_Report\code\i2_figures.py").read_text(encoding="utf-8")
cut = code.index("# ------------------------------------------------------------------ I3 regional zoom")
code = code[:cut]
code = code.replace(r'F = Path(r"G:\Thesis\IGS625_RealGNSS_Report\figures")', f'F = Path(r"{OUT}")')
old_leg = '''["poor (r < 0.5 | rel. RMSE > 1)", "moderate (0.5–0.7 | 0.7–1)",
                                                                           "good (0.7–0.9 | 0.5–0.7)", "very good (> 0.9 | < 0.5)"]'''
assert old_leg in code
code = code.replace(old_leg, '["r < 0.5 | rel. RMSE > 1", "r 0.5–0.7 | rel. RMSE 0.7–1", "r 0.7–0.9 | rel. RMSE 0.5–0.7", "r > 0.9 | rel. RMSE < 0.5"]')
code = code.replace('title="agreement class (correlation | relative RMSE); bars: share of the 625 stations"',
                    'title="display bins of each metric, identical for all components (not the agreement classes of Table 4.1); bars: share of the 625 stations"')
exec(compile(code, "i2_thesis_variant", "exec"), {"__name__": "__main__"})
Image.open(OUT / "I1_class_maps_r_relrmse_625.png").save(FIG / "figD1_metric_maps.png")
Image.open(OUT / "I2_tier_maps_625.png").save(FIG / "fig08_igs625_tiers_main.png")
print("IGS maps written")

# ------------------------------------------------------------------ GRACE figures (Fig. 4.4, 4.5)
code = Path(r"G:\Thesis\GRACE_integration\code\g3_figures.py").read_text(encoding="utf-8")
code = code.replace(r'F = Path(r"G:\Thesis\GRACE_integration\figures")', f'F = Path(r"{OUT}")')
code = code.replace("HYDL station of Fig. 8", "HYDL station of Fig. 4.2")
assert 'label=f"{QLAB[k]} ({labs[k]})"' in code
code = code.replace('label=f"{QLAB[k]} ({labs[k]})"', 'label=f"{labs[k]}"')
code = code.replace('title=("correlation r" if ri == 0 else "relative RMSE") + " with GRACE HYDL"',
                    'title=("correlation r" if ri == 0 else "relative RMSE") + " with GRACE HYDL (display bins of Fig. D.1)"')
old_loop = '''    g, n, m = M["CSR_land_noice"][i], M["NN_HYDL"][i], M["MERRA2"][i]
    ok = np.isfinite(g) & np.isfinite(n) & np.isfinite(m)'''
new_loop = '''    g, n, m = M["CSR_land_noice"][i], M["NN_HYDL"][i], M["MERRA2"][i]
    ok = np.isfinite(g) & np.isfinite(n) & np.isfinite(m)
    extra = k == len(ex) - 1
    if extra:
        ok = ok & np.isfinite(M["ESMGFZ"][i]) & np.isfinite(M["GNSS"][i])'''
assert old_loop in code
code = code.replace(old_loop, new_loop)
old_series = '''    for v, c, lw, lab in ((dt(g), GRA, 1.3, "GRACE HYDL (CSR)"), (dt(m), REF, 0.9, "MERRA-2 (EOST)"), (dt(n), EST, 1.1, "Patch-based Transformer estimate")):'''
new_series = '''    series = [(dt(g), GRA, 1.3, "GRACE HYDL (CSR)"), (dt(m), REF, 0.9, "MERRA-2 (EOST)"), (dt(n), EST, 1.1, "Patch-based Transformer estimate")]
    if extra:
        series += [(dt(M["ESMGFZ"][i]), ESM, 0.9, "ESMGFZ HYDL (training product)"), (dt(M["GNSS"][i]), GNS, 0.8, "GNSS input")]
    for v, c, lw, lab in series:'''
assert old_series in code
code = code.replace(old_series, new_series)
old_title = '''    ax.set_title(f"vs GRACE:  estimate r {fmt(s1.r_detr)}, rel. RMSE {fmt(s1.rel_rmse_detr)}  |  MERRA-2 r {fmt(s2.r_detr)}, rel. RMSE {fmt(s2.rel_rmse_detr)}",
                 loc="right", fontsize=6.8, color="0.25")'''
new_title = '''    ttl = f"vs GRACE:  estimate r {fmt(s1.r_detr)}, rel. RMSE {fmt(s1.rel_rmse_detr)}  |  MERRA-2 r {fmt(s2.r_detr)}, rel. RMSE {fmt(s2.rel_rmse_detr)}"
    if extra:
        s3, s4 = es.loc[sta], gn.loc[sta]
        ttl += f"\\nESMGFZ r {fmt(s3.r_detr)}, rel. RMSE {fmt(s3.rel_rmse_detr)}  |  GNSS input* r {fmt(s4.r_detr)}, rel. RMSE {fmt(s4.rel_rmse_detr)}"
        ax.legend(ncol=2, loc="lower left", frameon=False, fontsize=6.3, bbox_to_anchor=(0, -0.02),
                  handles=[ax.lines[3], ax.lines[4]])
    ax.set_title(ttl, loc="right", fontsize=6.8, color="0.25")'''
assert old_title in code
code = code.replace(old_title, new_title)
code = code[:code.index("# ------------------------------------------------------------------ Fig. C1 verification")]
exec(compile(code, "g3_thesis_variant", "exec"), {"__name__": "__main__"})
Image.open(OUT / "Fig08_grace_maps.png").save(FIG / "fig08_grace_maps.png")
Image.open(OUT / "Fig09_grace_comparison.png").save(FIG / "fig09_grace_comparison.png")
print("GRACE figures written")

# ------------------------------------------------------------------ amplitude tracking
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
plt.rcParams.update({"font.size": 8, "axes.titlesize": 8.5, "savefig.dpi": 300, "font.family": "DejaVu Sans"})
P = json.load(open(OUT / "r2_4_amplitude_points.json"))
S = pd.read_csv(OUT / "r2_4_amplitude_tracking.csv").set_index("component")
DISP = {"HYDL": "MERRA-2", "NTAL": "ERA5 IB", "NTOL": "ECCO2"}
fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.6))
for ax, c, L in zip(axs, ("HYDL", "NTAL", "NTOL"), "abc"):
    x, y = np.array(P[c]["sref"]), np.array(P[c]["sest"])
    ax.scatter(x, y, s=4, color="#D55E00", alpha=0.45, lw=0)
    lo = min(np.percentile(x, 0.5), np.percentile(y, 0.5)) * 0.8
    hi = max(np.percentile(x, 99.5), np.percentile(y, 99.5)) * 1.25      # axes clipped to the central 99% of stations
    xx = np.logspace(np.log10(lo), np.log10(hi), 50)
    ax.plot(xx, xx, color="0.4", lw=0.7, ls=":", label="1:1")
    s = S.loc[c]
    ax.plot(xx, 10 ** s.intercept * xx ** s.slope, color="black", lw=1.0,
            label=f"slope {s.slope:.2f} ({s.slope_ci_lo:.2f}–{s.slope_ci_hi:.2f})")
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
    ax.set_title(f"({L}) {c} vs {DISP[c]}", loc="left")
    ax.set_xlabel("std of reference (mm)")
    if c == "HYDL":
        ax.set_ylabel("std of estimate (mm)")
    ax.legend(loc="upper left", frameon=False, fontsize=6.8)
    ax.grid(color="0.92", lw=0.5, which="both")
fig.tight_layout(); fig.savefig(FIG / "figD5_amplitude_tracking.png"); plt.close(fig)
print("amplitude tracking written")
