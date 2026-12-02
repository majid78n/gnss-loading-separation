r"""n6_fig_masking.py -- figure R10: controlled masking experiment (n4_masking_experiment.py)."""
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

D = Path(r"G:\Thesis\NGL5044_RealGNSS_Report\data"); F = Path(r"G:\Thesis\NGL5044_RealGNSS_Report\figures")
S = pd.read_csv(D / "masking_experiment_summary.csv")
TF = FuncFormatter(lambda v, _: (f"{v:.2f}".rstrip("0").rstrip(".") if abs(v) > 1e-12 else "0"))
plt.rcParams.update({"font.size": 8, "savefig.dpi": 300, "font.family": "DejaVu Sans"})
fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.7))
for c, col in (("HYDL", "#0072B2"), ("NTAL", "#D55E00"), ("NTOL", "#009E73")):
    q = S[S.component == c].sort_values("keep_fraction")
    axs[0].plot(q.keep_fraction, q.std_ratio_full, "o-", color=col, ms=4, label=c)
    axs[1].plot(q.keep_fraction, q.r_full, "o-", color=col, ms=4, label=c)
for ax, lab, t in ((axs[0], "std ratio, masked run / full run", "(a) amplitude of the estimate"),
                   (axs[1], "r, masked run vs full run", "(b) temporal pattern of the estimate")):
    ax.set_xlabel("observed fraction of the 2000–2022 window kept"); ax.set_ylabel(lab); ax.set_title(t, loc="left")
    ax.grid(color="0.9", lw=0.5); ax.set_ylim(0, 1.05); ax.xaxis.set_major_formatter(TF); ax.yaxis.set_major_formatter(TF)
    ax.axhline(1, color="0.5", lw=0.6, ls=":")
axs[0].legend(frameon=False, fontsize=7)
fig.tight_layout(); fig.savefig(F / "R10_masking_experiment.png"); plt.close(fig)
print("ok")
