"""NTOL colour change after supervisor review (26 Nov 2026): the light Okabe-Ito sky blue #56B4E9 is hard to see in
print, so NTOL becomes Okabe-Ito vermillion #D55E00 in every paper figure that used the sky blue:
Fig. 4, Fig. 5, Fig. S5 (latitude profile) and Fig. S7 (variance ratio).

The original plotting scripts are NOT modified. Each is read, only the NTOL colour and the output names are changed,
PDF output is dropped (PNG only), and the code is executed. Data, layout, fonts, markers and line styles are unchanged.
Run with  --check  to execute with the ORIGINAL colour and confirm that the outputs are byte-identical to the figures
currently in the paper (proves that only the colour differs).
"""
import sys, re, hashlib
from pathlib import Path

HERE = Path(r'G:/ESMGFZ/Closed-loop Results')
FIGP = HERE / 'patchformer_land_4src_direct_noise_8k2k' / 'figures_paper'
OLD, NEW = '#56B4E9', '#D55E00'
CHECK = '--check' in sys.argv
COLOUR = OLD if CHECK else NEW
TAG = 'check' if CHECK else 'ntoldark'


def run(src_name, transforms):
    src = (HERE / src_name).read_text(encoding='utf-8')
    assert src.count(f"'NTOL': '{OLD}'") == 1, src_name
    src = src.replace(f"'NTOL': '{OLD}'", f"'NTOL': '{COLOUR}'")
    for a, b in transforms:
        assert a in src, (src_name, a)
        src = src.replace(a, b)
    exec(compile(src, src_name, 'exec'), {'__name__': '__main__'})


# Fig. 5
run('plot_fig5_gain_coherence_v2.py', [
    ("for ext in ('pdf', 'png'):\n    fig.savefig(OUT / f'fig5_gain_coherence_loadings_mm_v2.{ext}', bbox_inches='tight')",
     f"fig.savefig(OUT / 'fig5_gain_coherence_{TAG}.png', bbox_inches='tight')"),
    ("print('->', OUT / 'fig5_gain_coherence_loadings_mm_v2.pdf')", "")])

# Fig. 4 (and S2, which has no NTOL colour; written but not used)
run('plot_compensation_fig_v4_split.py', [
    ("'fig04_reconstruction_attribution_v4.png'", f"'fig04_reconstruction_attribution_{TAG}.png'"),
    ("'figS2_reconstruction_percell_v4.png'", f"'figS2_reconstruction_percell_{TAG}.png'")])

# Figs. S5 and S7: only the two needed blocks of plot_results_rev_figs.py
src = (HERE / 'plot_results_rev_figs.py').read_text(encoding='utf-8')
head = src[:src.index('# ---------------------------------------------------------------- positional shift, correlation only')]
lat = src[src.index('# ---------------------------------------------------------------- latitude profile only'):
          src.index('# ---------------------------------------------------------------- amplitude maps')]
head = head.replace("    for ext in ('pdf', 'png'):\n        fig.savefig(OUT / f'{name}.{ext}', bbox_inches='tight', pad_inches=0.04)",
                    "    fig.savefig(OUT / f'{name}.png', bbox_inches='tight', pad_inches=0.04)")
assert "'pdf'" not in head
assert head.count(f"'NTOL': '{OLD}'") == 1
head = head.replace(f"'NTOL': '{OLD}'", f"'NTOL': '{COLOUR}'")
lat = lat.replace("save(fig, 'figS_geo_relrmse_lat')", f"save(fig, 'figS5_latitude_profile_{TAG}')")
lat = lat.replace("save(fig, 'figS_recovery_vs_variance_ratio')", f"save(fig, 'figS7_variance_ratio_{TAG}')")
exec(compile(head + lat, 'plot_results_rev_figs.py[S5,S7]', 'exec'), {'__name__': '__main__'})

if CHECK:
    paper = Path(r'G:/Thesis/Overleaf_paper/figures')
    pairs = [('fig5_gain_coherence_check.png', 'fig05_gain_coherence.png'),
             ('fig04_reconstruction_attribution_check.png', 'fig04_reconstruction_attribution.png'),
             ('figS5_latitude_profile_check.png', 'figS5_latitude_profile.png'),
             ('figS7_variance_ratio_check.png', 'figS7_variance_ratio.png')]
    md5 = lambda p: hashlib.md5(p.read_bytes()).hexdigest()
    for new, old in pairs:
        print('IDENTICAL' if md5(FIGP / new) == md5(paper / old) else 'DIFFERENT', new, '<->', old)
