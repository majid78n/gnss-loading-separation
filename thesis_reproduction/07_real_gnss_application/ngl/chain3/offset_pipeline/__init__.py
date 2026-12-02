"""GNSS offset-detection pipeline (paper: Arias-Gallegos, Koivula & Nordman,
"A hybrid method for accurate offset detection in GNSS time series",
Journal of Geodetic Science, 2026).

Phase 1 (this package, as of now): load raw NGL tenv3 data, reconstruct
true E/N/U coordinates, and build a clean, reproducible, gap-explicit
input representation for the paper's method. No detrending, filtering,
PELT, or offset correction happens here -- that is later phases.
"""
