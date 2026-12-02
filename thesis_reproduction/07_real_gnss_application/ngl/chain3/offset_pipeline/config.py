"""
Project-wide paths and constants for the GNSS offset-detection pipeline.

Data-provenance rule (do not violate): RAW_TENV3_DIR points at the
existing, external NGL download tree under G:\\GNSS\\NGL_Data\\tenv3.
Nothing in this package ever writes into that directory. All pipeline
outputs go under OUTPUT_ROOT, inside *this* project.
"""
from pathlib import Path

# --- External, read-only raw data (owned by the G:\GNSS\NGL_Data project) ---
RAW_TENV3_DIR = Path(r"G:\GNSS\NGL_Data\tenv3")
NGL_STEPS_TXT = Path(r"G:\GNSS\NGL_Data\_meta\steps.txt")
NGL_DATA_HOLDINGS = Path(r"G:\GNSS\NGL_Data\_meta\DataHoldings.txt")

# --- This project's own output tree ---
PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_ROOT = PROJECT_ROOT / "outputs"
PHASE1_DIR = OUTPUT_ROOT / "phase1"
PHASE1_PLOTS_DIR = PHASE1_DIR / "plots"
PHASE2_DIR = OUTPUT_ROOT / "phase2"
PHASE2_PLOTS_DIR = PHASE2_DIR / "plots"

# --- tenv3 column layout (0-indexed), verified against the corpus header ---
# site YYMMMDD yyyy.yyyy __MJD week d reflon _e0(m) __east(m) ____n0(m)
# _north(m) u0(m) ____up(m) _ant(m) sig_e(m) sig_n(m) sig_u(m) __corr_en
# __corr_eu __corr_nu _latitude(deg) _longitude(deg) __height(m)
TENV3_COLUMNS = [
    "site", "yymmmdd", "decimal_year", "mjd", "gps_week", "day_of_week",
    "reflon", "e0", "east_frac", "n0", "north_frac", "u0", "up_frac",
    "antenna_height", "sig_e", "sig_n", "sig_u",
    "corr_en", "corr_eu", "corr_nu", "latitude_deg", "longitude_deg",
    "height_m",
]
TENV3_N_FIELDS = len(TENV3_COLUMNS)  # 23, verified corpus-wide by Phase00

# Reference-value + fraction pairs, per component, needed to reconstruct
# the true metre-level coordinate: value_m = ref_col + frac_col.
COMPONENT_COLUMNS = {
    "east": ("e0", "east_frac", "sig_e"),
    "north": ("n0", "north_frac", "sig_n"),
    "up": ("u0", "up_frac", "sig_u"),
}
VALID_COMPONENTS = tuple(COMPONENT_COLUMNS)

# MJD epoch (Modified Julian Date day 0)
MJD_EPOCH = "1858-11-17"
