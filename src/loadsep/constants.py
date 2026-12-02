"""Fixed conventions shared by all modules.

Thesis reference: Sect. 1.4.1 (common grid and calendar), Sect. 2.1 (sources).
"""
import numpy as np
import pandas as pd

#: Output channels of the network, always in this order (channel 0..3).
SOURCES = ("NTAL", "NTOL", "HYDL", "Noise")
N_SOURCES = len(SOURCES)

#: Calendar of the thesis experiment: daily, 2000-01-01 ... 2022-12-31 (8,401 days).
#: The released checkpoint was trained on exactly this window with absolute positional encoding
#: (patch index 0 = 1 January 2000); real series must be placed on this calendar (see docs/data_requirements.md).
THESIS_START = "2000-01-01"
THESIS_END = "2022-12-31"
THESIS_N_DAYS = 8401

#: Modified Julian Date epoch.
MJD_EPOCH = pd.Timestamp("1858-11-17")

#: Metres -> millimetres.
M_TO_MM = 1000.0


def daily_axis(start=THESIS_START, n_days=THESIS_N_DAYS):
    """Daily DatetimeIndex of length n_days starting at `start`."""
    return pd.date_range(start, periods=n_days, freq="D")


def grid_1deg():
    """Cell centres of the global 1-degree grid used in the thesis: lat 89.5 ... -89.5 (descending),
    lon -179.5 ... 179.5 (ascending)."""
    return np.arange(89.5, -90.0, -1.0), np.arange(-179.5, 180.0, 1.0)
