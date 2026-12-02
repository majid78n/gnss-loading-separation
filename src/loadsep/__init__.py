"""loadsep: separation of non-tidal atmospheric (NTAL), non-tidal oceanic (NTOL) and hydrological (HYDL)
loading and noise from single-station GNSS vertical time series with a patch-based Transformer (PatchFormer).

Package layout (see docs/code_map.md):
    loadsep.constants       source names, calendar, grid helpers
    loadsep.config          YAML configuration -> dataclasses
    loadsep.io              NetCDF grids, GNSS series, EOST references, SINEX discontinuities
    loadsep.data            grid preparation (daily mean, 1-degree regridding), candidate cells, split, normalisation
    loadsep.noise           white + power-law noise (Hector driving-noise model) generator
    loadsep.model           PatchFormer network
    loadsep.training        loss and training loop
    loadsep.inference       separation of real (gappy) GNSS series
    loadsep.preprocessing   robust trajectory model, steps, outliers for real GNSS series
    loadsep.evaluation      comparison statistics, agreement classes, closed-loop metrics
    loadsep.cli             command-line interface (`loadsep ...`)
"""
from .constants import N_SOURCES, SOURCES

__version__ = "1.0.0"
__all__ = ["N_SOURCES", "SOURCES", "__version__"]
