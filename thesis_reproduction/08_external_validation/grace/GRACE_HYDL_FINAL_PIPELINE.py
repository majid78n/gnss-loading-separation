#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
GRACE_HYDL_FINAL_PIPELINE.py
=============================================================================
GRACE/GRACE-FO CSR Mascon -> station-specific GRACE-only Hydrological
Loading (HYDL) vertical displacement pipeline.

PRODUCTION PHYSICAL FORMULATION (cell-level, no mascon-uniformity assumption):

    CSR Mascon LWE (0.25 deg grid), land cells only
        -> M_i(t) = rho_water * LWE_i(t)/100 * A_i          [kg]  (per 0.25-deg cell)
        -> psi_{i,s} = great-circle angular distance(cell i, station s)
        -> G(psi) = Farrell (1972) radial elastic Green's function [m/kg]
        -> HYDL_s(t) = sum_i  M_i(t) * G(psi_{i,s})           [m]  <-- PRODUCTION

    Mascon-level aggregation (area-weighted mean/mass, footprint- and
    centroid-averaged Green's functions) is retained ONLY as an internal
    diagnostic: it is used to (a) produce the required mascon geometry/
    LWE/mass diagnostic outputs, and (b) explicitly quantify -- not assume
    away -- the error introduced by mascon aggregation, by comparing the
    mascon-based HYDL against the cell-level production HYDL for every
    station. It never feeds into the production HYDL.

GRACE-only: no GLDAS/ERA5/MERRA-2/Noah/GNSS-loading products are used
anywhere in the physical chain or for calibration/validation. All
validation is internal (metadata/product-identity checks, unit
consistency, grid/geometry consistency, mass-conversion consistency,
missing-data accounting, Green's-function range/consistency checks,
interpolation sensitivity, centroid-vs-footprint-vs-cell-level sensitivity,
matrix-reconstruction/implementation checks, time-axis consistency,
station-coordinate validation, gross-magnitude plausibility).

Run:
    cd G:\\ESMGFZ
    python GRACE_HYDL_FINAL_PIPELINE.py
=============================================================================
"""

import os
import re
import sys
import json
import time
import logging
import datetime as dt

import numpy as np
import pandas as pd
import xarray as xr
from scipy import sparse
from scipy.interpolate import PchipInterpolator

# =============================================================================
# 0. CONFIGURATION
# =============================================================================

CONFIG = dict(

    # ---- authoritative CSR inputs ------------------------------------------
    # All raw CSR products now live under G:\ESMGFZ\GRACE\input (moved out of
    # C:\Users\Majid\Downloads, which was never meant to be a permanent data
    # store) -- everything genuinely part of the GRACE/HYDL project lives
    # under G:\ESMGFZ\GRACE (see GRACE/README.md).
    CSR_MASCON_FILE=r"G:\ESMGFZ\GRACE\input\CSR_GRACE_GRACE-FO_RL0603_Mascons_all-corrections.nc",
    CSR_LANDMASK_FILE=r"G:\ESMGFZ\GRACE\input\CSR_GRACE_GRACE-FO_RL06_Mascons_v02_LandMask.nc",
    CSR_MAPPING_FILE=r"G:\ESMGFZ\GRACE\input\CSR_GRACE_GRACE-FO_RL0603_mascons_mapping_file.nc",

    # ---- Farrell (1972) Table A5 radial elastic Green's function ----------
    FARRELL_CSV=r"G:\ESMGFZ\GRACE\input\Farrell_A5_Radial_Green_Function.csv",

    # ---- stations -----------------------------------------------------------
    # CSV columns: station, latitude, longitude, height. Missing -> a single
    # PDEL fallback is used and a template CSV is written. Works unmodified
    # for 1..400+ stations.
    STATIONS_CSV=r"G:\ESMGFZ\GRACE\input\stations.csv",

    # ---- legacy file: OPTIONAL HISTORICAL DIAGNOSTIC ONLY -------------------
    # Never read into the production computation. The production output is
    # bit-for-bit identical whether or not this file/flag exists.
    LEGACY_MASCON_TIMESERIES=r"G:\ESMGFZ\GRACE\legacy_output\GRACE_land_mascon_timeseries.nc",
    VALIDATE_LEGACY=False,

    # ---- outputs --------------------------------------------------------
    OUTPUT_DIR=r"G:\ESMGFZ\GRACE\output",

    # ---- physical constants -------------------------------------------------
    # CSR global attribute "postprocess_1": "Water density used to convert
    # to equivalent water height: 1025 kg/m^3" -- CSR's own documented
    # convention, used consistently to invert LWE -> mass.
    RHO_WATER=1025.0,  # kg/m^3

    # Earth radius for 0.25-degree GRID CELL AREA (CSR "user_note_3":
    # ellipsoid semi-major axis 6378.1363 km). Distinct from the radius
    # implicit in the Farrell Green's-function table (Phase 6).
    EARTH_RADIUS_GRID_M=6378136.3,

    # ---- missing-data handling ---------------------------------------------
    # (1) Mascon-level DIAGNOSTIC only (Part 3 formula): below this
    #     fraction of a mascon's area having finite LWE at an epoch, the
    #     diagnostic LWE_m/mass_m for that (mascon,epoch) are NaN.
    # (2) Cell-level PRODUCTION: below this fraction of TOTAL LAND area
    #     having finite LWE at an epoch (globally), that epoch's production
    #     HYDL is NaN for every station -- individual missing cells are
    #     simply excluded from the summation (never treated as zero mass);
    #     this global gate only guards against epochs so incomplete that
    #     the resulting sum would not represent "land loading" at all.
    VALID_AREA_FRACTION_THRESHOLD=0.95,

    # Tolerance for the (non-gating) within-mascon spatial-uniformity
    # diagnostic -- reporting only, see Part 2 correction.
    UNIFORMITY_TOL_CM=1.0e-2,

    # ---- memory architecture -------------------------------------------------
    # Epochs processed per chunk while extracting/aggregating LWE (bounds
    # peak memory instead of loading the full ~1 GB (time,lat,lon) cube).
    TIME_CHUNK_SIZE=50,
    # Stations processed per chunk while building the Green's function
    # (bounds peak memory to O(STATION_CHUNK_SIZE x n_land_cell) instead of
    # O(n_station x n_land_cell) or, worse, O(time x n_cell x n_station)).
    STATION_CHUNK_SIZE=25,

    # ---- gross-magnitude sanity check (plausibility only, not validation) ----
    GROSS_MAGNITUDE_THRESHOLD_MM=200.0,

    # ---- optional bulky output (mascon-level only; a cell-level cube would
    # be (time x ~365000 cells x n_station), infeasible -- see Phase 9) ------
    SAVE_CONTRIBUTION_CUBE=False,
)

# =============================================================================
# LOGGING / FAILURE HANDLING
# =============================================================================

def make_logger(output_dir):
    os.makedirs(output_dir, exist_ok=True)
    logger = logging.getLogger("GRACE_HYDL")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fmt = logging.Formatter("%(asctime)s | %(levelname)-7s | %(message)s", datefmt="%H:%M:%S")
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    logger.addHandler(sh)
    fh = logging.FileHandler(os.path.join(output_dir, "pipeline_run.log"), mode="w", encoding="utf-8")
    fh.setFormatter(fmt)
    logger.addHandler(fh)
    return logger


class Fail(RuntimeError):
    """Raised for any hard, load-bearing validation failure (Part 14's FAIL
    category list). These are always unconditional -- there is no "strict
    mode" toggle that can soften a broken grid, invalid units, Green's
    function extrapolation, invalid station coordinates, a broken time
    axis, or a NaN/Inf structural failure. Non-critical diagnostics use
    `warn()` instead and only ever downgrade the final status to
    PASS_WITH_WARNINGS."""


def hard_fail(report, ok, message, log, category="general"):
    """Unconditional hard-failure gate (Part 14). If `ok` is False: record
    into report['hard_failures'] and raise Fail immediately."""
    if ok:
        return True
    entry = f"[{category}] {message}"
    report.setdefault("hard_failures", []).append(entry)
    raise Fail(message)


def warn(report, message, log, category="general"):
    """Non-fatal diagnostic/warning (Part 14). Recorded into
    report['warnings'] and downgrades final status to PASS_WITH_WARNINGS,
    but never stops the run."""
    entry = f"[{category}] {message}"
    report.setdefault("warnings", []).append(entry)
    log.warning(f"  WARNING ({category}): {message}")


# =============================================================================
# PHASE 1 -- LOAD + VALIDATE CSR RAW PRODUCT (robust, metadata-based units)
# =============================================================================

def validate_lwe_units(ds, report, log):
    """
    Robust, metadata-based LWE unit validation (Part 4).

    - If lwe_thickness has an explicit units/Units attribute: it must say
      'cm' (case-insensitive). If it says anything else -> UNCONDITIONAL
      FAIL (an explicit, contradicting attribute is a hard data error, not
      a policy call).
    - If no variable-level attribute exists at all (the actual failure mode
      in this project's CSR file copy): fall back to global-metadata
      product identification (title/subtitle/summary/variable). If that
      identification is unambiguous, accept the documented CSR Mascon LWE
      cm convention and record the exact evidence used. If identification
      is ALSO ambiguous -> UNCONDITIONAL FAIL (Part 14: "invalid units").
    - Units are NEVER inferred from numeric magnitude.
    """
    var_attrs = {str(k).lower(): v for k, v in ds["lwe_thickness"].attrs.items()}
    unit_attr = var_attrs.get("units")

    g = {k.lower(): str(v) for k, v in ds.attrs.items()}
    title, subtitle, summary = g.get("title", ""), g.get("subtitle", ""), g.get("summary", "")
    variable_desc, postprocess_1 = g.get("variable", ""), g.get("postprocess_1", "")

    evidence = dict(variable_level_units_attr=unit_attr, global_variable=variable_desc,
                     global_title=title, global_subtitle=subtitle, global_summary=summary,
                     global_postprocess_1=postprocess_1)

    id_hits = []
    if "liquid water equivalent" in variable_desc.lower():
        id_hits.append("global:variable")
    if "mascon" in title.lower() and ("csr" in title.lower() or "grace" in title.lower()):
        id_hits.append("global:title")
    if "grace" in subtitle.lower() or "mascon" in subtitle.lower():
        id_hits.append("global:subtitle")
    if "mascon" in summary.lower() or "grace" in summary.lower():
        id_hits.append("global:summary")
    is_identified_product = len(id_hits) >= 1

    detected_unit = None
    unit_source = None
    unit_validation_method = None

    if unit_attr is not None:
        if str(unit_attr).strip().lower() == "cm":
            detected_unit, unit_source, unit_validation_method = "cm", "variable_attrs.units", "explicit_variable_attribute"
        else:
            report["input_validation"] = report.get("input_validation", {})
            report["input_validation"]["lwe_units_evidence"] = evidence
            hard_fail(report, False,
                      f"lwe_thickness has an explicit units attribute '{unit_attr}' that is NOT "
                      f"'cm'. Refusing to override an explicit, contradicting attribute.",
                      log, "units")
    else:
        hard_fail(report, is_identified_product,
                  "lwe_thickness has no variable-level units attribute AND global metadata "
                  "(title/subtitle/summary/variable) does not unambiguously identify this as a "
                  "CSR GRACE/GRACE-FO Mascon LWE product. Refusing to assume centimeters.",
                  log, "units")
        detected_unit = "cm"
        unit_source = f"global_metadata_identification ({', '.join(id_hits)})"
        unit_validation_method = "metadata_identification_no_explicit_attribute"

    unit_status = "CONFIRMED" if detected_unit == "cm" else "REJECTED"
    log.info(f"  unit validation: detected_unit={detected_unit}, source={unit_source}, "
             f"method={unit_validation_method}, status={unit_status}")

    if "1025" not in postprocess_1:
        warn(report, "global attribute 'postprocess_1' does not mention the expected 1025 "
                      "kg/m^3 density convention -- flagged for manual review.", log, "units")

    report["input_validation"] = report.get("input_validation", {})
    report["input_validation"]["lwe_units"] = dict(
        detected_unit=detected_unit, unit_source=unit_source,
        unit_validation_method=unit_validation_method, unit_validation_status=unit_status,
        evidence=evidence, identification_hits=id_hits,
        validation_type="mathematical/metadata consistency check",
    )
    return detected_unit


def load_and_validate_csr(cfg, report, log):
    log.info("PHASE 1: loading CSR mascon product")
    ds = xr.open_dataset(cfg["CSR_MASCON_FILE"])

    for req in ("lwe_thickness", "lat", "lon", "time"):
        hard_fail(report, req in ds.variables, f"CSR mascon file is missing required variable '{req}'",
                  log, "input_validation")

    nlat, nlon = ds.sizes["lat"], ds.sizes["lon"]
    log.info(f"  grid: lat={nlat}, lon={nlon}, time={ds.sizes['time']}")

    detected_unit = validate_lwe_units(ds, report, log)
    hard_fail(report, detected_unit == "cm",
              f"Final detected LWE unit is '{detected_unit}', expected 'cm'.", log, "units")

    iv = report["input_validation"]
    iv.update(
        product_title=str(ds.attrs.get("title", "")),
        product_subtitle=str(ds.attrs.get("subtitle", "")),
        product_version=str(ds.attrs.get("product_version", "")),
        time_coverage_start=str(ds.attrs.get("time_coverage_start", "")),
        time_coverage_end=str(ds.attrs.get("time_coverage_end", "")),
        grid_nlat=int(nlat), grid_nlon=int(nlon), n_time=int(ds.sizes["time"]),
        lat_min=float(ds["lat"].values.min()), lat_max=float(ds["lat"].values.max()),
        lon_min=float(ds["lon"].values.min()), lon_max=float(ds["lon"].values.max()),
        rho_water_kg_m3=cfg["RHO_WATER"],
    )
    return ds


def load_auxiliary_grids(cfg, report, log):
    log.info("PHASE 1b: loading CSR land mask + CSR mascon mapping file (NO external land mask)")
    mask_ds = xr.open_dataset(cfg["CSR_LANDMASK_FILE"])
    mapping_ds = xr.open_dataset(cfg["CSR_MAPPING_FILE"])

    ok_mask = "LO_val" in mask_ds.variables
    hard_fail(report, ok_mask, "CSR land mask file missing variable 'LO_val'", log, "input_validation")
    ok_map = "mascon_id" in mapping_ds.variables
    hard_fail(report, ok_map, "CSR mapping file missing variable 'mascon_id'", log, "input_validation")

    report["input_validation"]["land_mask_valid"] = bool(ok_mask)
    report["input_validation"]["mapping_file_valid"] = bool(ok_map)
    return mask_ds, mapping_ds


def validate_grids(ds, mask_ds, mapping_ds, report, log):
    """Grid consistency: mathematical/geometric consistency check. The CSR
    grids are never resampled or shifted -- they must match exactly, or the
    pipeline fails."""
    log.info("PHASE 1c: validating grid consistency (dims/lat/lon/orientation, no resampling)")
    checks = {
        "lat_match_mask": bool(np.array_equal(ds["lat"].values, mask_ds["lat"].values)),
        "lon_match_mask": bool(np.array_equal(ds["lon"].values, mask_ds["lon"].values)),
        "lat_match_mapping": bool(np.array_equal(ds["lat"].values, mapping_ds["lat"].values)),
        "lon_match_mapping": bool(np.array_equal(ds["lon"].values, mapping_ds["lon"].values)),
        "dims_match_mask": (ds.sizes["lat"], ds.sizes["lon"]) == (mask_ds.sizes["lat"], mask_ds.sizes["lon"]),
        "dims_match_mapping": (ds.sizes["lat"], ds.sizes["lon"]) == (mapping_ds.sizes["lat"], mapping_ds.sizes["lon"]),
    }
    for k, v in checks.items():
        log.info(f"  {k}: {'PASS' if v else 'FAIL'}")

    lat_spacing = np.diff(ds["lat"].values)
    lon_spacing = np.diff(ds["lon"].values)
    checks["lat_spacing_uniform"] = bool(np.allclose(lat_spacing, lat_spacing[0], atol=1e-6))
    checks["lon_spacing_uniform"] = bool(np.allclose(lon_spacing, lon_spacing[0], atol=1e-6))
    checks["lat_spacing_deg"] = float(lat_spacing[0])
    checks["lon_spacing_deg"] = float(lon_spacing[0])

    hard_fail(report, all(bool(v) if isinstance(v, (bool, np.bool_)) else True for v in checks.values()),
              f"Grid consistency validation failed: {checks}", log, "grid")

    report["input_validation"]["grid_checks"] = checks
    return checks


# =============================================================================
# PHASE 2 -- GRID CELL GEOMETRY
# =============================================================================

def compute_cell_area(lat_deg, lon_deg, R, report, log):
    """Spherical cell area: A = R^2 * d_lambda * (sin(phi_N) - sin(phi_S)).
    R = CSR's documented ellipsoid semi-major axis (user_note_3:
    6378.1363 km); no eccentricity is published for this specific grid
    representation, so the spherical formula with R=a is the best-
    justified, CSR-consistent choice. Global area-sum-vs-sphere agreement
    is checked below as a hard geometric consistency requirement."""
    dlat = np.deg2rad(0.25)
    dlon = np.deg2rad(0.25)
    lat_rad = np.deg2rad(lat_deg.astype(np.float64))
    lat_south = lat_rad - dlat / 2.0
    lat_north = lat_rad + dlat / 2.0
    area_1d = R ** 2 * dlon * (np.sin(lat_north) - np.sin(lat_south))
    cell_area = np.broadcast_to(area_1d[:, None], (len(lat_deg), len(lon_deg))).copy()

    total_km2 = cell_area.sum() / 1e6
    earth_surface_km2 = 4 * np.pi * R ** 2 / 1e6
    ratio = total_km2 / earth_surface_km2
    log.info(f"  cell area range: {cell_area.min()/1e6:.3f} .. {cell_area.max()/1e6:.3f} km^2")
    log.info(f"  sum of all cell areas: {total_km2:,.0f} km^2 (sphere={earth_surface_km2:,.0f} km^2, ratio={ratio:.6f})")

    hard_fail(report, abs(ratio - 1.0) <= 1e-6,
              "Sum of grid cell areas does not reproduce the sphere surface area -- "
              "impossible geometry.", log, "grid")

    report["geometry"] = report.get("geometry", {})
    report["geometry"].update(cell_area_min_m2=float(cell_area.min()), cell_area_max_m2=float(cell_area.max()),
                               total_grid_area_m2=float(cell_area.sum()), sphere_area_ratio=float(ratio),
                               earth_radius_grid_m=float(R))
    return cell_area


# =============================================================================
# PHASE 3 -- MASCON CLASSIFICATION (vectorized)
# =============================================================================

def classify_mascons(mapping_ds, mask_ds, report, log):
    log.info("PHASE 3: classifying mascons as pure-land / pure-ocean / mixed (CSR mapping + CSR land mask only)")
    mascon_id_grid = mapping_ds["mascon_id"].values
    land_grid = mask_ds["LO_val"].values

    valid = np.isfinite(mascon_id_grid)
    ids_flat = mascon_id_grid[valid].astype(np.int64)
    land_flat = land_grid[valid].astype(np.uint8)

    unique_ids, inverse = np.unique(ids_flat, return_inverse=True)
    n_land = np.bincount(inverse, weights=(land_flat == 1).astype(np.float64), minlength=len(unique_ids))
    n_ocean = np.bincount(inverse, weights=(land_flat == 0).astype(np.float64), minlength=len(unique_ids))

    pure_land_mask = (n_land > 0) & (n_ocean == 0)
    pure_ocean_mask = (n_land == 0) & (n_ocean > 0)
    mixed_mask = (n_land > 0) & (n_ocean > 0)

    log.info(f"  total mascons: {len(unique_ids)}")
    log.info(f"  pure land:  {int(pure_land_mask.sum())}")
    log.info(f"  pure ocean: {int(pure_ocean_mask.sum())}")
    log.info(f"  mixed:      {int(mixed_mask.sum())}")

    # Mixed mascons EXCLUDED (cannot be physically separated with available
    # CSR information): CSR global attribute "postprocess_2" states GAD
    # ocean/atmosphere de-aliasing is "ADDED BACK TO OCEAN PIXELS ONLY" --
    # a mixed mascon's mass would blend terrestrial hydrology (land pixels)
    # with an ocean dynamic correction (ocean pixels) into one non-physical
    # scalar/field. Empirically 0 mixed mascons exist in this product.
    land_ids = unique_ids[pure_land_mask].astype(np.int32)
    ocean_ids = unique_ids[pure_ocean_mask].astype(np.int32)
    mixed_ids = unique_ids[mixed_mask].astype(np.int32)
    if len(mixed_ids) > 0:
        warn(report, f"{len(mixed_ids)} mixed mascons found and EXCLUDED from the land-HYDL "
                      f"source (cannot be physically separated into land/ocean components).",
             log, "classification")

    report["geometry"]["n_mascons_total"] = int(len(unique_ids))
    report["geometry"]["n_mascons_land"] = int(len(land_ids))
    report["geometry"]["n_mascons_ocean"] = int(len(ocean_ids))
    report["geometry"]["n_mascons_mixed"] = int(len(mixed_ids))

    return dict(land_ids=land_ids, ocean_ids=ocean_ids, mixed_ids=mixed_ids, unique_ids=unique_ids)


# =============================================================================
# PHASE 4 -- MASCON GEOMETRY + AREA-WEIGHTED AGGREGATION MATRICES (DIAGNOSTIC)
# =============================================================================

def build_aggregation_matrix(mapping_ds, cell_area, land_ids, report, log):
    """
    Sparse (n_land_mascon x n_land_cell) matrices used ONLY for the
    mascon-level DIAGNOSTIC path (geometry table, mascon LWE/mass output,
    footprint Green's function diagnostic, mascon-vs-cell-level comparison).
    The PRODUCTION HYDL never uses these matrices -- it sums directly over
    cells (Phase 7/8).
        S_area[m,i]  = area of cell i   (cells i in mascon m)
        S_count[m,i] = 1                (cells i in mascon m)
    """
    log.info("PHASE 4: building mascon geometry + sparse aggregation matrices (diagnostic path)")
    mascon_id_grid = mapping_ds["mascon_id"].values
    nlat, nlon = mascon_id_grid.shape

    flat_ids = mascon_id_grid.ravel()
    valid = np.isin(flat_ids, land_ids)
    cell_index = np.flatnonzero(valid)
    cell_mascon_id = flat_ids[valid].astype(np.int32)
    cell_area_flat = cell_area.ravel()[cell_index]

    lat_idx = cell_index // nlon
    lon_idx = cell_index % nlon

    land_ids_sorted = np.sort(land_ids)
    row_of_cell = np.searchsorted(land_ids_sorted, cell_mascon_id)
    n_mascon = len(land_ids_sorted)
    n_cell = len(cell_index)
    col_index = np.arange(n_cell)

    S_area = sparse.csr_matrix((cell_area_flat, (row_of_cell, col_index)), shape=(n_mascon, n_cell))
    S_count = sparse.csr_matrix((np.ones(n_cell), (row_of_cell, col_index)), shape=(n_mascon, n_cell))

    area_m = np.asarray(S_area.sum(axis=1)).ravel()
    n_cells_per_mascon = np.asarray(S_count.sum(axis=1)).ravel().astype(np.int32)

    log.info(f"  land mascons: {n_mascon}, land cells: {n_cell}")
    log.info(f"  mascon area range: {area_m.min()/1e6:.2f} .. {area_m.max()/1e6:.2f} km^2 (mean {area_m.mean()/1e6:.2f} km^2)")

    hard_fail(report, not (np.any(~np.isfinite(area_m)) or np.any(area_m <= 0)),
              "NaN or non-positive mascon area -- impossible geometry.", log, "grid")

    sort_order = np.argsort(row_of_cell, kind="stable")
    row_sorted = row_of_cell[sort_order]
    start_idx = np.searchsorted(row_sorted, np.arange(n_mascon), side="left")

    report["geometry"].update(
        n_land_cells=int(n_cell), mascon_area_min_m2=float(area_m.min()), mascon_area_max_m2=float(area_m.max()),
        mascon_area_mean_m2=float(area_m.mean()), mascon_area_median_m2=float(np.median(area_m)),
        n_cells_per_mascon_min=int(n_cells_per_mascon.min()), n_cells_per_mascon_max=int(n_cells_per_mascon.max()),
        n_cells_per_mascon_median=float(np.median(n_cells_per_mascon)),
        total_land_area_m2=float(area_m.sum()),
    )

    return dict(S_area=S_area, S_count=S_count, area_m=area_m, n_cells_per_mascon=n_cells_per_mascon,
                land_ids_sorted=land_ids_sorted, cell_lat_idx=lat_idx, cell_lon_idx=lon_idx,
                cell_index=cell_index, row_of_cell=row_of_cell, _cell_area_flat=cell_area_flat,
                _sort_order=sort_order, _row_sorted=row_sorted, _start_idx=start_idx)


def build_mascon_centroids(agg, lat_deg, lon_deg, log):
    """Area-weighted spherical centroid (vectorized via bincount). Used
    only for the diagnostic centroid Green's function."""
    log.info("  computing area-weighted spherical mascon centroids (diagnostic geometry, vectorized)")
    row = agg["row_of_cell"]
    w = agg["_cell_area_flat"]
    lat_c = np.deg2rad(lat_deg[agg["cell_lat_idx"]].astype(np.float64))
    lon_c = np.deg2rad(lon_deg[agg["cell_lon_idx"]].astype(np.float64))
    x, y, z = np.cos(lat_c) * np.cos(lon_c), np.cos(lat_c) * np.sin(lon_c), np.sin(lat_c)

    n_mascon = agg["S_area"].shape[0]
    xw = np.bincount(row, weights=w * x, minlength=n_mascon)
    yw = np.bincount(row, weights=w * y, minlength=n_mascon)
    zw = np.bincount(row, weights=w * z, minlength=n_mascon)
    wsum = np.bincount(row, weights=w, minlength=n_mascon)
    x_mean, y_mean, z_mean = xw / wsum, yw / wsum, zw / wsum

    lon_centroid = np.arctan2(y_mean, x_mean)
    lat_centroid = np.arctan2(z_mean, np.sqrt(x_mean ** 2 + y_mean ** 2))
    return np.rad2deg(lat_centroid), np.rad2deg(lon_centroid) % 360.0


# =============================================================================
# PHASE 5 -- CHUNKED EXTRACTION: CELL-LEVEL PRODUCTION MASS + MASCON DIAGNOSTICS
# =============================================================================

def _process_chunk_array(lwe_raw_chunk, agg, cfg):
    """
    Core per-chunk computation. Operates on a small (t_chunk, nlat, nlon)
    raw array; releases all (t_chunk, n_land_cell)-sized intermediates on
    return.

    CELL-LEVEL PRODUCTION MASS (Part 20's chosen production formulation):
        M_i(t) = rho_water * LWE_i(t)/100 * A_i      if LWE_i(t) is finite
                 NaN                                  otherwise
    A NaN here means "excluded from any later sum", NEVER "zero water" --
    it is never filled with 0 before being used as a physical mass value.
    Only at the final HYDL summation (Phase 7/8) is a NaN cell's
    contribution replaced with an additive 0 (i.e. dropped from the sum),
    which is the standard, unbiased treatment of a missing summand -- it
    is not a claim that the missing cell's water anomaly was zero.

    MASCON-LEVEL DIAGNOSTIC (Part 3 formula -- NEVER used for production):
        A_valid(m,t) = sum of areas of finite-LWE cells  = S_area @ valid_mask
        f_valid(m,t) = A_valid(m,t) / A_total(m)
        LWE_m(t)     = sum_valid(A_i LWE_i(t)) / A_valid(m,t)   (observed mean)
        M_m(t)       = rho_water * LWE_m(t)/100 * A_TOTAL(m)   <- uses A_total,
                        i.e. explicitly assumes the observed within-mascon mean
                        is representative of the unobserved fraction. This
                        assumption is confined to this diagnostic output and
                        to the mascon-vs-cell-level comparison; it is never
                        used to compute production HYDL.
        If f_valid(m,t) < VALID_AREA_FRACTION_THRESHOLD: LWE_m(t)=NaN, M_m(t)=NaN.
    """
    t = lwe_raw_chunk.shape[0]
    nlat, nlon = lwe_raw_chunk.shape[1], lwe_raw_chunk.shape[2]
    flat = lwe_raw_chunk.reshape(t, nlat * nlon)
    cells = flat[:, agg["cell_index"]]  # (t, n_cell) cm

    valid = np.isfinite(cells)
    safe_h = np.where(valid, cells, 0.0)
    cell_area_land = agg["_cell_area_flat"]
    rho = cfg["RHO_WATER"]

    # ---- cell-level production mass (NaN = excluded, never zero) ----------
    mass_cells = np.where(valid, rho * (cells / 100.0) * cell_area_land[None, :], np.nan)

    # ---- global land data completeness (production epoch gate input) ------
    valid_area_global = (valid * cell_area_land[None, :]).sum(axis=1)  # (t,)

    # ---- mascon-level diagnostic (Part 3 formula) --------------------------
    S_area, S_count, A_total = agg["S_area"], agg["S_count"], agg["area_m"]
    valid_f = valid.astype(np.float64)
    Ah = (S_area @ safe_h.T).T
    A_valid = (S_area @ valid_f.T).T
    n_valid = (S_count @ valid_f.T).T
    f_valid = A_valid / A_total[None, :]

    with np.errstate(invalid="ignore", divide="ignore"):
        lwe_m_mean = np.where(A_valid > 0, Ah / np.where(A_valid > 0, A_valid, 1.0), np.nan)
    mass_m_diag = (rho / 100.0) * lwe_m_mean * A_total[None, :]

    bad = f_valid < cfg["VALID_AREA_FRACTION_THRESHOLD"]
    lwe_m_mean = np.where(bad, np.nan, lwe_m_mean)
    mass_m_diag = np.where(bad, np.nan, mass_m_diag)

    # ---- within-mascon spatial-range diagnostic (NOT a gate) ---------------
    order, start_idx = agg["_sort_order"], agg["_start_idx"]
    valid_groups = agg["n_cells_per_mascon"] > 0
    cells_sorted = cells[:, order]
    safe_nan = np.where(np.isfinite(cells_sorted), cells_sorted, np.nan)
    max_r = np.fmax.reduceat(np.where(np.isnan(safe_nan), -np.inf, safe_nan), start_idx[valid_groups], axis=1)
    min_r = np.fmin.reduceat(np.where(np.isnan(safe_nan), np.inf, safe_nan), start_idx[valid_groups], axis=1)
    n_mascon = S_area.shape[0]
    range_cm = np.full((t, n_mascon), np.nan)
    range_cm[:, valid_groups] = max_r - min_r

    return dict(mass_cells=mass_cells, valid_area_global=valid_area_global,
                lwe_m=lwe_m_mean, mass_m=mass_m_diag, valid_area_fraction=f_valid,
                n_valid_cells=n_valid.astype(np.int32), valid_area_m2=A_valid, range_cm=range_cm)


def process_lwe_chunked(ds, agg, cfg, log):
    """
    Single chunked pass over the CSR cube (raw data read exactly once)
    that simultaneously builds:
      (a) mass_cells_full (time, n_land_cell) -- the PRODUCTION per-cell
          mass array (~375 MB for the full 257-epoch record at float32;
          this is the only large array kept resident, and it is much
          smaller than the raw (time,720,1440) cube it replaces),
      (b) mascon-level diagnostics (time, n_mascon) -- small (~26 MB),
      (c) per-epoch global land data-completeness fraction.
    """
    log.info(f"PHASE 5: chunked extraction -> cell-level production mass + mascon diagnostics "
             f"(TIME_CHUNK_SIZE={cfg['TIME_CHUNK_SIZE']})")

    ntime = ds.sizes["time"]
    n_mascon = agg["S_area"].shape[0]
    n_cell = agg["S_area"].shape[1]
    chunk = cfg["TIME_CHUNK_SIZE"]

    mass_cells_full = np.empty((ntime, n_cell), dtype=np.float32)
    lwe_m = np.empty((ntime, n_mascon), dtype=np.float64)
    mass_m = np.empty((ntime, n_mascon), dtype=np.float64)
    valid_area_fraction = np.empty((ntime, n_mascon), dtype=np.float64)
    n_valid_cells = np.empty((ntime, n_mascon), dtype=np.int32)
    valid_area_m2 = np.empty((ntime, n_mascon), dtype=np.float64)
    range_cm = np.empty((ntime, n_mascon), dtype=np.float64)
    valid_area_global = np.empty(ntime, dtype=np.float64)

    n_chunks = int(np.ceil(ntime / chunk))
    t0 = time.time()
    for c in range(n_chunks):
        s0, s1 = c * chunk, min((c + 1) * chunk, ntime)
        raw = ds["lwe_thickness"].isel(time=slice(s0, s1)).values
        part = _process_chunk_array(raw, agg, cfg)

        mass_cells_full[s0:s1] = part["mass_cells"]
        lwe_m[s0:s1] = part["lwe_m"]
        mass_m[s0:s1] = part["mass_m"]
        valid_area_fraction[s0:s1] = part["valid_area_fraction"]
        n_valid_cells[s0:s1] = part["n_valid_cells"]
        valid_area_m2[s0:s1] = part["valid_area_m2"]
        range_cm[s0:s1] = part["range_cm"]
        valid_area_global[s0:s1] = part["valid_area_global"]

        del raw, part
        log.info(f"  time chunk {c+1}/{n_chunks} done (epochs {s0}..{s1-1})")

    log.info(f"  chunked Phase 5 completed in {time.time()-t0:.1f}s "
             f"({ntime} epochs x {n_mascon} mascons x {n_cell} land cells)")
    log.info(f"  mascon-diagnostic mass range: {np.nanmin(mass_m):.3e} .. {np.nanmax(mass_m):.3e} kg")
    log.info(f"  cell-level production mass range: {np.nanmin(mass_cells_full):.3e} .. {np.nanmax(mass_cells_full):.3e} kg")

    total_land_area = float(agg["area_m"].sum())
    global_completeness = valid_area_global / total_land_area

    return dict(mass_cells_full=mass_cells_full, lwe_m=lwe_m, mass_m=mass_m,
                valid_area_fraction=valid_area_fraction, n_valid_cells=n_valid_cells,
                valid_area_m2=valid_area_m2, range_cm=range_cm,
                global_completeness=global_completeness, total_land_area_m2=total_land_area)


def regression_check_chunked_vs_reference(ds, agg, cfg, log):
    """NUMERICAL IMPLEMENTATION CHECK (not a physical validation): proves
    that splitting the time axis into chunks produces IDENTICAL cell-level
    mass and mascon-diagnostic results to processing the same epochs as a
    single block."""
    ntime = ds.sizes["time"]
    n_test = min(2 * cfg["TIME_CHUNK_SIZE"], ntime)
    if n_test < 2:
        return dict(skipped=True, reason="fewer than 2 epochs available",
                    validation_type="numerical implementation check")

    log.info(f"  regression check: chunked vs single-block on first {n_test} epochs")
    raw_subset = ds["lwe_thickness"].isel(time=slice(0, n_test)).values
    reference = _process_chunk_array(raw_subset, agg, cfg)

    parts = []
    half = cfg["TIME_CHUNK_SIZE"]
    for s0 in range(0, n_test, half):
        s1 = min(s0 + half, n_test)
        parts.append(_process_chunk_array(raw_subset[s0:s1], agg, cfg))
    chunked = {k: np.concatenate([p[k] for p in parts], axis=0) for k in ("mass_cells", "mass_m", "lwe_m")}

    max_diff_cell_mass = float(np.nanmax(np.abs(chunked["mass_cells"] - reference["mass_cells"])))
    max_diff_mascon_mass = float(np.nanmax(np.abs(chunked["mass_m"] - reference["mass_m"])))
    max_diff_lwe = float(np.nanmax(np.abs(chunked["lwe_m"] - reference["lwe_m"])))
    passed = max(max_diff_cell_mass, max_diff_mascon_mass) < 1e-3 and max_diff_lwe < 1e-9

    log.info(f"  regression check: max|cell mass diff|={max_diff_cell_mass:.3e} kg, "
             f"max|mascon mass diff|={max_diff_mascon_mass:.3e} kg, "
             f"max|LWE diff|={max_diff_lwe:.3e} cm -> {'PASS' if passed else 'FAIL'}")

    del raw_subset, reference, chunked, parts
    return dict(validation_type="numerical implementation check", n_epochs_tested=int(n_test),
                max_abs_diff_cell_mass_kg=max_diff_cell_mass, max_abs_diff_mascon_mass_kg=max_diff_mascon_mass,
                max_abs_diff_lwe_cm=max_diff_lwe, PASS=bool(passed))


def summarize_missing_data(valid_area_fraction, global_completeness, cfg, report, log):
    """MATHEMATICAL CONSISTENCY / ACCOUNTING check (not a gate on its own,
    except that individual production epochs with insufficient global land
    coverage are marked NaN -- see Phase 8)."""
    log.info("PHASE 5c: missing-data / valid-area-fraction accounting")
    n_total = valid_area_fraction.size
    n_full = int(np.sum(valid_area_fraction >= 0.999999))
    n_partial = int(np.sum((valid_area_fraction > 0) & (valid_area_fraction < 0.999999)))
    n_rejected = int(np.sum(valid_area_fraction < cfg["VALID_AREA_FRACTION_THRESHOLD"]))
    n_zero = int(np.sum(valid_area_fraction == 0))
    bad_epochs = int(np.sum(global_completeness < cfg["VALID_AREA_FRACTION_THRESHOLD"]))

    log.info(f"  mascon-diagnostic: fully valid {n_full}/{n_total}, partial {n_partial}, "
             f"rejected {n_rejected} (fully missing {n_zero})")
    log.info(f"  production: {bad_epochs}/{len(global_completeness)} epochs have global land "
             f"completeness below {cfg['VALID_AREA_FRACTION_THRESHOLD']} "
             f"(min completeness observed: {np.min(global_completeness):.6f})")

    report["missing_data"] = dict(
        validation_type="mathematical/accounting check",
        threshold=cfg["VALID_AREA_FRACTION_THRESHOLD"],
        mascon_diagnostic_total_pairs=int(n_total), mascon_diagnostic_n_fully_valid=n_full,
        mascon_diagnostic_n_partially_missing=n_partial, mascon_diagnostic_n_rejected=n_rejected,
        mascon_diagnostic_n_fully_missing=n_zero,
        production_n_epochs=int(len(global_completeness)),
        production_n_epochs_below_completeness_threshold=bad_epochs,
        production_min_global_completeness=float(np.min(global_completeness)),
        production_mean_global_completeness=float(np.mean(global_completeness)),
        policy="Missing cells are NEVER treated as zero mass/water. Mascon-diagnostic LWE/mass "
               "are NaN below the per-mascon threshold. Production HYDL simply excludes missing "
               "cells from the summation (unbiased); an entire epoch's production HYDL is only "
               "set to NaN if GLOBAL land coverage at that epoch falls below the threshold.",
    )
    if bad_epochs > 0:
        warn(report, f"{bad_epochs} epoch(s) have global land-data completeness below "
                      f"{cfg['VALID_AREA_FRACTION_THRESHOLD']} and were excluded from production HYDL.",
             log, "missing_data")


def compute_uniformity_diagnostic(range_cm, cfg, report, log):
    """
    MATHEMATICAL CONSISTENCY DIAGNOSTIC ONLY -- NOT A PRODUCTION GATE.

    Earlier revisions of this pipeline used "99% of (mascon,epoch) pairs
    within 0.01 cm" as a hard requirement that stopped production if
    violated. Per explicit correction: the production formulation
    (cell-level direct summation, Phase 7/8) makes NO uniformity
    assumption whatsoever -- it sums the actual per-cell mass values, so
    within-mascon spatial variability is irrelevant to the production
    result. This function is retained purely to report how uniform the
    field happens to be (useful context for interpreting the separate
    mascon-vs-cell-level comparison below), and it can NEVER fail the run.
    """
    log.info("PHASE 5b: within-mascon LWE spatial-range diagnostic (reporting only, not a gate)")
    tol_cm = cfg["UNIFORMITY_TOL_CM"]
    max_range = float(np.nanmax(range_cm))
    median_range = float(np.nanmedian(range_cm))
    nonuniform = int(np.nansum(range_cm > tol_cm))
    total = int(np.isfinite(range_cm).sum())
    pct_within_tol = 100.0 * (1.0 - nonuniform / total) if total else float("nan")

    log.info(f"  max within-mascon range: {max_range:.6f} cm, median: {median_range:.6f} cm")
    log.info(f"  non-uniform pairs (range > {tol_cm} cm): {nonuniform}/{total} "
             f"({100-pct_within_tol:.4f}% of pairs) -- DIAGNOSTIC ONLY, does not gate production")

    result = dict(
        validation_type="mathematical consistency diagnostic (NOT a production gate)",
        tolerance_cm=float(tol_cm), max_range_cm=max_range, median_range_cm=median_range,
        nonuniform_count=nonuniform, total_checked=total, percentage_within_tolerance=float(pct_within_tol),
        note="Production HYDL (cell-level direct summation) does not depend on this being satisfied. "
             "See mascon_vs_cell_comparison for the actual, measured impact of mascon aggregation.",
    )
    if nonuniform > 0:
        warn(report, f"{nonuniform}/{total} (mascon,epoch) pairs exceed the {tol_cm} cm uniformity "
                      f"diagnostic tolerance (informational; production is unaffected).", log, "uniformity")
    report["uniformity_diagnostic"] = result
    return result


# =============================================================================
# PHASE 6 -- FARRELL ELASTIC GREEN'S FUNCTION (strict source validation)
# =============================================================================

def load_farrell_green_function(csv_path, report, log):
    """
    Strict validation of the Farrell Table A5 CSV. `radial_1kg_m` is used
    AS SUPPLIED as the production G(theta) [m/kg] -- this is the
    SOURCE-TABLE DEFINITION. IF `radial_tab`/`theta_rad` are also present,
    an INDEPENDENT NUMERICAL CROSS-CHECK against
    `radial_tab*1e-12/(R*theta_rad)`, R=6.371e6 m, is performed and
    reported as a diagnostic (max relative error) -- this cross-check is
    NOT presented as the universal Farrell definition, only as corroborating
    evidence for the supplied column.
    """
    log.info("PHASE 6: loading + validating Farrell Table A5 radial Green's function")
    df = pd.read_csv(csv_path)
    required_cols = {"theta_deg", "radial_1kg_m"}
    hard_fail(report, required_cols.issubset(df.columns),
              f"Farrell CSV missing required columns {required_cols}; found {list(df.columns)}", log, "farrell")

    theta_deg = df["theta_deg"].values.astype(np.float64)
    G = df["radial_1kg_m"].values.astype(np.float64)

    hard_fail(report, bool(np.all(np.isfinite(theta_deg)) and np.all(np.isfinite(G))),
              "Farrell table contains NaN/Inf values -- invalid Green's function.", log, "farrell")
    hard_fail(report, bool(np.all(np.diff(theta_deg) > 0)),
              "Farrell table theta_deg is not strictly increasing / has duplicates -- invalid Green's function.",
              log, "farrell")

    cross_check_rel_err = None
    if {"radial_tab", "theta_rad"}.issubset(df.columns):
        R_love = 6.371e6
        recomputed = df["radial_tab"].values * 1e-12 / (R_love * df["theta_rad"].values)
        with np.errstate(invalid="ignore", divide="ignore"):
            rel = np.abs((recomputed - G) / np.where(G != 0, G, np.nan))
        cross_check_rel_err = float(np.nanmax(rel))
        log.info(f"  independent cross-check (radial_tab*1e-12/(R*theta) vs radial_1kg_m): "
                 f"max relative error = {cross_check_rel_err:.3e}")
        hard_fail(report, cross_check_rel_err <= 1e-2,
                  "radial_1kg_m is inconsistent with the radial_tab cross-check beyond tolerance -- "
                  "invalid Green's function.", log, "farrell")
    else:
        log.info("  radial_tab/theta_rad not both present -- skipping cross-check; using radial_1kg_m as supplied.")

    log.info(f"  Farrell table: {len(theta_deg)} points, theta in [{theta_deg.min()}, {theta_deg.max()}] deg")
    log.info(f"  G(theta) range: [{G.min():.3e}, {G.max():.3e}] m/kg")

    report["farrell"] = dict(
        validation_type="mathematical consistency check + source-table identification",
        theta_min_deg=float(theta_deg.min()), theta_max_deg=float(theta_deg.max()),
        number_of_tabulated_points=int(len(theta_deg)), G_min_m_per_kg=float(G.min()), G_max_m_per_kg=float(G.max()),
        cross_check_max_relative_error=cross_check_rel_err,
        source_table_definition="radial_1kg_m column supplied by Farrell_A5_Radial_Green_Function.csv, "
                                 "used AS-IS and UNMODIFIED as G(theta) [m/kg] for production.",
        cross_check_method="radial_tab*1e-12/(R*theta_rad), R=6.371e6 m -- diagnostic corroboration only, "
                            "NOT treated as the universal definition and NEVER substituted for radial_1kg_m.",
    )
    return theta_deg, G


def interpolate_green(psi_deg, theta_tab, G_tab, psi_stats=None):
    """PRODUCTION interpolation: linear (np.interp). NO extrapolation, NO
    clipping, NO silent substitution -- unconditionally fails if any
    required distance is outside the tabulated range (Part 7/14: this is
    always a hard failure, never softened)."""
    psi_deg = np.asarray(psi_deg)
    lo, hi = theta_tab.min(), theta_tab.max()
    pmin, pmax = float(np.nanmin(psi_deg)), float(np.nanmax(psi_deg))
    if psi_stats is not None:
        psi_stats["min"] = min(psi_stats["min"], pmin)
        psi_stats["max"] = max(psi_stats["max"], pmax)
    if pmin < lo or pmax > hi:
        bad = psi_deg[(psi_deg < lo) | (psi_deg > hi)]
        raise Fail(f"{bad.size} station-cell/mascon angular distances fall outside the Farrell "
                   f"table range [{lo}, {hi}] deg (min={pmin:.6f}, max={pmax:.6f}). No extrapolation permitted.")
    return np.interp(psi_deg, theta_tab, G_tab)


def check_interpolation_sensitivity(theta_tab, G_tab, psi_min, psi_max, log):
    """NUMERICAL SENSITIVITY DIAGNOSTIC ONLY. Compares the production
    linear interpolant against a monotone cubic (PCHIP) interpolant over
    the actually-required distance range. This NEVER changes the
    production interpolation method (linear remains authoritative) and is
    NOT presented as independent physical validation."""
    lo = max(theta_tab.min(), psi_min if np.isfinite(psi_min) else theta_tab.min())
    hi = min(theta_tab.max(), psi_max if np.isfinite(psi_max) else theta_tab.max())
    if hi <= lo:
        return dict(skipped=True, reason="degenerate required-distance range",
                    validation_type="numerical sensitivity diagnostic")

    pchip = PchipInterpolator(theta_tab, G_tab)
    test_pts = np.geomspace(max(lo, theta_tab[0]), hi, 500) if lo > 0 else np.linspace(lo, hi, 500)
    lin = np.interp(test_pts, theta_tab, G_tab)
    cub = pchip(test_pts)
    abs_diff = np.abs(lin - cub)

    # Amplitude-referenced (not per-point) so G's genuine zero-crossing
    # (~110 deg for this table) does not create a spurious blow-up.
    scale = max(np.max(np.abs(G_tab)), 1e-30)
    rel = abs_diff / scale
    max_rel_diff = float(np.nanmax(rel))

    near_min_mask = test_pts <= max(lo * 5.0, theta_tab[min(3, len(theta_tab) - 1)])
    max_rel_diff_near_theta_min = float(np.nanmax(rel[near_min_mask])) if near_min_mask.any() else float("nan")

    log.info(f"  interpolation sensitivity (linear vs PCHIP, diagnostic ONLY) over [{lo:.4g},{hi:.4g}] deg: "
             f"max diff (amplitude-referenced) = {max_rel_diff:.3e}, near required theta_min = "
             f"{max_rel_diff_near_theta_min:.3e}")

    return dict(validation_type="numerical sensitivity diagnostic (does not change production interpolation)",
                tested_range_deg=[float(lo), float(hi)], n_test_points=int(len(test_pts)),
                amplitude_reference_m_per_kg=float(scale),
                max_diff_linear_vs_pchip_amplitude_referenced=max_rel_diff,
                max_diff_near_theta_min_amplitude_referenced=max_rel_diff_near_theta_min,
                production_method="linear (np.interp) -- unchanged")


def angular_distance_deg(lat1, lon1, lat2, lon2):
    """Numerically stable haversine great-circle distance with correct
    longitude wrap-around. Station HEIGHT is intentionally NOT used here:
    the Farrell (1972) radial Green's function is tabulated purely as a
    function of angular (great-circle) distance on the reference sphere/
    ellipsoid; the supplied Farrell table gives no height-dependent term,
    so inserting ellipsoidal station height into this calculation would
    not be supported by the source formulation. Station height is instead
    preserved in station metadata/output only (Part 16)."""
    lat1, lon1, lat2, lon2 = np.deg2rad(lat1), np.deg2rad(lon1), np.deg2rad(lat2), np.deg2rad(lon2)
    dlat = lat2 - lat1
    dlon = np.arctan2(np.sin(lon2 - lon1), np.cos(lon2 - lon1))
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2.0) ** 2
    a = np.clip(a, 0.0, 1.0)
    return np.rad2deg(2.0 * np.arcsin(np.sqrt(a)))


# =============================================================================
# PHASE 7/8 -- CELL-LEVEL PRODUCTION HYDL + MASCON-DIAGNOSTIC GREEN'S FUNCTIONS
# =============================================================================

def build_centroid_green(mascon_lat, mascon_lon, stations_df, theta_tab, G_tab, psi_stats, log):
    """DIAGNOSTIC ONLY: treats mascon mass as concentrated at its centroid."""
    log.info("PHASE 7a: building CENTROID Green's function matrix (diagnostic only)")
    n_mascon, n_station = len(mascon_lat), len(stations_df)
    G_centroid = np.empty((n_mascon, n_station), dtype=np.float64)
    for j, (_, srow) in enumerate(stations_df.iterrows()):
        psi = angular_distance_deg(srow.latitude, srow.longitude % 360.0, mascon_lat, mascon_lon)
        G_centroid[:, j] = interpolate_green(psi, theta_tab, G_tab, psi_stats)
    return G_centroid


def build_cell_production_and_footprint_diagnostic(mass_cells_full, agg, cell_lat, cell_lon, stations_df,
                                                     theta_tab, G_tab, chunk_size, psi_stats, log):
    """
    PRODUCTION: direct cell-level summation
        HYDL_s(t) = sum_i M_i(t) * G(psi_{i,s})
    computed as a single matrix multiply per station chunk:
        HYDL[:, s0:s1] = mass_safe(time,cell) @ G_cells_chunk(cell,chunk_stations)

    Simultaneously builds the DIAGNOSTIC footprint-averaged Green's
    function G_footprint(mascon,station) = (S_area @ G_cells_chunk)/A_m,
    reusing the SAME G_cells_chunk (no duplicate Green's-function
    evaluation) -- this is what is compared against production HYDL to
    quantify the mascon-aggregation approximation (Part 2/12/20).

    Memory: only ONE (n_cell x chunk_stations) matrix is ever resident
    (bounded by STATION_CHUNK_SIZE), never a full (time x cell x station)
    array and never a full (cell x n_station) array for large station
    counts.
    """
    log.info("PHASE 7b/8: building station-chunked cell-level production HYDL + footprint diagnostic")
    S_area, area_m = agg["S_area"], agg["area_m"]
    n_time, n_cell = mass_cells_full.shape
    n_mascon = S_area.shape[0]
    n_station = len(stations_df)

    # NaN cell mass -> excluded (0 contribution) from the production sum;
    # this is the ONLY place a NaN is replaced with 0, and it represents
    # "this term is dropped from the sum", not "this cell has zero water".
    mass_safe = np.where(np.isfinite(mass_cells_full), mass_cells_full, 0.0).astype(np.float64)

    HYDL_production = np.empty((n_time, n_station), dtype=np.float64)
    G_footprint = np.empty((n_mascon, n_station), dtype=np.float64)

    stations = stations_df.reset_index(drop=True)
    n_chunks = int(np.ceil(n_station / chunk_size))
    t0 = time.time()
    for c in range(n_chunks):
        s0, s1 = c * chunk_size, min((c + 1) * chunk_size, n_station)
        chunk_df = stations.iloc[s0:s1]
        log.info(f"  station chunk {c+1}/{n_chunks}: stations {s0}..{s1-1} "
                 f"({n_cell} land cells x {len(chunk_df)} stations)")

        G_cells_chunk = np.empty((n_cell, len(chunk_df)), dtype=np.float64)
        for k, (_, srow) in enumerate(chunk_df.iterrows()):
            psi = angular_distance_deg(srow.latitude, srow.longitude % 360.0, cell_lat, cell_lon)
            G_cells_chunk[:, k] = interpolate_green(psi, theta_tab, G_tab, psi_stats)

        HYDL_production[:, s0:s1] = mass_safe @ G_cells_chunk               # PRODUCTION
        G_footprint[:, s0:s1] = (S_area @ G_cells_chunk) / area_m[:, None]  # diagnostic
        del G_cells_chunk

    log.info(f"  cell-level production + footprint diagnostic completed in {time.time()-t0:.1f}s")
    return HYDL_production, G_footprint


def apply_completeness_gate(HYDL_production, global_completeness, threshold, report, log):
    """Sets an epoch's production HYDL to NaN (for ALL stations) only if
    GLOBAL land-data completeness at that epoch falls below threshold --
    i.e. so little of the land surface was observed that a "land loading"
    sum would not be physically meaningful. This never invents data and
    never treats a missing cell as zero; see summarize_missing_data()."""
    bad = global_completeness < threshold
    if bad.any():
        HYDL_production = HYDL_production.copy()
        HYDL_production[bad, :] = np.nan
        log.info(f"  applied completeness gate: {int(bad.sum())} epoch(s) set to NaN in production HYDL")
    return HYDL_production


def compute_hydl_from_mass_and_green(mass_m, G_eff, log, label):
    """Diagnostic-path HYDL: HYDL_s(t) = sum_m M_m(t) * G_eff(m,s), a
    single matrix multiply. Used ONLY for the mascon-footprint and
    mascon-centroid diagnostic series, never for production."""
    log.info(f"  computing diagnostic HYDL ({label}) = mass_mascon @ G_eff")
    mass_safe = np.where(np.isfinite(mass_m), mass_m, 0.0)
    valid_mass = np.isfinite(mass_m)
    hydl = mass_safe @ G_eff
    all_nan_epoch = ~valid_mass.any(axis=1)
    if all_nan_epoch.any():
        hydl[all_nan_epoch, :] = np.nan
    return hydl


def compare_hydl_series(a, b, label):
    """Generic (time,station) comparison used for every centroid/footprint/
    cell-level sensitivity diagnostic (Part 12 items 11-12)."""
    diff = a - b
    valid = np.isfinite(a) & np.isfinite(b)
    corr = np.array([
        np.corrcoef(a[valid[:, j], j], b[valid[:, j], j])[0, 1] if valid[:, j].sum() > 2 else np.nan
        for j in range(a.shape[1])
    ])
    amp_ratio = np.nanstd(a, axis=0) / np.nanstd(b, axis=0)
    return dict(
        label=label, validation_type="numerical sensitivity diagnostic (quantifies an approximation; "
                                      "does not gate production)",
        max_abs_diff_mm=float(np.nanmax(np.abs(diff)) * 1000) if valid.any() else float("nan"),
        rms_diff_mm=float(np.sqrt(np.nanmean(diff[valid] ** 2)) * 1000) if valid.any() else float("nan"),
        correlation_per_station=corr.tolist(), amplitude_ratio_per_station=amp_ratio.tolist(),
    )


# =============================================================================
# LEGACY FILE VALIDATION -- OPTIONAL HISTORICAL DIAGNOSTIC ONLY
# =============================================================================

def validate_legacy_file(cfg, ds, mapping_ds, log):
    """OPTIONAL HISTORICAL DIAGNOSTIC ONLY. Never part of the production
    computation; the production output is identical whether this file
    exists or cfg['VALIDATE_LEGACY'] is True or False."""
    log.info(f"OPTIONAL DIAGNOSTIC: validating (never trusting) {cfg['LEGACY_MASCON_TIMESERIES']}")
    path = cfg["LEGACY_MASCON_TIMESERIES"]
    result = dict(exists=os.path.exists(path), valid=False, reason=None,
                  note="OPTIONAL HISTORICAL DIAGNOSTIC ONLY -- not used in production",
                  validation_type="plausibility/sanity check")
    if not result["exists"]:
        log.info("  legacy file not found -- nothing to invalidate.")
        return result
    try:
        legacy = xr.open_dataset(path)
        mascon_id_grid = mapping_ds["mascon_id"].values
        lwe0 = ds["lwe_thickness"].isel(time=0).values
        test_ids = [int(x) for x in legacy["mascon"].values[:5]]
        raw_vals, legacy_vals = [], []
        for tid in test_ids:
            m = mascon_id_grid == tid
            raw_vals.append(float(np.nanmean(lwe0[m])) if np.any(m) else np.nan)
            legacy_vals.append(float(legacy["LWE"].isel(time=0).sel(mascon=tid).values))
        raw_vals, legacy_vals = np.array(raw_vals), np.array(legacy_vals)
        n_unique_legacy = len(np.unique(np.round(legacy_vals, 6)))
        is_valid = n_unique_legacy > 1 and np.allclose(raw_vals, legacy_vals, atol=0.05)
        result.update(valid=bool(is_valid), n_unique_first5=int(n_unique_legacy),
                       raw_first5=raw_vals.tolist(), legacy_first5=legacy_vals.tolist())
        if not is_valid:
            result["reason"] = ("legacy LWE is constant across distinct mascon IDs and/or disagrees "
                                 "with the raw CSR product -- STALE/INVALID, confirmed NOT used.")
            log.warning(f"  LEGACY FILE INVALID: {result['reason']}")
        else:
            log.info("  legacy file passed the spot-check (still not used in production).")
        del legacy
    except Exception as e:
        result["reason"] = f"exception while validating legacy file: {e}"
        log.warning(f"  {result['reason']}")
    return result


# =============================================================================
# STATIONS
# =============================================================================

def load_stations(cfg, report, log):
    """CSV interface (station,latitude,longitude,height); 1..400+ stations
    without any change to the scientific computation."""
    path = cfg["STATIONS_CSV"]
    if os.path.exists(path):
        df = pd.read_csv(path)
        required = {"station", "latitude", "longitude", "height"}
        hard_fail(report, required.issubset(df.columns),
                  f"{path} must have columns {required}; found {list(df.columns)}", log, "stations")
        log.info(f"Loaded {len(df)} stations from {path}")
    else:
        log.warning(f"{path} not found -- falling back to a single built-in station (PDEL) "
                    f"and writing a template CSV.")
        df = pd.DataFrame([{"station": "PDEL", "latitude": 37.748, "longitude": -25.663, "height": 110.648}])
        os.makedirs(os.path.dirname(path), exist_ok=True)
        df.to_csv(path, index=False)

    lat_ok = df["latitude"].apply(lambda v: np.isfinite(v) and -90.0 <= v <= 90.0)
    lon_ok = df["longitude"].apply(np.isfinite)
    height_ok = df["height"].apply(np.isfinite)
    bad = df[~(lat_ok & lon_ok & height_ok)]
    hard_fail(report, bad.empty,
              f"{len(bad)} station(s) have invalid coordinates/height: {bad['station'].tolist()}", log, "stations")

    report["input_validation"]["n_stations"] = int(len(df))
    return df


# =============================================================================
# TIME AXIS
# =============================================================================

def resolve_time_axis(ds, report, log):
    """Resolves the CSR time axis from ITS OWN metadata (case-insensitive
    search for a 'days since <epoch>' units string) -- never a hard-coded
    epoch. Original GRACE epochs are preserved exactly; no interpolation
    of missing months. Returns (epoch_ts, time_days_raw, time_datetime),
    used identically by every output file."""
    time_attrs = {str(k).lower(): v for k, v in ds["time"].attrs.items()}
    units_str = time_attrs.get("units")
    hard_fail(report, units_str is not None,
              "GRACE time coordinate has no units/Units attribute -- cannot verify the epoch.", log, "time")

    m = re.search(r"days\s+since\s+(.+)", str(units_str), flags=re.IGNORECASE)
    hard_fail(report, m is not None,
              f"GRACE time units attribute '{units_str}' does not match 'days since <epoch>'.", log, "time")

    epoch_str = m.group(1).strip()
    epoch_ts = pd.Timestamp(epoch_str)
    if epoch_ts.tzinfo is not None:
        epoch_ts = epoch_ts.tz_convert("UTC").tz_localize(None)

    time_days_raw = ds["time"].values.astype(np.float64)
    hard_fail(report, bool(np.all(np.diff(time_days_raw) > 0)),
              "GRACE time axis is not strictly increasing / has duplicate epochs -- broken time axis.", log, "time")
    hard_fail(report, len(np.unique(time_days_raw)) == len(time_days_raw),
              "GRACE time axis has non-unique epochs -- broken time axis.", log, "time")

    time_datetime = epoch_ts + pd.to_timedelta(time_days_raw, unit="D")
    log.info(f"  time axis resolved from CSR metadata: epoch={epoch_ts}, {len(time_days_raw)} epochs, "
             f"{time_datetime[0]} .. {time_datetime[-1]} (original epochs preserved, no interpolation)")

    report["input_validation"].update(
        time_epoch=str(epoch_ts), time_units_attribute=str(units_str), n_epochs=int(len(time_days_raw)),
        time_coordinate_convention="original_time_coordinate = raw CSR 'time' values [days since time_epoch]; "
                                    "every output file uses the SAME derived datetime64 axis; no fabricated epochs.",
    )
    return epoch_ts, time_days_raw, time_datetime


# =============================================================================
# SAVE OUTPUTS
# =============================================================================

def save_outputs(cfg, out_dir, agg, centroid_lat, centroid_lon, time_dt, time_days_raw, epoch_ts,
                  lwe_m, mass_m, valid_area_fraction, n_valid_cells, valid_area_m2,
                  G_centroid, G_footprint, hydl_production, hydl_mascon_footprint, hydl_mascon_centroid,
                  stations_df, validation_report, log):
    log.info("PHASE 9: saving outputs")
    os.makedirs(out_dir, exist_ok=True)
    land_ids = agg["land_ids_sorted"]

    time_coord_attrs = dict(
        time_epoch=str(epoch_ts),
        time_coordinate_convention="datetime64 = time_epoch + time_days_since_epoch (days); "
                                    "original GRACE epochs preserved exactly, no interpolation.",
    )

    # 1. mascon geometry table -------------------------------------------------
    geom_df = pd.DataFrame({"mascon_id": land_ids, "centroid_lat": centroid_lat, "centroid_lon": centroid_lon,
                             "n_cells": agg["n_cells_per_mascon"], "area_m2": agg["area_m"]})
    geom_path = os.path.join(out_dir, "mascon_geometry.csv")
    geom_df.to_csv(geom_path, index=False)
    log.info(f"  saved {geom_path}")

    # 2. mascon LWE + mass diagnostics ------------------------------------------
    mascon_ts = xr.Dataset(
        data_vars=dict(
            LWE=(("time", "mascon"), lwe_m.astype(np.float32),
                 {"units": "cm", "long_name": "DIAGNOSTIC: valid-cell-mean mascon LWE anomaly"}),
            mass_anomaly=(("time", "mascon"), mass_m.astype(np.float32),
                          {"units": "kg", "long_name": "DIAGNOSTIC: mascon mass anomaly "
                                                         "(rho*LWE_m/100*A_total; assumes observed mean "
                                                         "represents unobserved fraction -- NOT used for "
                                                         "production HYDL)"}),
            valid_area_fraction=(("time", "mascon"), valid_area_fraction.astype(np.float32),
                                  {"units": "1", "long_name": "Fraction of mascon area with finite LWE at this epoch"}),
            number_of_valid_cells=(("time", "mascon"), n_valid_cells.astype(np.int32), {"units": "count"}),
            valid_area_m2=(("time", "mascon"), valid_area_m2.astype(np.float64), {"units": "m2"}),
            area=(("mascon",), agg["area_m"].astype(np.float64), {"units": "m2", "long_name": "Total mascon area"}),
            time_days_since_epoch=(("time",), time_days_raw, {"units": f"days since {epoch_ts}"}),
        ),
        coords=dict(time=time_dt, mascon=land_ids),
        attrs=dict(
            description="DIAGNOSTIC mascon-level LWE/mass (never used for production HYDL, which is "
                         "computed directly from 0.25-deg cells -- see station_hydl.nc).",
            rho_water_kg_m3=cfg["RHO_WATER"], valid_area_fraction_threshold=cfg["VALID_AREA_FRACTION_THRESHOLD"],
            source_file=cfg["CSR_MASCON_FILE"], **time_coord_attrs,
        ),
    )
    ts_path = os.path.join(out_dir, "mascon_lwe_mass_timeseries.nc")
    mascon_ts.to_netcdf(ts_path)
    log.info(f"  saved {ts_path}")

    # 3. Green's functions: production-consistent footprint (diagnostic) + centroid (diagnostic) --
    green_ds = xr.Dataset(
        data_vars=dict(
            G_footprint=(("mascon", "station"), G_footprint,
                         {"units": "m/kg", "long_name": "DIAGNOSTIC: footprint-averaged Green's function "
                                                          "(area-weighted mean of the same per-cell G used in "
                                                          "production; used only for the mascon-vs-cell "
                                                          "comparison, not for production HYDL)"}),
            G_centroid=(("mascon", "station"), G_centroid,
                        {"units": "m/kg", "long_name": "DIAGNOSTIC: centroid-approximation Green's function"}),
        ),
        coords=dict(mascon=land_ids, station=stations_df["station"].values),
    )
    green_path = os.path.join(out_dir, "green_function_footprint_vs_centroid.nc")
    green_ds.to_netcdf(green_path)
    log.info(f"  saved {green_path}")

    # 4. station HYDL (PRODUCTION + diagnostics) ---------------------------------
    hydl_ds = xr.Dataset(
        data_vars=dict(
            HYDL_m=(("time", "station"), hydl_production.astype(np.float64),
                    {"units": "m", "long_name": "PRODUCTION: cell-level GRACE-derived hydrological loading "
                                                  "vertical displacement, HYDL_s(t)=sum_i M_i(t)*G(psi_i,s); "
                                                  "positive = uplift"}),
            HYDL_mm=(("time", "station"), (hydl_production * 1000.0).astype(np.float64), {"units": "mm"}),
            HYDL_mascon_footprint_m=(("time", "station"), hydl_mascon_footprint.astype(np.float64),
                                     {"units": "m", "long_name": "DIAGNOSTIC ONLY: mascon-aggregated, "
                                                                   "footprint-Green's-function HYDL"}),
            HYDL_mascon_centroid_m=(("time", "station"), hydl_mascon_centroid.astype(np.float64),
                                    {"units": "m", "long_name": "DIAGNOSTIC ONLY: mascon-aggregated, "
                                                                  "centroid-Green's-function HYDL"}),
            time_days_since_epoch=(("time",), time_days_raw, {"units": f"days since {epoch_ts}"}),
        ),
        coords=dict(time=time_dt, station=stations_df["station"].values),
        attrs=dict(
            description="GRACE/GRACE-FO CSR-only station HYDL: PRODUCTION variable is HYDL_m/HYDL_mm, "
                         "computed by direct cell-level summation (no mascon-uniformity assumption). "
                         "No non-GRACE hydrology model was used anywhere in this computation.",
            sign_convention="positive = uplift, negative = subsidence (consistent with GNSS Up); "
                             "traced from LWE(+)=mass increase(+) through Farrell G(theta) which is "
                             "negative near theta=0 (subsidence under an added load) -- no sign flip applied.",
            production_variable="HYDL_m / HYDL_mm (cell-level direct summation)",
            **time_coord_attrs,
        ),
    )
    hydl_path = os.path.join(out_dir, "station_hydl.nc")
    hydl_ds.to_netcdf(hydl_path)
    log.info(f"  saved {hydl_path}")

    stations_out = os.path.join(out_dir, "stations_used.csv")
    stations_df.to_csv(stations_out, index=False)
    log.info(f"  saved {stations_out}")

    report_path = os.path.join(out_dir, "validation_report.json")
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(validation_report, f, indent=2, default=str)
    log.info(f"  saved {report_path}")

    return dict(geometry=geom_path, timeseries=ts_path, green=green_path, hydl=hydl_path,
                stations=stations_out, report=report_path)


def dump_failure_report(cfg, validation_report, error_message, log):
    """Persists whatever validation evidence was collected before a hard
    failure, with the failure explicitly recorded, so a failed run still
    leaves an auditable report (final status: FAIL)."""
    try:
        os.makedirs(cfg["OUTPUT_DIR"], exist_ok=True)
        hard_failures = validation_report.setdefault("hard_failures", [])
        if error_message not in hard_failures:
            hard_failures.append(error_message)
        validation_report["final_status"] = dict(overall="FAIL", warnings=validation_report.get("warnings", []),
                                                   hard_failures=hard_failures)
        path = os.path.join(cfg["OUTPUT_DIR"], "validation_report_FAILED.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(validation_report, f, indent=2, default=str)
        log.error(f"  partial validation report (failure recorded) saved to {path}")
    except Exception as e:
        log.error(f"  could not persist failure report: {e}")


# =============================================================================
# MAIN
# =============================================================================

def main():
    cfg = CONFIG
    log = make_logger(cfg["OUTPUT_DIR"])
    report = dict(run_timestamp=dt.datetime.now().isoformat(), run_mode=cfg.get("RUN_MODE", "FULL"),
                  config={k: v for k, v in cfg.items()}, warnings=[], hard_failures=[])
    try:
        _run_pipeline(cfg, report, log)
    except Fail as e:
        dump_failure_report(cfg, report, str(e), log)
        raise


def _run_pipeline(cfg, report, log):
    t_start = time.time()
    log.info("=" * 78)
    log.info("GRACE/GRACE-FO CSR -> station HYDL production pipeline "
             "(PRODUCTION FORMULATION: cell-level direct summation)")
    log.info("=" * 78)

    # ---- Phase 1: load + validate CSR product ------------------------------
    ds = load_and_validate_csr(cfg, report, log)
    mask_ds, mapping_ds = load_auxiliary_grids(cfg, report, log)
    validate_grids(ds, mask_ds, mapping_ds, report, log)
    epoch_ts, time_days_raw, time_dt = resolve_time_axis(ds, report, log)

    # ---- Phase 2: cell area --------------------------------------------------
    cell_area = compute_cell_area(ds["lat"].values, ds["lon"].values, cfg["EARTH_RADIUS_GRID_M"], report, log)

    # ---- Phase 3: classification ----------------------------------------------
    cls = classify_mascons(mapping_ds, mask_ds, report, log)

    # ---- Phase 4: geometry + aggregation matrices (diagnostic path) -----------
    agg = build_aggregation_matrix(mapping_ds, cell_area, cls["land_ids"], report, log)
    centroid_lat, centroid_lon = build_mascon_centroids(agg, ds["lat"].values, ds["lon"].values, log)

    # ---- Phase 5: chunked extraction -> production cell mass + diagnostics ----
    conv = process_lwe_chunked(ds, agg, cfg, log)
    summarize_missing_data(conv["valid_area_fraction"], conv["global_completeness"], cfg, report, log)
    compute_uniformity_diagnostic(conv["range_cm"], cfg, report, log)
    report["chunked_regression_check"] = regression_check_chunked_vs_reference(ds, agg, cfg, log)

    # ---- OPTIONAL historical diagnostic (never used downstream) ---------------
    if cfg["VALIDATE_LEGACY"]:
        report["legacy_file_check"] = validate_legacy_file(cfg, ds, mapping_ds, log)
    else:
        log.info("Legacy-file diagnostic disabled (VALIDATE_LEGACY=False) -- skipped entirely.")
        report["legacy_file_check"] = dict(skipped=True, reason="VALIDATE_LEGACY=False",
                                            validation_type="plausibility/sanity check")

    # ---- stations ---------------------------------------------------------------
    stations_df = load_stations(cfg, report, log)
    log.info(f"Processing {len(stations_df)} station(s): "
             f"{', '.join(stations_df['station'].tolist()[:10])}{' ...' if len(stations_df) > 10 else ''}")

    # ---- Phase 6: Farrell Green's function ---------------------------------------
    theta_tab, G_tab = load_farrell_green_function(cfg["FARRELL_CSV"], report, log)
    cell_lat = ds["lat"].values[agg["cell_lat_idx"]]
    cell_lon = ds["lon"].values[agg["cell_lon_idx"]]

    # ---- Phase 7/8: PRODUCTION cell-level HYDL + footprint/centroid diagnostics ---
    psi_stats = {"min": np.inf, "max": -np.inf}
    HYDL_production, G_footprint = build_cell_production_and_footprint_diagnostic(
        conv["mass_cells_full"], agg, cell_lat, cell_lon, stations_df, theta_tab, G_tab,
        cfg["STATION_CHUNK_SIZE"], psi_stats, log)
    G_centroid = build_centroid_green(centroid_lat, centroid_lon, stations_df, theta_tab, G_tab, psi_stats, log)

    HYDL_production = apply_completeness_gate(HYDL_production, conv["global_completeness"],
                                               cfg["VALID_AREA_FRACTION_THRESHOLD"], report, log)

    report["farrell"]["required_distance_min_deg"] = float(psi_stats["min"])
    report["farrell"]["required_distance_max_deg"] = float(psi_stats["max"])
    report["farrell"]["table_distance_min_deg"] = float(theta_tab.min())
    report["farrell"]["table_distance_max_deg"] = float(theta_tab.max())
    report["farrell"]["extrapolation_required"] = bool(psi_stats["min"] < theta_tab.min() or psi_stats["max"] > theta_tab.max())
    report["farrell"]["interpolation_sensitivity"] = check_interpolation_sensitivity(
        theta_tab, G_tab, psi_stats["min"], psi_stats["max"], log)

    # ---- diagnostic mascon-level HYDL (footprint + centroid) -------------------
    HYDL_mascon_footprint = compute_hydl_from_mass_and_green(conv["mass_m"], G_footprint, log, "mascon-footprint")
    HYDL_mascon_centroid = compute_hydl_from_mass_and_green(conv["mass_m"], G_centroid, log, "mascon-centroid")

    # ---- THE key diagnostic: quantify the mascon-aggregation approximation -----
    # against the actual PRODUCTION cell-level result (Part 2/12/20).
    cmp_footprint_vs_production = compare_hydl_series(HYDL_mascon_footprint, HYDL_production,
                                                        "mascon-footprint vs cell-level PRODUCTION")
    cmp_centroid_vs_production = compare_hydl_series(HYDL_mascon_centroid, HYDL_production,
                                                       "mascon-centroid vs cell-level PRODUCTION")
    cmp_centroid_vs_footprint = compare_hydl_series(HYDL_mascon_centroid, HYDL_mascon_footprint,
                                                      "mascon-centroid vs mascon-footprint")
    for cmp in (cmp_footprint_vs_production, cmp_centroid_vs_production, cmp_centroid_vs_footprint):
        log.info(f"  {cmp['label']}: max|diff|={cmp['max_abs_diff_mm']:.4f} mm, RMS={cmp['rms_diff_mm']:.4f} mm")
    report["mascon_vs_cell_comparison"] = dict(
        footprint_vs_production=cmp_footprint_vs_production,
        centroid_vs_production=cmp_centroid_vs_production,
        centroid_vs_footprint=cmp_centroid_vs_footprint,
        interpretation="footprint_vs_production quantifies EXACTLY what mascon aggregation would have "
                       "cost relative to the actual production (cell-level) result -- this is the "
                       "internal diagnostic requested in place of an a-priori uniformity gate.",
    )
    if cmp_footprint_vs_production["max_abs_diff_mm"] > 5.0:
        warn(report, f"mascon-footprint approximation differs from cell-level production by up to "
                      f"{cmp_footprint_vs_production['max_abs_diff_mm']:.2f} mm at some station/epoch "
                      f"(informational; production output is unaffected, as it does not use this "
                      f"approximation).", log, "mascon_vs_cell")

    # ---- matrix reconstruction check (NOT physical validation) ------------------
    mass_safe_check = np.where(np.isfinite(conv["mass_cells_full"]), conv["mass_cells_full"], 0.0)
    # cheap partial re-check on a station subset to avoid recomputing the full G_cells matrix
    n_check_stations = min(5, HYDL_production.shape[1])
    reconstruction_diffs = []
    for j in range(n_check_stations):
        srow = stations_df.iloc[j]
        psi_chk = angular_distance_deg(srow.latitude, srow.longitude % 360.0, cell_lat, cell_lon)
        g_chk = interpolate_green(psi_chk, theta_tab, G_tab)
        recon = mass_safe_check @ g_chk
        reconstruction_diffs.append(float(np.nanmax(np.abs(recon - HYDL_production[:, j]))))
    max_abs_err = float(np.max(reconstruction_diffs)) if reconstruction_diffs else 0.0
    report["matrix_reconstruction_check"] = dict(
        description="NUMERICAL IMPLEMENTATION CONSISTENCY CHECK ONLY (not an independent physical "
                    "validation): re-evaluates HYDL for a subset of stations via an independently "
                    "constructed Green's-function vector and compares to the stored production result.",
        n_stations_checked=n_check_stations, max_abs_error_m=max_abs_err, PASS=bool(max_abs_err < 1e-6),
    )
    log.info(f"  matrix_reconstruction_check (implementation consistency only, {n_check_stations} stations): "
             f"max abs error = {max_abs_err:.3e} m")

    # ---- gross-magnitude plausibility check + full HYDL statistics --------------
    finite = np.isfinite(HYDL_production)
    finite_fraction = float(finite.mean())
    vals = HYDL_production[finite]
    hydl_stats = dict(
        n_stations=int(HYDL_production.shape[1]), n_epochs=int(HYDL_production.shape[0]),
        finite_fraction=finite_fraction,
        mean_mm=float(np.mean(vals) * 1000) if vals.size else float("nan"),
        std_mm=float(np.std(vals) * 1000) if vals.size else float("nan"),
        min_mm=float(np.min(vals) * 1000) if vals.size else float("nan"),
        max_mm=float(np.max(vals) * 1000) if vals.size else float("nan"),
        p01_mm=float(np.percentile(vals, 1) * 1000) if vals.size else float("nan"),
        p99_mm=float(np.percentile(vals, 99) * 1000) if vals.size else float("nan"),
    )
    has_inf = bool(np.any(np.isinf(HYDL_production)))
    is_constant = bool(vals.size > 0 and np.std(vals) == 0)
    is_all_zero = bool(vals.size > 0 and np.allclose(vals, 0.0))
    gross_threshold = cfg["GROSS_MAGNITUDE_THRESHOLD_MM"]
    within_gross_magnitude = bool(vals.size == 0 or np.max(np.abs(vals)) * 1000 < gross_threshold)

    hard_fail(report, not has_inf, "HYDL output contains Inf values -- NaN/Inf structural failure.", log, "numerical")
    hard_fail(report, finite_fraction > 0.0, "HYDL output is entirely non-finite -- NaN/Inf structural failure.",
              log, "numerical")

    report["hydl_stats"] = hydl_stats
    report["gross_magnitude_sanity_check"] = dict(
        validation_type="plausibility/sanity check (NOT a physical validation)",
        threshold_mm=gross_threshold, has_inf=has_inf, is_constant=is_constant, is_all_zero=is_all_zero,
        within_threshold=within_gross_magnitude,
    )
    if not within_gross_magnitude:
        warn(report, f"max|HYDL|={hydl_stats['max_mm']:.2f} mm exceeds the {gross_threshold} mm gross-"
                      f"magnitude plausibility threshold -- inspect station coordinates / Green's-function scale.",
             log, "numerical")
    if is_constant:
        warn(report, "HYDL output is constant across all valid samples (suspicious).", log, "numerical")
    if is_all_zero:
        warn(report, "HYDL output is all-zero (suspicious).", log, "numerical")
    log.info(f"  gross-magnitude plausibility check: max|HYDL|={hydl_stats['max_mm']:.2f} mm "
             f"(finite_fraction={finite_fraction:.4f}), within_threshold={within_gross_magnitude}")

    # ---- save --------------------------------------------------------------------------
    save_outputs(cfg, cfg["OUTPUT_DIR"], agg, centroid_lat, centroid_lon, time_dt, time_days_raw, epoch_ts,
                 conv["lwe_m"], conv["mass_m"], conv["valid_area_fraction"], conv["n_valid_cells"],
                 conv["valid_area_m2"], G_centroid, G_footprint, HYDL_production, HYDL_mascon_footprint,
                 HYDL_mascon_centroid, stations_df, report, log)

    if cfg["SAVE_CONTRIBUTION_CUBE"]:
        log.info("Saving optional (time x mascon x station) DIAGNOSTIC contribution cube "
                 "(mascon-footprint basis; a cell-level cube would be infeasible in size)...")
        contrib = conv["mass_m"][:, :, None] * G_footprint[None, :, :]
        contrib_ds = xr.Dataset(
            data_vars=dict(contribution=(("time", "mascon", "station"), contrib.astype(np.float32)),
                            time_days_since_epoch=(("time",), time_days_raw, {"units": f"days since {epoch_ts}"})),
            coords=dict(time=time_dt, mascon=agg["land_ids_sorted"], station=stations_df["station"].values),
            attrs=dict(time_epoch=str(epoch_ts),
                       description="DIAGNOSTIC ONLY (mascon-footprint basis), not the production pathway."),
        )
        contrib_path = os.path.join(cfg["OUTPUT_DIR"], "contribution_cube.nc")
        contrib_ds.to_netcdf(contrib_path)
        log.info(f"  saved {contrib_path}")
        del contrib, contrib_ds

    # ---- FINAL STATUS: PASS / PASS_WITH_WARNINGS / FAIL (Part 14) ----------------
    # Reaching this point means no hard_fail() call raised -- hard_failures is empty
    # by construction (any hard failure would have already propagated as Fail and
    # been handled by dump_failure_report before this line is reached).
    n_warnings = len(report.get("warnings", []))
    overall = "PASS" if n_warnings == 0 else "PASS_WITH_WARNINGS"
    report["final_status"] = dict(overall=overall, warnings=report.get("warnings", []),
                                   hard_failures=report.get("hard_failures", []))
    report_path = os.path.join(cfg["OUTPUT_DIR"], "validation_report.json")
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, default=str)

    log.info("=" * 78)
    log.info(f"DONE in {time.time()-t_start:.1f}s. Outputs in {cfg['OUTPUT_DIR']}. "
             f"FINAL STATUS: {overall} ({n_warnings} warning(s))")
    log.info("=" * 78)


if __name__ == "__main__":
    try:
        main()
    except Fail as e:
        logging.getLogger("GRACE_HYDL").error(f"PIPELINE FAILED: {e}")
        sys.exit(1)
