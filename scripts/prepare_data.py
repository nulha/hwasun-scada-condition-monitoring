"""Data preparation: merge of the public SCADA record with the day-ahead forecasts, rolling folds and rule-based labels.

Usage:
    python scripts/prepare_data.py --scada <SCADA csv> --gfs <GFS csv> --ldaps <LDAPS csv> --ldaps-neighbors <LDAPS neighbor csv> \\
                                   [--out work]

Inputs (not part of this repository; see README.md, section "Data"):
    SCADA csv            hourly file of the Public Data Portal (dataset 15159036), read as published (encoding cp949)
    GFS csv              forecasts at the grid point of the farm: run_utc, lead_h, valid_kst and the variables in GFS_AVG_COLUMNS
    LDAPS csv            forecasts at the grid cell of the farm: run_utc, lead_h, valid_kst and the variables in LDAPS_VALUE_COLUMNS
    LDAPS neighbor csv   the same variables for the four neighboring cells, with a column grid_direction (east, west, south, north)

Outputs in <out>:
    raw_scada.pkl                the SCADA record as read (all years; the labeling rules use the history from 2015 on)
    merged.pkl                   one row per turbine and hour of the analysis period (April 2021 to December 2025) with the
                                 forecast-based variables used in the paper (air density, context vector, temperatures)
    slim.pkl                     the rows of merged.pkl assigned to the ten rolling folds (24 months of training, 3 of validation,
                                 3 of testing, step 3 months) with split, final_label and is_normal; this file is the input of
                                 all training and evaluation scripts
    label_rules/fold_XX/cleaning_rules_train_history.json
                                 the thresholds of the labeling rules, fitted for every fold on the SCADA history up to the end of
                                 the training window (Appendix A, Table A1 of the paper)
    label_rules/fold_XX/cleaning_counts.csv   label counts by split and turbine

Labels (Table A1): CUTIN_ANOMALY = Type 1, CURTAILMENT = Type 2, ABNORMAL_DATA = Type 3 (scattered outliers), NORMAL.

The functions between the two marker lines below are the data-preparation part of the pipeline of the companion study on
day-ahead forecasting (Jeong et al., manuscript under review; reference [25] of the paper). They are reproduced here without the
forecasting models so that the analysis set and the labels of this study can be rebuilt; comments and messages were translated.
"""
from __future__ import annotations

import argparse
import json
import math
from copy import deepcopy
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

# ====================================================================================== data preparation (shared with [25])
R_D = 287.05

G0 = 9.80665

DEFAULT_TURBINE_META = {
    i: {
        "rated_power_kw": 2000.0,
        "rotor_diameter_m": 93.0,
        "hub_height_m": 80.0,
        "cut_in_ms": 3.0,
        "cut_out_ms": 25.0,
    }
    for i in range(1, 9)
}

GFS_AVG_COLUMNS = [
    "u10_ms", "v10_ms",
    "u50_ms", "v50_ms",
    "u80_ms", "v80_ms",
    "u100_ms", "v100_ms",
    "temperature_2m_k", "temperature_80m_k", "temperature_100m_k",
    "relative_humidity_2m_pct", "surface_pressure_pa", "pressure_msl_pa",
    "pbl_height_m", "sfc_heat_flux_wm2", "latent_heat_flux_wm2",
    "u_momentum_flux_nm2", "v_momentum_flux_nm2",
]

_MLP1_BASE_FEATURES = [
    # GFS main branch
    "v_hub_gfs_ms",
    "wind_dir_sin",
    "wind_dir_cos",
    "shear_alpha",
    "delta_t_stability_k",

    # LDAPS auxiliary branch
    "ldaps_u10_ms",
    "ldaps_v10_ms",
    "ldaps_ws10_ms",
    "ldaps_u50_min_ms",
    "ldaps_v50_min_ms",
    "ldaps_ws50_min_ms",
    "ldaps_dir10_sin",
    "ldaps_dir10_cos",
    "ldaps_shear_10_50",
    "ldaps_temperature_2m_k",
    "ldaps_relative_humidity_2m_pct",
    "ldaps_surface_pressure_pa",
    "ldaps_air_density_surface_kgm3",
    "ldaps_hold_last_flag",

    # GFS-LDAPS disagreement
    "gfs_ldaps_u10_diff_ms",
    "gfs_ldaps_v10_diff_ms",
    "gfs_ldaps_ws10_diff_ms",
    "gfs_ldaps_temp2_diff_k",
    "gfs_ldaps_surface_pressure_diff_pa",

    # time / lead
    "hour_sin",
    "hour_cos",
    "doy_sin",
    "doy_cos",
    "lead_norm",
]

LDAPS_ALPHA_MIN, LDAPS_ALPHA_MAX, LDAPS_ALPHA_DEFAULT = -0.1, 0.6, 1.0 / 7.0

WINDOW_BASES = ["v_hub_gfs_ms", "v_hub_ldaps_ms"]

NEIGHBOR_DIRECTIONS = ("east", "west", "south", "north")

NEIGHBOR_FEATURES = [f"neighbor_{direction}_{field}" for direction in NEIGHBOR_DIRECTIONS
                     for field in ("u50_ms", "v50_ms", "ws50_ms", "temperature_2m_k")]

USE_LDAPS_NEIGHBORS = [False]

_WINDOW_H = [3]

MLP1_FEATURES: List[str] = []

def window_feature_names(h: int) -> List[str]:
    names = []
    for base in WINDOW_BASES:
        for k in range(1, h + 1):
            names += [f"{base}_m{k}", f"{base}_p{k}"]
        if h > 0:
            names += [f"{base}_win_mean", f"{base}_win_std", f"{base}_win_max"]
    return names


def configure_features(time_window_h: int) -> None:
    """List of forecast features (updated in place, so that other functions see the same object)."""
    _WINDOW_H[0] = int(time_window_h)
    MLP1_FEATURES[:] = (_MLP1_BASE_FEATURES + ["v_hub_ldaps_ms", "ldaps_alpha_hub"]
                        + (NEIGHBOR_FEATURES if USE_LDAPS_NEIGHBORS[0] else [])
                        + window_feature_names(_WINDOW_H[0]))
    forbidden = ("temperature", "temp", "pressure", "density", "humidity", "delta_t")
    MLP1_FEATURES[:] = [f for f in MLP1_FEATURES if not any(k in f.lower() for k in forbidden)]


def month_start(x: pd.Timestamp) -> pd.Timestamp:
    return pd.Timestamp(x.year, x.month, 1)


def load_turbine_metadata(path: Optional[Path]) -> Dict[int, Dict[str, float]]:
    meta = deepcopy(DEFAULT_TURBINE_META)
    if path is None:
        return meta
    df = pd.read_csv(path, encoding="utf-8-sig")
    required = {
        "turbine_id", "rated_power_kw", "rotor_diameter_m",
        "hub_height_m", "cut_in_ms", "cut_out_ms",
    }
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"metadata CSV: required columns missing: {sorted(missing)}")
    for _, r in df.iterrows():
        tid = int(r["turbine_id"])
        meta[tid] = {k: float(r[k]) for k in required if k != "turbine_id"}
    return meta


def _read_gfs_columns(path: Path) -> pd.DataFrame:
    header = pd.read_csv(path, nrows=0, encoding="utf-8-sig").columns.tolist()
    required = [
        "run_utc", "lead_h", "valid_kst",
        "u10_ms", "v10_ms", "u80_ms", "v80_ms", "u100_ms", "v100_ms",
        "temperature_2m_k", "temperature_80m_k",
        "relative_humidity_2m_pct", "surface_pressure_pa",
    ]
    missing = [c for c in required if c not in header]
    if missing:
        raise ValueError(
            "GFS CSV: required columns missing: " + ", ".join(missing)
        )
    use = [c for c in ["turbine_id", "status", "errors"] + required + GFS_AVG_COLUMNS +
           ["temperature_100m_k", "orography_m", "land_mask"] if c in header]
    # remove duplicates, keep the order
    use = list(dict.fromkeys(use))
    return pd.read_csv(path, usecols=use, encoding="utf-8-sig")


def load_gfs_interval_data(path: Path) -> pd.DataFrame:
    print(f"[1/5] GFS: loading, hourly interval means: {path}", flush=True)
    raw = _read_gfs_columns(path)
    if "status" in raw.columns:
        raw = raw[raw["status"].astype(str).str.lower().isin(["ok", "boundary", "interpolated"])].copy()

    raw["run_utc"] = pd.to_datetime(raw["run_utc"], errors="coerce", utc=True).dt.tz_convert(None)
    raw["valid_kst"] = pd.to_datetime(raw["valid_kst"], errors="coerce")
    raw["lead_h"] = pd.to_numeric(raw["lead_h"], errors="coerce")
    raw = raw.dropna(subset=["run_utc", "valid_kst", "lead_h"]).copy()
    raw["lead_h"] = raw["lead_h"].astype(int)

    # the download may have copied the same grid-point values to the eight turbine ids,
    # so rows are collapsed per run and lead; the median is safe for identical duplicates.
    numeric_cols = [c for c in GFS_AVG_COLUMNS + ["orography_m", "land_mask"] if c in raw.columns]
    agg = {c: "median" for c in numeric_cols}
    agg["valid_kst"] = "first"
    collapsed = raw.groupby(["run_utc", "lead_h"], as_index=False).agg(agg)

    # lead k and lead k-1 of the same run give the mean over [t-1, t]
    prev = collapsed.copy()
    prev["lead_h"] = prev["lead_h"] + 1
    prev = prev.rename(columns={c: f"{c}__prev" for c in numeric_cols})
    prev = prev.drop(columns=["valid_kst"], errors="ignore")

    cur = collapsed.merge(prev, on=["run_utc", "lead_h"], how="left", validate="one_to_one")
    out = cur[["run_utc", "lead_h", "valid_kst"]].copy()
    for c in numeric_cols:
        p = f"{c}__prev"
        if p in cur.columns:
            out[c] = (pd.to_numeric(cur[c], errors="coerce") + pd.to_numeric(cur[p], errors="coerce")) / 2.0
        else:
            out[c] = pd.to_numeric(cur[c], errors="coerce")

    # the interval ends 01:00 to 24:00 of day D are the leads f16 to f39; f15 is the start of the first interval.
    out = out[out["lead_h"].between(16, 39)].copy()
    out = out.dropna(subset=["u10_ms", "v10_ms", "u80_ms", "v80_ms", "u100_ms", "v100_ms"])

    leads = sorted(collapsed["lead_h"].unique().tolist())
    if 39 not in leads:
        print("[warning] GFS lead f39 is missing: the interval ending at 24:00 may be absent. Leads f15 to f39 are needed.", flush=True)
    if 15 not in leads:
        print("[warning] GFS lead f15 is missing: the start of the interval ending at 01:00 is absent.", flush=True)

    print(f"      GFS interval rows={len(out):,} | lead={out['lead_h'].min() if len(out) else '-'}~{out['lead_h'].max() if len(out) else '-'}", flush=True)
    return out


LDAPS_VALUE_COLUMNS = [
    "u10_ms", "v10_ms",
    "u50_min_ms", "v50_min_ms",
    "temperature_2m_k", "relative_humidity_2m_pct", "surface_pressure_pa",
]

def _read_ldaps_columns(path: Path) -> pd.DataFrame:
    header = pd.read_csv(path, nrows=0, encoding="utf-8-sig").columns.tolist()
    required = ["run_utc", "lead_h", "valid_kst"] + LDAPS_VALUE_COLUMNS
    missing = [c for c in required if c not in header]
    if missing:
        raise ValueError("LDAPS CSV: required columns missing: " + ", ".join(missing))
    use = [c for c in ["turbine_id", "status", "errors"] + required if c in header]
    return pd.read_csv(path, usecols=list(dict.fromkeys(use)), encoding="utf-8-sig")


def load_ldaps_interval_data(path: Path, raw_override: Optional[pd.DataFrame] = None) -> pd.DataFrame:
    """Convert the LDAPS run of 00 UTC on day D-1 to interval-end features, as for GFS."""
    print(f"[2/5] LDAPS: loading, hourly interval means: {path}", flush=True)
    raw = _read_ldaps_columns(path) if raw_override is None else raw_override.copy()
    if "status" in raw.columns:
        good = {"ok", "boundary", "interpolated", "partial_interpolated"}
        raw = raw[raw["status"].astype(str).str.lower().isin(good)].copy()

    raw["run_utc"] = pd.to_datetime(raw["run_utc"], errors="coerce", utc=True).dt.tz_convert(None)
    raw["valid_kst"] = pd.to_datetime(raw["valid_kst"], errors="coerce")
    raw["lead_h"] = pd.to_numeric(raw["lead_h"], errors="coerce")
    for c in LDAPS_VALUE_COLUMNS:
        raw[c] = pd.to_numeric(raw[c], errors="coerce")
    raw = raw.dropna(subset=["run_utc", "valid_kst", "lead_h"] + LDAPS_VALUE_COLUMNS).copy()
    raw["lead_h"] = raw["lead_h"].astype(int)

    agg = {c: "median" for c in LDAPS_VALUE_COLUMNS}
    agg["valid_kst"] = "first"
    collapsed = raw.groupby(["run_utc", "lead_h"], as_index=False).agg(agg)

    prev = collapsed.copy()
    prev["lead_h"] = prev["lead_h"] + 1
    prev = prev.rename(columns={c: f"{c}__prev" for c in LDAPS_VALUE_COLUMNS})
    prev = prev.drop(columns=["valid_kst"], errors="ignore")

    cur = collapsed.merge(prev, on=["run_utc", "lead_h"], how="left", validate="one_to_one")
    rows = []

    normal = cur[cur["lead_h"].between(16, 39)].copy()
    if len(normal):
        out = normal[["run_utc", "lead_h", "valid_kst"]].copy()
        for c in LDAPS_VALUE_COLUMNS:
            out[c] = (
                pd.to_numeric(normal[c], errors="coerce")
                + pd.to_numeric(normal[f"{c}__prev"], errors="coerce")
            ) / 2.0
        out["ldaps_hold_last_flag"] = 0.0
        rows.append(out)

    # without f39, f38 of the same run is held; the run of the next day is never used.
    has39 = set(collapsed.loc[collapsed["lead_h"] == 39, "run_utc"].tolist())
    f38 = collapsed[collapsed["lead_h"] == 38].copy()
    f38 = f38[~f38["run_utc"].isin(has39)].copy()
    if len(f38):
        hold = f38[["run_utc"] + LDAPS_VALUE_COLUMNS].copy()
        hold["lead_h"] = 39
        hold["valid_kst"] = hold["run_utc"] + pd.Timedelta(hours=48)
        hold["ldaps_hold_last_flag"] = 1.0
        rows.append(
            hold[["run_utc", "lead_h", "valid_kst"] + LDAPS_VALUE_COLUMNS + ["ldaps_hold_last_flag"]]
        )
        print(
            f"      [LDAPS] {len(f38):,} runs without f39: f38 held for the last interval",
            flush=True,
        )

    if not rows:
        raise ValueError("LDAPS: no interval features could be built.")

    out = pd.concat(rows, ignore_index=True)
    out = out.dropna(subset=LDAPS_VALUE_COLUMNS).copy()
    out = out.sort_values(["run_utc", "lead_h"]).drop_duplicates(["run_utc", "lead_h"], keep="first")
    out = out.rename(columns={c: f"ldaps_{c}" for c in LDAPS_VALUE_COLUMNS})

    print(
        f"      LDAPS interval rows={len(out):,} | "
        f"lead={out['lead_h'].min() if len(out) else '-'}~{out['lead_h'].max() if len(out) else '-'}",
        flush=True,
    )
    return out


def load_ldaps_neighbors(path: Path) -> pd.DataFrame:
    """Process the four neighboring LDAPS grid cells independently and join them on (run_utc, lead_h).

    Only f15 to f38 of the same D-1 run as the central cell are used; f39 is f38 of the same run held,
    so no forecast issued later is used.
    """
    print(f"[LDAPS neighbors] loading east, west, south, north: {path}", flush=True)
    header = pd.read_csv(path, nrows=0, encoding="utf-8-sig").columns.tolist()
    if "grid_direction" not in header:
        raise ValueError("neighbor CSV: column grid_direction is missing.")
    required = ["grid_direction", "run_utc", "lead_h", "valid_kst"] + LDAPS_VALUE_COLUMNS
    missing = [c for c in required if c not in header]
    if missing:
        raise ValueError(f"neighbor CSV: required columns missing: {missing}")
    cols = required + [x for x in ("status",) if x in header]
    raw = pd.read_csv(path, usecols=cols, encoding="utf-8-sig")
    directions = set(raw["grid_direction"].dropna().str.lower().unique())
    if set(NEIGHBOR_DIRECTIONS) - directions:
        raise ValueError(f"neighbor CSV: directions missing: {sorted(set(NEIGHBOR_DIRECTIONS)-directions)}")
    merged = None
    for direction in NEIGHBOR_DIRECTIONS:
        one = raw.loc[raw["grid_direction"].str.lower().eq(direction)].drop(columns="grid_direction")
        feat = load_ldaps_interval_data(path, raw_override=one)
        feat = feat[["run_utc", "lead_h", "ldaps_u50_min_ms", "ldaps_v50_min_ms",
                     "ldaps_temperature_2m_k"]].copy()
        feat = feat.rename(columns={
            "ldaps_u50_min_ms": f"neighbor_{direction}_u50_ms",
            "ldaps_v50_min_ms": f"neighbor_{direction}_v50_ms",
            "ldaps_temperature_2m_k": f"neighbor_{direction}_temperature_2m_k",
        })
        feat[f"neighbor_{direction}_ws50_ms"] = np.hypot(
            feat[f"neighbor_{direction}_u50_ms"],feat[f"neighbor_{direction}_v50_ms"])
        merged = feat if merged is None else merged.merge(feat, on=["run_utc", "lead_h"], how="outer", validate="one_to_one")
    print(f"      neighbors: {len(merged):,} forecast times, {len(NEIGHBOR_FEATURES)} features", flush=True)
    return merged


def add_ldaps_aux_features(d: pd.DataFrame) -> pd.DataFrame:
    out = d.copy()

    lu10 = out["ldaps_u10_ms"].to_numpy(float)
    lv10 = out["ldaps_v10_ms"].to_numpy(float)
    lu50 = out["ldaps_u50_min_ms"].to_numpy(float)
    lv50 = out["ldaps_v50_min_ms"].to_numpy(float)
    lws10 = np.hypot(lu10, lv10)
    lws50 = np.hypot(lu50, lv50)

    out["ldaps_ws10_ms"] = lws10
    out["ldaps_ws50_min_ms"] = lws50
    out["ldaps_dir10_cos"] = lu10 / np.maximum(lws10, 0.05)
    out["ldaps_dir10_sin"] = lv10 / np.maximum(lws10, 0.05)
    out["ldaps_shear_10_50"] = np.clip(
        np.log(np.maximum(lws50, 0.1) / np.maximum(lws10, 0.1)) / math.log(50.0 / 10.0),
        -3.0, 3.0,
    )
    out["ldaps_air_density_surface_kgm3"] = (
        out["ldaps_surface_pressure_pa"].to_numpy(float)
        / (R_D * np.maximum(out["ldaps_temperature_2m_k"].to_numpy(float), 180.0))
    )

    gu10 = out["u10_ms"].to_numpy(float)
    gv10 = out["v10_ms"].to_numpy(float)
    gws10 = np.hypot(gu10, gv10)

    out["gfs_ldaps_u10_diff_ms"] = gu10 - lu10
    out["gfs_ldaps_v10_diff_ms"] = gv10 - lv10
    out["gfs_ldaps_ws10_diff_ms"] = gws10 - lws10
    out["gfs_ldaps_temp2_diff_k"] = (
        out["temperature_2m_k"].to_numpy(float)
        - out["ldaps_temperature_2m_k"].to_numpy(float)
    )
    out["gfs_ldaps_surface_pressure_diff_pa"] = (
        out["surface_pressure_pa"].to_numpy(float)
        - out["ldaps_surface_pressure_pa"].to_numpy(float)
    )
    return out


def _log_interp(z: float, z1: float, x1: np.ndarray, z2: float, x2: np.ndarray) -> np.ndarray:
    if abs(z2 - z1) < 1e-12:
        return x1.copy()
    w = (math.log(z) - math.log(z1)) / (math.log(z2) - math.log(z1))
    return x1 * (1.0 - w) + x2 * w


def _linear_interp(z: float, z1: float, x1: np.ndarray, z2: float, x2: np.ndarray) -> np.ndarray:
    if abs(z2 - z1) < 1e-12:
        return x1.copy()
    w = (z - z1) / (z2 - z1)
    return x1 * (1.0 - w) + x2 * w


def add_turbine_gfs_features(base: pd.DataFrame, turbine_id: int, meta: Dict[int, Dict[str, float]]) -> pd.DataFrame:
    """Convert the rows of the GFS grid point to hub-height features of one turbine."""
    d = base.copy()
    m = meta[turbine_id]
    zh = float(m["hub_height_m"])

    wind_levels = []
    for z in [10, 50, 80, 100]:
        u, v = f"u{z}_ms", f"v{z}_ms"
        if u in d.columns and v in d.columns:
            wind_levels.append((z, d[u].to_numpy(float), d[v].to_numpy(float)))
    if len(wind_levels) < 2:
        raise ValueError("at least two wind levels are needed for the interpolation to hub height.")
    wind_levels.sort(key=lambda x: x[0])

    exact = [x for x in wind_levels if abs(x[0] - zh) < 1e-9]
    vertical_ood = False
    if exact:
        u_h, v_h = exact[0][1], exact[0][2]
    else:
        lows = [x for x in wind_levels if x[0] < zh]
        highs = [x for x in wind_levels if x[0] > zh]
        if not lows or not highs:
            # no power-law extrapolation: the two nearest levels are used and the row is flagged.
            vertical_ood = True
            if zh < wind_levels[0][0]:
                a, b = wind_levels[0], wind_levels[1]
            else:
                a, b = wind_levels[-2], wind_levels[-1]
        else:
            a, b = lows[-1], highs[0]
        u_h = _log_interp(zh, a[0], a[1], b[0], b[1])
        v_h = _log_interp(zh, a[0], a[2], b[0], b[2])

    # hub temperature: linear interpolation between 2, 80 and 100 m; with a hub height of 80 m, T80 as it is.
    temp_levels = []
    for z in [2, 80, 100]:
        c = f"temperature_{z}m_k"
        if c in d.columns:
            temp_levels.append((z, d[c].to_numpy(float)))
    temp_levels.sort(key=lambda x: x[0])
    exact_t = [x for x in temp_levels if abs(x[0] - zh) < 1e-9]
    if exact_t:
        t_h = exact_t[0][1]
    else:
        lows = [x for x in temp_levels if x[0] < zh]
        highs = [x for x in temp_levels if x[0] > zh]
        if lows and highs:
            a, b = lows[-1], highs[0]
        elif len(temp_levels) >= 2:
            a, b = temp_levels[-2], temp_levels[-1]
        else:
            t_h = d["temperature_2m_k"].to_numpy(float)
            a = b = None
        if a is not None:
            t_h = _linear_interp(zh, a[0], a[1], b[0], b[1])

    v_hub = np.hypot(u_h, v_h)
    # direction for the model: sine and cosine of the vector orientation (no discontinuity of the angle).
    dir_cos = u_h / np.maximum(v_hub, 0.05)
    dir_sin = v_h / np.maximum(v_hub, 0.05)

    ws80 = np.hypot(d["u80_ms"].to_numpy(float), d["v80_ms"].to_numpy(float))
    ws100 = np.hypot(d["u100_ms"].to_numpy(float), d["v100_ms"].to_numpy(float))
    shear_alpha = np.log(np.maximum(ws100, 0.1) / np.maximum(ws80, 0.1)) / math.log(100.0 / 80.0)

    if "temperature_80m_k" in d.columns:
        delta_t = d["temperature_80m_k"].to_numpy(float) - d["temperature_2m_k"].to_numpy(float)
    else:
        delta_t = t_h - d["temperature_2m_k"].to_numpy(float)

    p_surface = d["surface_pressure_pa"].to_numpy(float)
    # hydrostatic reduction from the surface to the hub (hub height above ground level)
    p_hub = p_surface * np.exp(-G0 * zh / (R_D * np.maximum(t_h, 180.0)))
    rho = p_hub / (R_D * np.maximum(t_h, 180.0))

    dt = pd.to_datetime(d["valid_kst"])
    hour = dt.dt.hour.to_numpy(float)
    doy = dt.dt.dayofyear.to_numpy(float)

    d["turbine_id"] = turbine_id
    d["v_hub_gfs_ms"] = v_hub
    d["u_hub_gfs_ms"] = u_h
    d["v_component_hub_gfs_ms"] = v_h
    d["wind_dir_sin"] = dir_sin
    d["wind_dir_cos"] = dir_cos
    d["shear_alpha"] = np.clip(shear_alpha, -3.0, 3.0)  # guards against numerical blow-up only
    d["delta_t_stability_k"] = delta_t
    d["temperature_hub_k"] = t_h
    d["pressure_hub_pa"] = p_hub
    d["air_density_kgm3"] = rho
    d["hour_sin"] = np.sin(2 * np.pi * hour / 24.0)
    d["hour_cos"] = np.cos(2 * np.pi * hour / 24.0)
    d["doy_sin"] = np.sin(2 * np.pi * (doy - 1.0) / 365.25)
    d["doy_cos"] = np.cos(2 * np.pi * (doy - 1.0) / 365.25)
    d["lead_norm"] = (d["lead_h"].to_numpy(float) - 16.0) / (39.0 - 16.0)
    d["vertical_interp_ood"] = bool(vertical_ood)

    # LDAPS hub wind = ws50 * (turbine hub height / 50)^alpha.
    lw10 = d["ldaps_ws10_ms"].to_numpy(float)
    lw50 = d["ldaps_ws50_min_ms"].to_numpy(float)
    ok = (lw10 >= 1.0) & (lw50 >= 1.0)
    a = np.full(len(d), LDAPS_ALPHA_DEFAULT)
    a[ok] = np.log(lw50[ok] / lw10[ok]) / math.log(50.0 / 10.0)
    a = np.clip(a, LDAPS_ALPHA_MIN, LDAPS_ALPHA_MAX)
    d["ldaps_alpha_hub"] = a
    d["v_hub_ldaps_ms"] = lw50 * np.power(zh / 50.0, a)
    return d


def add_time_window_features(nwp: pd.DataFrame, h: int) -> pd.DataFrame:
    """Hub wind speed at lead +-k within the same turbine and D-1 run, and window statistics.
    Outside the lead range (16 to 39) the current value is used; the run of the next day is never used."""
    if h <= 0:
        return nwp
    out = nwp.copy()
    key = ["turbine_id", "run_utc", "lead_h"]
    for base in WINDOW_BASES:
        cols = []
        src = out[key + [base]]
        for k in range(1, h + 1):
            for sgn, tag in ((+k, f"m{k}"), (-k, f"p{k}")):
                c = f"{base}_{tag}"
                t = src.copy()
                t["lead_h"] = t["lead_h"] + sgn          # the value of lead L is attached to the row L+sgn (m: earlier, p: later)
                t = t.rename(columns={base: c})
                out = out.merge(t, on=key, how="left")
                out[c] = out[c].fillna(out[base])
                cols.append(c)
        stack = out[[base] + cols].to_numpy(float)
        out[f"{base}_win_mean"] = stack.mean(axis=1)
        out[f"{base}_win_std"] = stack.std(axis=1)
        out[f"{base}_win_max"] = stack.max(axis=1)
    return out


# Strict cumulative cleaning: fits never receive validation/test rows.
STRICT_CONTEXT = {}

CLEANING_CONFIG = dict(cut_in=3.0, cutin_margin=0.5, zero_wind=0.5, sensor_stop_filter=True,
    cutin_power_frac=0.05, pl_bin_kw=25.0, pl_min_frac=0.30, pl_max_frac=0.85,
    pl_detect_offset=1.5, pl_label_offset=1.0, pl_ratio=3.0,
    pl_min_count=30, pl_wind_span=2.0, iqr_k=2.0, wind_bin=0.5,
    power_bin_frac=0.02, min_bin_count=30)

def read_raw_scada(path, encoding="cp949"):
    """Read unfiltered rows; never use previous anomaly labels."""
    mapping = {"일자(1시간단위)": "datetime", "발전호기": "turbine_id",
               "나셀 풍속(초당 미터)": "wind_speed_mps",
               "계통 유효 전력(킬로와트)": "power_kw"}
    d = pd.read_csv(path, encoding=encoding, usecols=list(mapping), dtype=str).rename(columns=mapping)
    d["datetime"] = pd.to_datetime(d["datetime"], format="%Y-%m-%d %H", errors="coerce")
    for c in ("turbine_id", "wind_speed_mps", "power_kw"):
        d[c] = pd.to_numeric(d[c].str.replace(",", "", regex=False).str.strip(), errors="coerce")
    d = d.dropna().copy()
    d = d[np.isfinite(d[["turbine_id", "wind_speed_mps", "power_kw"]]).all(axis=1)]
    d = d[d.turbine_id.isin(range(1, 9))].copy()
    d["turbine_id"] = d.turbine_id.astype(int)
    if d.duplicated(["datetime", "turbine_id"]).any():
        raise ValueError("Duplicate raw SCADA (datetime,turbine_id); resolve before running.")
    if d.empty:
        raise ValueError("No valid raw SCADA records.")
    return d.sort_values(["datetime", "turbine_id"]).reset_index(drop=True)


def cleaning_cutin(w, p, rated, c):
    return (((w >= c["cut_in"] + c["cutin_margin"]) & (p <= 0)) |
            ((w < c["cut_in"]) & (p > c["cutin_power_frac"] * rated)) |
            (bool(c.get("sensor_stop_filter", True)) & (w <= c["zero_wind"]) & (p <= 0)))


def cleaning_offsets(w, p, rule):
    return w - np.interp(p, rule["curve_power"], rule["curve_wind"])


def cleaning_plateau(w, p, candidate, rule, c):
    offset = cleaning_offsets(w, p, rule)
    flags = np.zeros(len(w), dtype=bool)
    for lo, hi in rule["plateau_bands"]:
        flags |= candidate & (p >= lo) & (p < hi) & (offset >= c["pl_label_offset"])
    return flags


def fit_cleaning_rules(history, cutoff, history_start, config=None):
    """Fit original plateau/quartile method using expanding past only."""
    c = dict(CLEANING_CONFIG if config is None else config)
    h = history[(history.datetime >= pd.Timestamp(history_start)) &
                (history.datetime <= pd.Timestamp(cutoff))].copy()
    rules = {"fit_start": str(history_start), "fit_end": str(cutoff),
             "config": c, "units": {}}
    for tid in range(1, 9):
        d = h[h.turbine_id == tid]
        w, p = d.wind_speed_mps.to_numpy(float), d.power_kw.to_numpy(float)
        positive = p[p > 0]
        if len(positive) < c["min_bin_count"]:
            raise ValueError(f"T{tid}: insufficient positive raw history before {cutoff}; cannot fit cleaning.")
        rated = float(np.quantile(positive, .999))
        rule = dict(observed_reference_kw=rated, n_history=len(d),
                    history_last=str(d.datetime.max()), curve_power=[], curve_wind=[], plateau_bands=[],
                    power_fences={}, wind_fences={})
        step = .02 * rated
        for lo in np.arange(.02 * rated, .97 * rated, step):
            mk = (p >= lo) & (p < lo + step)
            if mk.sum() >= c["min_bin_count"]:
                rule["curve_power"].append(float(lo + step / 2))
                rule["curve_wind"].append(float(np.percentile(w[mk], 40)))
        if len(rule["curve_power"]) < 2:
            raise ValueError(f"T{tid}: insufficient historical power-curve bins before {cutoff}.")
        rule["curve_wind"] = np.maximum.accumulate(rule["curve_wind"]).tolist()
        cutin = cleaning_cutin(w, p, rated, c)
        offset = cleaning_offsets(w, p, rule)
        lo_p, hi_p = c["pl_min_frac"] * rated, c["pl_max_frac"] * rated
        rs = ~cutin & (p > lo_p) & (p < hi_p) & (offset >= c["pl_detect_offset"])
        edges = np.arange(lo_p, hi_p + c["pl_bin_kw"], c["pl_bin_kw"])
        hist, _ = np.histogram(p[rs], bins=edges)
        s3 = np.convolve(hist, np.ones(3), mode="same")
        baseline = max(float(np.median(s3)), 1.)
        peak = s3 >= max(c["pl_min_count"], c["pl_ratio"] * baseline)
        i = 0
        while i < len(peak):
            if not peak[i]:
                i += 1
                continue
            j = i
            while j + 1 < len(peak) and peak[j + 1]:
                j += 1
            low, high = edges[max(i-1, 0)], edges[min(j+2, len(edges)-1)]
            mk = ~cutin & (p >= low) & (p < high) & (offset >= c["pl_label_offset"])
            if mk.sum() >= c["pl_min_count"] and np.ptp(w[mk]) >= c["pl_wind_span"]:
                rule["plateau_bands"].append([float(low), float(high)])
            i = j + 1
        curtail = cleaning_plateau(w, p, ~cutin, rule, c)
        remaining = ~cutin & ~curtail & (w >= c["cut_in"])
        def fences(values, groups, mask):
            ans = {}
            for g in np.unique(groups[mask]):
                v = values[mask & (groups == g)]
                if len(v) < c["min_bin_count"]:
                    continue
                q1, q3 = np.percentile(v, [25, 75]); spread = q3-q1
                ans[str(int(g))] = [float(q1-c["iqr_k"]*spread), float(q3+c["iqr_k"]*spread)]
            return ans
        rule["power_fences"] = fences(p, np.floor(w/c["wind_bin"]).astype(int), remaining)
        hm = remaining & (p > 0) & (p < .9*rated)
        rule["wind_fences"] = fences(w, np.floor(p/(c["power_bin_frac"]*rated)).astype(int), hm)
        rules["units"][str(tid)] = rule
    return rules


def apply_cleaning_rules(frame, rules):
    """Apply frozen thresholds row by row. No quantile/histogram fitting here."""
    out = frame.copy(); c = rules["config"]
    labels = np.full(len(out), "NORMAL", dtype=object)
    coverage = np.zeros(len(out), dtype=bool)
    for tid in range(1, 9):
        ix = np.flatnonzero(out.turbine_id.to_numpy() == tid)
        if not len(ix): continue
        r = rules["units"][str(tid)]; rated = r["observed_reference_kw"]
        w = out.iloc[ix].wind_speed_mps.to_numpy(float)
        p = out.iloc[ix].power_kw.to_numpy(float)
        cutin = cleaning_cutin(w, p, rated, c)
        curtail = cleaning_plateau(w, p, ~cutin, r, c)
        remaining = ~cutin & ~curtail & (w >= c["cut_in"])
        abnormal = np.zeros(len(ix), dtype=bool); assessed = np.zeros(len(ix), dtype=bool)
        for values, groups, mask, table in (
            (p, np.floor(w/c["wind_bin"]).astype(int), remaining, r["power_fences"]),
            (w, np.floor(p/(c["power_bin_frac"]*rated)).astype(int),
             remaining & (p > 0) & (p < .9*rated), r["wind_fences"])):
            for g in np.unique(groups[mask]):
                fence = table.get(str(int(g)))
                if fence is None: continue
                mk = mask & (groups == g); assessed |= mk
                abnormal |= mk & ((values < fence[0]) | (values > fence[1]))
        labels[ix[cutin]] = "CUTIN_ANOMALY"
        labels[ix[curtail]] = "CURTAILMENT"
        labels[ix[abnormal]] = "ABNORMAL_DATA"
        coverage[ix] = assessed
    out["final_label"] = labels
    out["is_normal"] = out.final_label.eq("NORMAL")
    out["cleaning_iqr_assessed"] = coverage
    out["cleaning_fit_end"] = rules["fit_end"]
    return out


def load_scada(scada_dir: Path, start: str, end: str, shift_hours: int) -> pd.DataFrame:
    raw = STRICT_CONTEXT["raw"]
    lo, hi = pd.Timestamp(start), pd.Timestamp(end) + pd.Timedelta(days=1)
    out = raw[(raw.datetime >= lo) & (raw.datetime < hi)].copy()
    out["scada_timestamp"] = out.datetime
    out["interval_end_kst"] = out.scada_timestamp + pd.Timedelta(hours=shift_hours)
    out["target_day"] = out.scada_timestamp.dt.normalize()
    out["final_label"] = "UNASSESSED"
    out["is_normal"] = False
    print(f"[3/5] unfiltered raw SCADA: {len(out):,} rows; labels fitted inside each fold", flush=True)
    return out


def build_merged_dataset(
    gfs_path: Path,
    ldaps_path: Path,
    scada_dir: Path,
    start: str,
    end: str,
    meta: Dict[int, Dict[str, float]],
    shift_hours: int,
    ldaps_neighbors_path: Optional[Path] = None,
) -> pd.DataFrame:
    gfs_base = load_gfs_interval_data(gfs_path)
    ldaps_base = load_ldaps_interval_data(ldaps_path)
    scada = load_scada(scada_dir, start, end, shift_hours)

    print("[4/5] aligning GFS + LDAPS (run of 00 UTC on day D-1) with the SCADA interval ends", flush=True)

    nwp_base = gfs_base.merge(
        ldaps_base,
        on=["run_utc", "lead_h"],
        how="inner",
        suffixes=("_gfs_valid", "_ldaps_valid"),
        validate="one_to_one",
    )
    vg = pd.to_datetime(nwp_base["valid_kst_gfs_valid"], errors="coerce")
    vl = pd.to_datetime(nwp_base["valid_kst_ldaps_valid"], errors="coerce")
    mismatch = (vg != vl) & vg.notna() & vl.notna()
    if mismatch.any():
        print(f"      [warning] GFS and LDAPS valid_kst differ in {int(mismatch.sum()):,} rows", flush=True)
    nwp_base["valid_kst"] = vg
    nwp_base = nwp_base.drop(
        columns=["valid_kst_gfs_valid", "valid_kst_ldaps_valid"], errors="ignore"
    )
    nwp_base = add_ldaps_aux_features(nwp_base)
    if ldaps_neighbors_path is not None:
        neighbor_data = load_ldaps_neighbors(ldaps_neighbors_path)
        count_before = len(nwp_base)
        nwp_base = nwp_base.merge(neighbor_data, on=["run_utc", "lead_h"], how="left", validate="one_to_one")
        assert len(nwp_base) == count_before, "the merge of the neighbor cells changed the number of rows."
        # where a neighbor cell is missing, the central cell of the same run and lead is used; the count is printed
        missing_any = nwp_base[NEIGHBOR_FEATURES].isna().any(axis=1)
        print(f"      neighbor cells missing at {missing_any.sum():,}/{len(nwp_base):,} times (central cell used)",flush=True)
        for direction in NEIGHBOR_DIRECTIONS:
            for field, center_col in (("u50_ms","ldaps_u50_min_ms"), ("v50_ms","ldaps_v50_min_ms"),
                                      ("temperature_2m_k","ldaps_temperature_2m_k")):
                col=f"neighbor_{direction}_{field}"
                nwp_base[col]=nwp_base[col].fillna(nwp_base[center_col])
            nwp_base[f"neighbor_{direction}_ws50_ms"] = np.hypot(
                nwp_base[f"neighbor_{direction}_u50_ms"], nwp_base[f"neighbor_{direction}_v50_ms"])

    nwp_parts = []
    for tid in range(1, 9):
        nwp_parts.append(add_turbine_gfs_features(nwp_base, tid, meta))
    nwp = pd.concat(nwp_parts, ignore_index=True)
    nwp = add_time_window_features(nwp, _WINDOW_H[0])
    nwp = nwp.rename(columns={"valid_kst": "interval_end_kst"})

    scada["expected_run_utc"] = pd.to_datetime(scada["target_day"] - pd.Timedelta(days=1))

    merged = scada.merge(
        nwp,
        left_on=["turbine_id", "interval_end_kst", "expected_run_utc"],
        right_on=["turbine_id", "interval_end_kst", "run_utc"],
        how="left",
        suffixes=("", "_nwp"),
    )

    before = len(merged)
    required = MLP1_FEATURES + [
        "air_density_kgm3", "wind_speed_mps", "power_kw", "lead_h"
    ]
    merged = merged.dropna(subset=required).copy()
    dropped = before - len(merged)

    finite = np.isfinite(merged[required].to_numpy(float)).all(axis=1)
    merged = merged.loc[finite].copy()
    merged["datetime"] = merged["scada_timestamp"]

    print(
        f"[5/5] merge done: {len(merged):,} rows ({dropped:,} rows without a matching forecast or with missing values)",
        flush=True,
    )
    if len(merged):
        print(f"period: {merged['datetime'].min()} to {merged['datetime'].max()}", flush=True)
        print(
            "rows labeled NORMAL per turbine (none before the labels are fitted per fold):\n",
            merged[merged["is_normal"]].groupby("turbine_id").size().to_string(),
            flush=True,
        )
        print(
            f"share of rows with the held LDAPS lead: "
            f"{merged['ldaps_hold_last_flag'].mean()*100.0:.2f}%",
            flush=True,
        )
    return merged.sort_values(["datetime", "turbine_id"]).reset_index(drop=True)


def mlp2_weather_context(frame):
    """Forecast-only context; fixed physical scales, no test-fitted statistics.
    Columns: direction sin/cos, GFS shear, GFS PBL height, neighbor WS spread.
    """
    direction=frame[['wind_dir_sin','wind_dir_cos']].to_numpy(np.float32)
    norm=np.linalg.norm(direction,axis=1,keepdims=True)
    direction=direction/np.maximum(norm,1e-8)
    direction[norm[:,0]<1e-8]=[0.,1.]
    shear=frame['shear_alpha'].to_numpy(np.float32)
    pbl=frame['pbl_height_m'].to_numpy(np.float32)/1000.
    cols=[f'neighbor_{d}_ws50_ms' for d in NEIGHBOR_DIRECTIONS]
    if not all(c in frame for c in cols):
        raise ValueError('Weather-conditioned MLP2 requires --ldaps-neighbors')
    spread=frame[cols].max(axis=1).to_numpy(np.float32)-frame[cols].min(axis=1).to_numpy(np.float32)
    context=np.column_stack([direction,shear,pbl,spread/5.]).astype(np.float32)
    if not np.isfinite(context).all():
        raise ValueError('Nonfinite MLP2 NWP context')
    return context


def generate_folds(start, end, val_months=3, train_months=12, test_months=3, step_months=3):
    """Full train/val/test calendar windows; incomplete final tests are omitted."""
    if min(train_months,val_months,test_months,step_months)<1:
        raise ValueError('month counts must be positive')
    train_start = month_start(pd.Timestamp(start))
    end_exclusive = pd.Timestamp(end).normalize()+pd.Timedelta(days=1)
    fold=1
    while True:
        val_start=train_start+pd.DateOffset(months=train_months)
        test_start=val_start+pd.DateOffset(months=val_months)
        test_exclusive=test_start+pd.DateOffset(months=test_months)
        if test_exclusive>end_exclusive:break
        yield dict(fold=fold,dev_start=train_start,
                   dev_train_end=val_start-pd.Timedelta(seconds=1),
                   val_start=val_start,val_end=test_start-pd.Timedelta(seconds=1),
                   test_start=test_start,test_end=test_exclusive-pd.Timedelta(seconds=1))
        fold+=1;train_start+=pd.DateOffset(months=step_months)


def slice_period(df, a, b):
    return df[(df["datetime"] >= a) & (df["datetime"] <= b)].copy()


# ====================================================================================== end of the shared part

ANALYSIS_START, ANALYSIS_END, HISTORY_START = "2021-04-01", "2025-12-31", "2015-01-01"
TRAIN_MONTHS, VAL_MONTHS, TEST_MONTHS, STEP_MONTHS = 24, 3, 3, 3
SCADA_SHIFT_HOURS, TIME_WINDOW_H = 1, 3
CTX = ["ctx_sin", "ctx_cos", "ctx_shear", "ctx_pbl_km", "ctx_spread5"]
KEEP = ["datetime", "turbine_id", "wind_speed_mps", "power_kw", "air_density_kgm3", "wind_dir_sin", "wind_dir_cos", "shear_alpha",
        "pbl_height_m", "v_hub_gfs_ms", "v_hub_ldaps_ms", "ldaps_temperature_2m_k", "ldaps_surface_pressure_pa",
        "ldaps_relative_humidity_2m_pct"] + [f"neighbor_{d}_ws50_ms" for d in NEIGHBOR_DIRECTIONS]
SLIM = ["datetime", "turbine_id", "fold", "split", "final_label", "is_normal", "wind_speed_mps", "power_kw", "air_density_kgm3"] + CTX


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--scada", required=True, type=Path); ap.add_argument("--gfs", required=True, type=Path)
    ap.add_argument("--ldaps", required=True, type=Path); ap.add_argument("--ldaps-neighbors", required=True, type=Path)
    ap.add_argument("--out", default=Path("work"), type=Path); ap.add_argument("--scada-encoding", default="cp949")
    a = ap.parse_args(); a.out.mkdir(parents=True, exist_ok=True)

    USE_LDAPS_NEIGHBORS[0] = True
    configure_features(TIME_WINDOW_H)
    raw = read_raw_scada(a.scada, a.scada_encoding)
    STRICT_CONTEXT.update(raw=raw, history_start=HISTORY_START, skip_alignment=True)
    raw.to_pickle(a.out / "raw_scada.pkl")
    meta = load_turbine_metadata(None)
    data = build_merged_dataset(a.gfs, a.ldaps, a.scada.parent, ANALYSIS_START, ANALYSIS_END, meta, SCADA_SHIFT_HOURS, a.ldaps_neighbors)

    merged = data[[c for c in KEEP if c in data.columns]].copy()
    ctx = mlp2_weather_context(data)
    for i, n in enumerate(CTX): merged[n] = ctx[:, i]
    merged.to_pickle(a.out / "merged.pkl")
    print("merged.pkl:", merged.shape, merged.datetime.min(), "to", merged.datetime.max(), flush=True)

    parts = []
    for f in generate_folds(ANALYSIS_START, ANALYSIS_END, val_months=VAL_MONTHS, train_months=TRAIN_MONTHS, test_months=TEST_MONTHS,
                            step_months=STEP_MONTHS):
        k = f["fold"]; fd = a.out / "label_rules" / f"fold_{k:02d}"; fd.mkdir(parents=True, exist_ok=True)
        rules = fit_cleaning_rules(raw, pd.Timestamp(f["dev_train_end"]), HISTORY_START)       # history up to the end of training only
        (fd / "cleaning_rules_train_history.json").write_text(json.dumps(rules, ensure_ascii=False, indent=2), encoding="utf-8")
        lab = []
        for split, left, right in (("train", f["dev_start"], f["dev_train_end"]), ("validation", f["val_start"], f["val_end"]),
                                   ("test", f["test_start"], f["test_end"])):
            part = apply_cleaning_rules(slice_period(data, left, right), rules); part["split"] = split; lab.append(part)
        lab = pd.concat(lab, ignore_index=True)
        lab.groupby(["split", "turbine_id", "final_label"]).size().rename("n").reset_index().to_csv(fd / "cleaning_counts.csv", index=False)
        d = lab[["datetime", "turbine_id", "split", "final_label", "is_normal"]].merge(merged, on=["datetime", "turbine_id"], how="inner")
        d["fold"] = k; parts.append(d[SLIM])
        te = d[d.split == "test"]
        print(f"fold {k:02d}: train {f['dev_start']:%Y-%m} to {f['dev_train_end']:%Y-%m}, test {te.datetime.min():%Y-%m} to "
              f"{te.datetime.max():%Y-%m}, rows {len(d):,}, normal {d.is_normal.mean() * 100:.1f}%", flush=True)
    slim = pd.concat(parts, ignore_index=True)
    slim.to_pickle(a.out / "slim.pkl")
    print("slim.pkl:", slim.shape)
    print(slim.groupby("split").final_label.value_counts().unstack(fill_value=0).to_string())


if __name__ == "__main__":
    main()
