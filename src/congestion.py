"""
Congestion definition utilities for the Lyon FCD (floating car data) project.

Pipeline implemented here
-------------------------
1. ``load_day``        read one daily CSV, drop invalid / duplicated / "parked" points
2. ``aggregate_day``   median speed per (link, 15-min bin)           -> cached as parquet
3. ``load_panel``      concatenate the daily aggregates              -> long table
4. ``estimate_free_flow``  free-flow speed per link, TRAIN PERIOD ONLY (no leakage)
5. ``add_ratio``       speed / free-flow speed
6. ``label_panel``     congested = ratio < theta for >= min_run consecutive bins

Everything is a plain function with explicit parameters so it can be called from notebooks
and re-used by the forecasting code later.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

# --------------------------------------------------------------------------------------
# Constants
# --------------------------------------------------------------------------------------
# NB: in the CSV, column 2 is LATITUDE and column 3 is LONGITUDE (the starter notebook
# gps_basics.ipynb has them swapped).
COLS = ["deviceID", "lat", "lon", "speed", "heading", "datetime", "link_id"]
LYON_BOX = {"lat": (45.4, 46.1), "lon": (4.4, 5.3)}  # drops invalid fixes such as (0, 0)
BIN = "15min"
BINS_PER_DAY = 96

# Periods of the study (inclusive date ranges). Free-flow speed is fitted on "train" only.
PERIODS = {
    "train":        ("2019-11-04", "2019-11-10"),
    "nov_test":     ("2019-11-11", "2019-11-17"),
    "feb":          ("2020-02-03", "2020-02-09"),
    "mar_early":    ("2020-03-11", "2020-03-15"),
    "mar_lockdown": ("2020-03-16", "2020-03-24"),  # 16th: schools closed; lockdown from 17th noon
}
HOLIDAYS = {"2019-11-11"}  # Armistice Day

# NAVTEQ speed category -> upper bound of its km/h range (sanity check only)
CAT_KMH = {1: 130, 2: 130, 3: 100, 4: 90, 5: 70, 6: 50, 7: 30, 8: 10}


# --------------------------------------------------------------------------------------
# Paths / calendar helpers
# --------------------------------------------------------------------------------------
def find_fcd_dir(candidates=("../data_for_projects/fcd_data", "./data_for_projects/fcd_data", ".")) -> str:
    """Return the folder that holds the daily CSVs (works from the repo root or from notebooks/)."""
    for p in candidates:
        if glob_days(p):
            return p
    raise FileNotFoundError(f"No YYYY-MM-DD.csv found in any of {candidates}")


def glob_days(fcd_dir: str) -> list[str]:
    return sorted(f[:-4] for f in os.listdir(fcd_dir) if len(f) == 14 and f.endswith(".csv") and f[4] == "-")


def available_days(fcd_dir: str) -> list[str]:
    """Days present on disk that belong to one of the PERIODS."""
    return [d for d in glob_days(fcd_dir) if period_of(d) is not None]


def period_of(date: str) -> str | None:
    for name, (a, b) in PERIODS.items():
        if a <= date <= b:
            return name
    return None


def day_type(date: str) -> str:
    if date in HOLIDAYS:
        return "holiday"
    return "weekend" if pd.Timestamp(date).weekday() >= 5 else "weekday"


# --------------------------------------------------------------------------------------
# 1-2. Load + clean + aggregate one day
# --------------------------------------------------------------------------------------
def _drop_parked(df: pd.DataFrame, stop_max_s: int) -> pd.Series:
    """Boolean mask of points belonging to a run of zero-speed points lasting >= stop_max_s
    (a vehicle stationary for minutes = parked / waiting, not traffic). Short zero-speed runs are
    real stops (signals, queues) and are KEPT: they are ~12% of the points and carry the congestion signal. ``df`` must be sorted by (deviceID, datetime)."""
    zero = df["speed"].to_numpy() == 0
    new_run = np.empty(len(df), dtype=bool)
    new_run[0] = True
    new_run[1:] = (zero[1:] != zero[:-1]) | (df["deviceID"].to_numpy()[1:] != df["deviceID"].to_numpy()[:-1])
    run_id = np.cumsum(new_run)
    t = (df["datetime"] - pd.Timestamp("2000-01-01")).dt.total_seconds().to_numpy()   # unit-safe (pandas 2/3)
    g = pd.DataFrame({"run": run_id, "t": t})
    dur = g.groupby("run")["t"].transform("max") - g.groupby("run")["t"].transform("min")
    return pd.Series(zero & (dur.to_numpy() >= stop_max_s), index=df.index)


def load_day(path: str, stop_max_s: int = 300) -> tuple[pd.DataFrame, dict]:
    """Read one daily CSV and clean it. Returns (clean points, info dict with cleaning counts)."""
    df = pd.read_csv(path, names=COLS, parse_dates=["datetime"])
    info = {"n_raw": len(df)}
    ok = df.lat.between(*LYON_BOX["lat"]) & df.lon.between(*LYON_BOX["lon"])
    info["n_invalid_coords"] = int((~ok).sum())
    df = df[ok]
    n = len(df)
    df = df.drop_duplicates(subset=["deviceID", "datetime"]).sort_values(["deviceID", "datetime"])
    info["n_duplicates"] = n - len(df)
    parked = _drop_parked(df, stop_max_s) if stop_max_s else pd.Series(False, index=df.index)
    info["n_zero_speed"] = int((df.speed == 0).sum())
    info["n_parked_removed"] = int(parked.sum())
    df = df[~parked]
    info["n_clean"] = len(df)
    info["n_devices"] = int(df.deviceID.nunique())
    return df, info


def aggregate_day(df: pd.DataFrame, bin: str = BIN) -> pd.DataFrame:
    """Median speed, #points and #devices per (link, time bin)."""
    out = (df.assign(bin=df.datetime.dt.floor(bin))
             .groupby(["link_id", "bin"])
             .agg(med_speed=("speed", "median"), n_obs=("speed", "size"), n_dev=("deviceID", "nunique"))
             .reset_index())
    out["link_id"] = out.link_id.astype("int64")
    out["med_speed"] = out.med_speed.astype("float32")
    out["n_obs"] = out.n_obs.astype("int32")
    out["n_dev"] = out.n_dev.astype("int32")
    return out


def get_day_agg(day: str, fcd_dir: str, cache_dir: str, bin: str = BIN, stop_max_s: int = 300,
                rebuild: bool = False) -> tuple[pd.DataFrame, dict]:
    """Aggregated table of one day, read from the parquet cache when possible."""
    tag = f"{bin}_stop{stop_max_s}"
    folder = Path(cache_dir) / f"agg_{tag}"
    folder.mkdir(parents=True, exist_ok=True)
    pq, js = folder / f"{day}.parquet", folder / f"{day}.json"
    if pq.exists() and js.exists() and not rebuild:
        return pd.read_parquet(pq), json.loads(js.read_text())
    df, info = load_day(os.path.join(fcd_dir, f"{day}.csv"), stop_max_s)
    agg = aggregate_day(df, bin)
    agg.to_parquet(pq, index=False)
    js.write_text(json.dumps(info))
    return agg, info


def load_panel(days: list[str], fcd_dir: str, cache_dir: str, bin: str = BIN, stop_max_s: int = 300,
               min_obs: int = 3, rebuild: bool = False, progress=None):
    """Concatenate daily aggregates (cells with < min_obs points are dropped).
    Returns (panel, info) where info has one row per day (cleaning counts, coverage)."""
    it = progress(days) if progress else days
    parts, infos = [], []
    for d in it:
        agg, info = get_day_agg(d, fcd_dir, cache_dir, bin, stop_max_s, rebuild)
        agg = agg[agg.n_obs >= min_obs].copy()
        agg["date"] = d
        parts.append(agg)
        info.update(date=d, period=period_of(d), day_type=day_type(d),
                    n_cells=len(agg), n_links=int(agg.link_id.nunique()))
        infos.append(info)
    panel = pd.concat(parts, ignore_index=True)
    panel["period"] = panel.date.map(period_of)
    panel["day_type"] = panel.date.map(day_type)
    panel["hour"] = panel.bin.dt.hour + panel.bin.dt.minute / 60
    return panel, pd.DataFrame(infos).set_index("date")


def load_sig(fcd_dir: str):
    """Lyon SIG road network with the attributes we use (link_id, FUNC_CLASS, SPEED_CAT, ST_NAME, geometry)."""
    import geopandas as gpd
    sig = gpd.read_file(os.path.join(fcd_dir, "Lyon SIG"))
    sig["link_id"] = sig["LINK_ID"].astype("int64")
    sig["func_class"] = sig["FUNC_CLASS"].astype(int)
    sig["nominal_kmh"] = sig["SPEED_CAT"].astype(int).map(CAT_KMH)
    return sig[["link_id", "func_class", "nominal_kmh", "ST_NAME", "DIR_TRAVEL", "PHYS_LANES", "geometry"]]


# --------------------------------------------------------------------------------------
# 4-5. Free-flow speed and ratio (fit on the TRAIN period only)
# --------------------------------------------------------------------------------------
def estimate_free_flow(train_panel: pd.DataFrame, sig, pctl: float = 85, min_bins: int = 20,
                       min_ff: float = 10.0) -> pd.DataFrame:
    """Free-flow speed for EVERY link of the SIG.

    * links with >= min_bins observed cells in the training panel: ``pctl``-th percentile of their
      cell speeds (source = "own");
    * all other links (sparse, or never seen in training): median free-flow of their functional
      class (source = "class");
    * links whose own estimate is < min_ff km/h are excluded (stopped vehicles, no usable reference).
    """
    g = train_panel.groupby("link_id")["med_speed"]
    own = pd.DataFrame({"ff_speed": g.quantile(pctl / 100), "n_bins": g.size()}).reset_index()
    ff = sig[["link_id", "func_class", "nominal_kmh"]].merge(own, on="link_id", how="left")
    reliable = ff.n_bins.fillna(0) >= min_bins
    class_ff = ff[reliable & (ff.ff_speed >= min_ff)].groupby("func_class").ff_speed.median()
    ff["ff_source"] = np.where(reliable, "own", "class")
    ff.loc[~reliable, "ff_speed"] = ff.loc[~reliable, "func_class"].map(class_ff)
    ff = ff[ff.ff_speed >= min_ff].copy()
    ff.attrs["class_ff"] = class_ff
    return ff


def add_ratio(panel: pd.DataFrame, ff: pd.DataFrame) -> pd.DataFrame:
    """Add ``ff_speed``, ``ff_source`` and ``ratio = med_speed / ff_speed`` (links without free-flow are dropped)."""
    out = panel.merge(ff[["link_id", "ff_speed", "ff_source"]], on="link_id", how="inner")
    out["ratio"] = out.med_speed / out.ff_speed
    return out


# --------------------------------------------------------------------------------------
# 6. Labelling
# --------------------------------------------------------------------------------------
def label_congestion(R: np.ndarray, theta: float, min_run: int = 1) -> np.ndarray:
    """Boolean (link x bin): ``R < theta``, kept only inside runs of >= min_run consecutive bins.
    NaN (not observed) is never congested and breaks runs."""
    raw = np.nan_to_num(R, nan=np.inf) < theta
    if min_run <= 1:
        return raw
    c = np.cumsum(np.pad(raw.astype(int), ((0, 0), (1, 0))), axis=1)
    win = (c[:, min_run:] - c[:, :-min_run]) == min_run
    out = np.zeros_like(raw)
    for j in range(min_run):
        out[:, j:j + win.shape[1]] |= win
    return out


def label_panel(panel: pd.DataFrame, theta: float, min_run: int = 1) -> pd.Series:
    """Congestion flag for every row of ``panel`` (needs columns date, link_id, bin, ratio).
    Runs never cross midnight (each day is labelled on its own)."""
    flag = np.zeros(len(panel), dtype=bool)
    pos = pd.Series(np.arange(len(panel)), index=panel.index)
    for _, sub in panel.groupby("date", sort=False):
        links, row = np.unique(sub.link_id.to_numpy(), return_inverse=True)
        day0 = sub.bin.dt.normalize().iloc[0]
        col = ((sub.bin - day0) / pd.Timedelta(BIN)).astype(int).to_numpy()
        R = np.full((len(links), BINS_PER_DAY), np.nan)
        R[row, col] = sub.ratio.to_numpy()
        flag[pos.loc[sub.index].to_numpy()] = label_congestion(R, theta, min_run)[row, col]
    return pd.Series(flag, index=panel.index, name="congested")


def persistence(panel: pd.DataFrame, flag_col: str = "congested", bin: str = BIN) -> float:
    """P(congested at t+1 | congested at t), over cases where the next bin is also observed."""
    nxt = panel[["link_id", "bin", flag_col]].copy()
    nxt["bin"] = nxt["bin"] - pd.Timedelta(bin)
    m = panel[panel[flag_col]][["link_id", "bin"]].merge(nxt, on=["link_id", "bin"])
    return float(m[flag_col].mean()) if len(m) else float("nan")
