"""Time binning. One implementation for every spacecraft.

Conventions
-----------
* Every output timestamp is the CENTRE of its bin, for every instrument.
  (pandas .resample() labels by left edge, which silently shifts instruments
  against each other when mixed.)
* Aggregation is the MEAN (plus sqrt(mean(x^2)) for columns listed as `rms`),
  together with a sample count `n_<instrument>`. Means with counts can be
  re-aggregated exactly (see `rebin`), medians cannot.
* Bins are half-open [edge_i, edge_i+1).
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)
NS = 1_000_000_000


def to_ns(index) -> np.ndarray:
    return pd.DatetimeIndex(index).values.astype("datetime64[ns]").astype("int64")


def parse_cadence(cadence) -> pd.Timedelta:
    if isinstance(cadence, pd.Timedelta):
        td = cadence
    else:
        s = str(cadence).strip()
        if s.endswith("H"):          # legacy '0.1H' strings
            s = s[:-1] + "h"
        td = pd.Timedelta(s)
    if td <= pd.Timedelta(0):
        raise ValueError(f"cadence must be positive, got {cadence!r}")
    return td


@dataclass
class Grid:
    centers: pd.DatetimeIndex
    edges: np.ndarray                 # int64 ns, len = n + 1
    cap: int | None = None            # max |t - centre| in ns (native grids only)
    _c: np.ndarray = field(init=False, repr=False)

    def __post_init__(self):
        self._c = to_ns(self.centers)

    @property
    def n(self) -> int:
        return len(self.centers)

    @property
    def dt_ns(self) -> float | None:
        return float(np.median(np.diff(self._c))) if self.n > 1 else None

    def assign(self, t_ns: np.ndarray) -> np.ndarray:
        """Bin position of every timestamp, -1 if outside the grid."""
        pos = np.searchsorted(self.edges, t_ns, side="right") - 1
        ok = (pos >= 0) & (pos < self.n)
        if self.cap is not None:
            c = self._c[np.clip(pos, 0, self.n - 1)]
            ok &= np.abs(t_ns - c) <= self.cap
        return np.where(ok, pos, -1)


def regular_grid(start, end, cadence) -> Grid:
    """Bins [start + k*step, start + (k+1)*step) up to `end` (exclusive)."""
    step = parse_cadence(cadence)
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    n = max(int(np.ceil((end - start) / step)), 1)
    edges = to_ns(pd.date_range(start, periods=n + 1, freq=step))
    edges[-1] = min(edges[-1], to_ns(pd.DatetimeIndex([end]))[0])
    centers = pd.to_datetime((edges[:-1] + edges[1:]) // 2)
    return Grid(pd.DatetimeIndex(centers), edges)


def native_grid(index, start, end) -> Grid | None:
    """Grid whose centres are the timestamps of a reference instrument.

    Bin edges are the midpoints between neighbours, but no bin reaches further
    than one median spacing from its centre, so data gaps in the reference are
    not 'filled' with other instruments' data from hours away.
    """
    ns = np.unique(to_ns(index))
    s, e = to_ns(pd.DatetimeIndex([pd.Timestamp(start), pd.Timestamp(end)]))
    ns = ns[(ns >= s) & (ns < e)]
    if ns.size == 0:
        return None
    if ns.size == 1:
        dt = NS
        edges = np.array([ns[0] - dt // 2, ns[0] + dt // 2])
    else:
        d = np.diff(ns)
        dt = int(np.median(d))
        mids = (ns[:-1] + ns[1:]) // 2
        edges = np.concatenate([[ns[0] - d[0] // 2], mids, [ns[-1] + d[-1] // 2]])
    return Grid(pd.DatetimeIndex(pd.to_datetime(ns)), edges, cap=dt)


def median_dt_ns(index) -> float | None:
    ns = np.unique(to_ns(index))
    return float(np.median(np.diff(ns))) if ns.size > 1 else None


def _empty(grid: Grid, columns, rms, name) -> pd.DataFrame:
    out = pd.DataFrame(np.nan, index=grid.centers, columns=list(columns) + [f"{c}_rms" for c in rms])
    out[f"n_{name}"] = 0
    return out


class BinAccumulator:
    """Streaming mean/rms/count per bin; add() as many chunks (files) as needed."""

    def __init__(self, grid: Grid, columns, rms=()):
        self.grid, self.columns, self.rms = grid, list(columns), list(rms)
        n, m = grid.n, len(self.columns)
        self.sum = np.zeros((n, m))
        self.cnt = np.zeros((n, m))
        self.sq = {c: np.zeros(n) for c in self.rms}
        self.rows = np.zeros(n)

    def add(self, df: pd.DataFrame | None) -> None:
        if df is None or len(df) == 0:
            return
        df = df.reindex(columns=self.columns)
        pos = self.grid.assign(to_ns(df.index))
        ok = pos >= 0
        if not ok.any():
            return
        p = pos[ok]
        vals = df.to_numpy(dtype=float)[ok]
        fin = np.isfinite(vals)
        v0 = np.where(fin, vals, 0.0)
        n = self.grid.n
        for j, col in enumerate(self.columns):
            self.sum[:, j] += np.bincount(p, weights=v0[:, j], minlength=n)
            self.cnt[:, j] += np.bincount(p, weights=fin[:, j].astype(float), minlength=n)
            if col in self.sq:
                self.sq[col] += np.bincount(p, weights=v0[:, j] ** 2, minlength=n)
        self.rows += np.bincount(p, weights=fin.any(axis=1).astype(float), minlength=n)

    def result(self, name: str) -> pd.DataFrame:
        with np.errstate(invalid="ignore", divide="ignore"):
            mean = np.where(self.cnt > 0, self.sum / self.cnt, np.nan)
            out = pd.DataFrame(mean, index=self.grid.centers, columns=self.columns)
            for c in self.rms:
                j = self.columns.index(c)
                out[f"{c}_rms"] = np.sqrt(np.where(self.cnt[:, j] > 0, self.sq[c] / self.cnt[:, j], np.nan))
        out[f"n_{name}"] = self.rows.astype("int64")
        return out


def hold_to_grid(df, grid: Grid, columns, rms, name, tol_ns: float) -> pd.DataFrame:
    """For instruments SLOWER than the grid: nearest-sample hold within +-tol."""
    df = df.reindex(columns=list(columns))
    df = df[~df.index.duplicated(keep="first")].sort_index().dropna(how="all")
    if df.empty:
        return _empty(grid, columns, rms, name)
    out = df.reindex(grid.centers, method="nearest", tolerance=pd.Timedelta(int(tol_ns), "ns"))
    n = out.notna().any(axis=1).astype("int64")
    for c in rms:
        out[f"{c}_rms"] = out[c]
    out[f"n_{name}"] = n
    return out


def bin_instrument(df, grid: Grid, columns, rms, name) -> pd.DataFrame:
    """Bin if the instrument is as fast as the grid or faster, hold if it is slower."""
    if df is None or len(df) == 0:
        return _empty(grid, columns, rms, name)
    dt_inst = median_dt_ns(df.index)
    if dt_inst and grid.dt_ns and grid.dt_ns < 0.5 * dt_inst:
        log.info("%s: slower than grid (%.1fs vs %.1fs) -> nearest-sample hold",
                 name, dt_inst / NS, grid.dt_ns / NS)
        return hold_to_grid(df, grid, columns, rms, name, tol_ns=0.6 * dt_inst)
    acc = BinAccumulator(grid, columns, rms)
    acc.add(df)
    return acc.result(name)


def _wmean(p, x, w, n):
    valid = np.isfinite(x) & (w > 0)
    ww = np.where(valid, w, 0.0)
    num = np.bincount(p, weights=ww * np.where(valid, x, 0.0), minlength=n)
    den = np.bincount(p, weights=ww, minlength=n)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0, num / den, np.nan)


def rebin(df: pd.DataFrame, instruments: dict, rms: dict, grid: Grid) -> pd.DataFrame:
    """Re-aggregate a finer product onto a coarser grid, weighted by n_<instrument>.

    Exact when the fine bins nest inside the coarse ones (e.g. 1 min -> 6 min).
    rms columns are combined as sqrt(weighted mean of the squares).
    """
    pos = grid.assign(to_ns(df.index))
    ok = pos >= 0
    p, n = pos[ok], grid.n
    out: dict[str, np.ndarray] = {}
    for name, cols in instruments.items():
        ncol = f"n_{name}"
        w = np.nan_to_num(df[ncol].to_numpy(float), nan=0.0) if ncol in df else np.ones(len(df))
        w = w[ok]
        for col in cols:
            x = df[col].to_numpy(float)[ok] if col in df else np.full(p.size, np.nan)
            out[col] = _wmean(p, x, w, n)
            if col in rms.get(name, ()):
                rc = f"{col}_rms"
                rx = df[rc].to_numpy(float)[ok] if rc in df else x
                out[rc] = np.sqrt(_wmean(p, rx ** 2, w, n))
        out[ncol] = np.bincount(p, weights=w, minlength=n).round().astype("int64")
    return pd.DataFrame(out, index=grid.centers)
