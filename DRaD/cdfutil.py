"""Small helpers shared by all readers (time conversion, vector columns, fill values)."""
from __future__ import annotations

import numpy as np
import pandas as pd


def read_cdf(files, variables):
    from DRaD import read_cdf_to_df
    return read_cdf_to_df.read_cdf_files_to_dataframe(list(files), list(variables))



def to_datetime_index(values, fmt: str) -> pd.DatetimeIndex:
    """Convert CDF timestamps or Unix seconds to pandas timestamps."""
    import cdflib

    values = np.asarray(values)

    if fmt == "unix":
        return pd.DatetimeIndex(
            pd.to_datetime(values.astype(float), unit="s")
        )

    # CDF_EPOCH: milliseconds since year 0000.
    # Use cdflib rather than Astropy, which does not support 'cdf_epoch'.
    if fmt == "cdf_epoch":
        converted = cdflib.cdfepoch.to_datetime(
            values.astype(float)
        )
        return pd.DatetimeIndex(pd.to_datetime(converted))

    # CDF_TIME_TT2000
    if fmt == "cdf_tt2000":
        converted = cdflib.cdfepoch.to_datetime(
            values.astype(np.int64)
        )
        return pd.DatetimeIndex(pd.to_datetime(converted))

    raise ValueError(f"Unsupported time format: {fmt}")


def components(col, n: int = 3) -> np.ndarray:
    """Array-valued CDF column (object column of per-row arrays, or 2-D) -> (N, n) float array."""
    a = col.to_numpy() if hasattr(col, "to_numpy") else np.asarray(col)
    if a.dtype == object:
        a = np.stack(a)
    a = np.asarray(a, dtype=float)
    if a.ndim != 2 or a.shape[1] < n:
        raise ValueError(f"expected an (N, >={n}) vector column, got shape {a.shape}")
    return a[:, :n]


def first_component(col) -> np.ndarray:
    a = col.to_numpy() if hasattr(col, "to_numpy") else np.asarray(col)
    if a.dtype == object:
        a = np.stack(a)
    a = np.asarray(a, dtype=float)
    return a[:, 0] if a.ndim == 2 else a


def mask_fill(a, thr: float = -1e30, also=()):
    """NaN out CDF fill values (<= thr, default catches the standard -1e31) and
    any exact sentinel values in `also` (e.g. -9999.0)."""
    a = np.array(a, dtype=float, copy=True)
    a[a <= thr] = np.nan
    if len(also):
        a[np.isin(a, also)] = np.nan
    return a


def mask_ge(a, thr: float):
    """NaN out values >= thr (for 'positive' fill values such as 99999.9)."""
    a = np.array(a, dtype=float, copy=True)
    a[a >= thr] = np.nan
    return a


def frame(index, **cols) -> pd.DataFrame:
    df = pd.DataFrame({k: np.asarray(v, dtype=float) for k, v in cols.items()}, index=pd.DatetimeIndex(index))
    return df[df.index.notna()]
