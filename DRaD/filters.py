"""Optional science cuts, applied on LOAD, never baked into the stored product."""
from __future__ import annotations

import numpy as np
import pandas as pd


def _cols(df, instruments, names):
    cols: list[str] = []
    for n in names:
        base = instruments[n]
        cols += base + [f"{c}_rms" for c in base]
    return [c for c in dict.fromkeys(cols) if c in df.columns]


def _apply(df, instruments, owner, limits):
    for col, spec in limits.items():
        if col not in df:
            continue
        lo, hi, *extra = spec
        scope = extra[0] if extra else "col"
        bad = df[col].notna() & ~df[col].between(lo, hi)
        if not bad.any():
            continue
        if scope == "group" and col in owner:
            groups = [owner[col]]
        elif scope == "row":
            groups = list(instruments)
        elif scope in ("col", "group"):
            df.loc[bad, col] = np.nan
            continue
        else:
            raise ValueError(f"unknown scope {scope!r}")
        df.loc[bad, _cols(df, instruments, groups)] = np.nan
        for g in groups:
            if f"n_{g}" in df:
                df.loc[bad, f"n_{g}"] = 0


def apply_limits(df: pd.DataFrame, instruments: dict, limits: dict, finalize=None) -> pd.DataFrame:
    """limits = {column: (lo, hi[, scope])}, scope in {'col', 'group', 'row'}.

    col   : only that value becomes NaN
    group : every column of the instrument that owns it (and its n_ count) becomes NaN
    row   : every instrument column
    Limits on base columns are applied first, then `finalize` (recomputes derived
    columns), then limits on derived columns (e.g. S_P).
    """
    base_cols = {c for cols in instruments.values() for c in cols}
    owner = {c: n for n, cols in instruments.items() for c in cols}
    df = df.copy()
    _apply(df, instruments, owner, {k: v for k, v in limits.items() if k in base_cols})
    if finalize is not None:
        df = finalize(df)
    _apply(df, instruments, owner, {k: v for k, v in limits.items() if k not in base_cols})
    return df
