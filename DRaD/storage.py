"""Parquet I/O with a predictable layout and embedded metadata.

Resampled data:
    <config.REDUCED_DIR>/<spacecraft>/<cadence>/<spacecraft>_<YYYY-MM>.parquet
    with <cadence> = '6min' | '1h' | '30s' ...

Native-cadence data (large, so kept outside the workspace):
    <config.NATIVE_DIR>/<spacecraft>/native/<spacecraft>_<YYYY-MM>.parquet

config.NATIVE_DIR is configurable (e.g. via the DRAD_NATIVE_DIR environment
variable in config.py). If it is not defined, native data falls back to
config.REDUCED_DIR so existing setups keep working.
"""
from __future__ import annotations

import json
import logging
import os
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from . import config

log = logging.getLogger(__name__)


def cadence_label(cadence) -> str:
    if cadence is None:
        return "native"
    if cadence == 'min':
        return "native"
    from .resample import parse_cadence

    s = int(round(parse_cadence(cadence).total_seconds()))
    if s % 3600 == 0:
        return f"{s // 3600}h"
    if s % 60 == 0:
        return f"{s // 60}min"
    return f"{s}s"


def root_dir(cadence) -> Path:
    """Root directory for a cadence: NATIVE_DIR for native data, REDUCED_DIR otherwise."""
    if cadence_label(cadence) == "native":
        native = getattr(config, "NATIVE_DIR", None)
        if native:
            return Path(native)
    return Path(config.REDUCED_DIR)


def path(spacecraft: str, month: str, cadence) -> Path:
    return (root_dir(cadence) / spacecraft / cadence_label(cadence)
            / f"{spacecraft}_{month}.parquet")


def months(spacecraft: str, cadence=None) -> list[str]:
    d = root_dir(cadence) / spacecraft / cadence_label(cadence)
    out = []
    for f in sorted(d.glob(f"{spacecraft}_*.parquet")):
        out.append(f.stem[len(spacecraft) + 1:].rsplit(".pa", 1)[0])
    return out


def save(df: pd.DataFrame, target: Path, meta: dict | None = None) -> Path:
    import pyarrow as pa
    import pyarrow.parquet as pq

    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    df = df.copy()
    df.index.name = "Time"
    table = pa.Table.from_pandas(df, preserve_index=True)
    info = dict(meta or {})
    info["created_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    md = dict(table.schema.metadata or {})
    md[b"drad"] = json.dumps(info, default=str).encode()
    tmp = target.with_suffix(".parquet.tmp")
    pq.write_table(table.replace_schema_metadata(md), tmp, compression="zstd")
    os.replace(tmp, target)       # atomic: no half-written files
    return target


def read(target: Path) -> pd.DataFrame:
    meta = read_meta(target)
    major = str(meta.get("pipeline_version", "")).split(".")[0]
    if major and major != config.PIPELINE_MAJOR:
        log.warning("%s was written by pipeline v%s (current v%s)", target, major, config.PIPELINE_MAJOR)
    return pd.read_parquet(target)


def read_meta(target: Path) -> dict:
    import pyarrow.parquet as pq

    md = pq.read_schema(target).metadata or {}
    return json.loads(md[b"drad"]) if b"drad" in md else {}


def num_rows(target: Path) -> int:
    import pyarrow.parquet as pq

    return pq.read_metadata(target).num_rows