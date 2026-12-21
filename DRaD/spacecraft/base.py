"""Base class: everything that is NOT instrument specific lives here.

A spacecraft subclass only declares
  * which instruments it has and which standard columns each one provides,
  * how to download raw files and find them,
  * how to read ONE instrument into those standard columns (units fixed, RTN
    frame, fill values masked) -> read_instrument().
Binning, coordinates, derived physics, rebinning and loading are shared.

Standard base columns (units in physics.UNITS):
  B_R B_T B_N B | V_R V_T V_N V | N T      (+ extras, e.g. O7_O6_RATIO)
"""
from __future__ import annotations

import logging
import os
import shutil
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from .. import config, coords, filters, physics, resample, storage
from ..resample import BinAccumulator, bin_instrument, native_grid, regular_grid

log = logging.getLogger(__name__)


def parse_timeframe(tf) -> tuple[pd.Timestamp, pd.Timestamp]:
    """'YYYY-MM' -> [first of month, first of next month); [start, end] -> [start, end). End is exclusive."""
    if isinstance(tf, str):
        if len(tf) != 7:
            raise ValueError(f"expected 'YYYY-MM', got {tf!r}")
        start = pd.Timestamp(tf + "-01")
        return start, start + pd.offsets.MonthBegin(1)
    start, end = (pd.Timestamp(x) for x in tf)
    return start, end


def fmt(ts: pd.Timestamp) -> str:
    return ts.strftime("%Y-%m-%d")


class Spacecraft:
    name: str = ""
    horizons_id: str = ""
    spacecraft_id: int = 0
    first_month: str = "1900-01"
    raw_root: str = ""                          # directory below config.ROOT
    instruments: dict[str, list[str]] = {}      # instrument -> standard columns it provides
    rms: dict[str, list[str]] = {}              # instrument -> columns that also get <col>_rms
    reference: tuple[str, ...] = ()             # priority list that defines the native grid
    streaming: tuple[str, ...] = ()             # big instruments: processed file by file
    coord_step: str = config.COORD_STEP
    sw_limits: dict = {}                        # optional cuts, see filters.apply_limits

    def __init__(self):
        self.skipped: list[str] = []

    # ------------------------------------------------------------------ to implement
    def download(self, timeframe) -> None:
        raise NotImplementedError

    def find_raw(self, t0: str, t1: str) -> dict[str, list[str]]:
        raise NotImplementedError

    def read_instrument(self, name: str, files: list[str]) -> pd.DataFrame | None:
        raise NotImplementedError

    def finalize(self, df: pd.DataFrame) -> pd.DataFrame:
        """Hook for spacecraft that must pick between sources (see PSP density)."""
        return df

    # ------------------------------------------------------------------ helpers
    @property
    def root(self) -> Path:
        return config.ROOT / self.raw_root

    def _ff(self, directory, t0: str, t1: str) -> list[str]:
        from DRaD import filefinder

        d = str(Path(directory)).replace("\\", "/") + "/"
        return [str(f) for f in filefinder.find_files_in_timeframe(d, t0, t1)]

    def raw_files(self, timeframe, for_delete: bool = False) -> dict[str, list[str]]:
        start, end = parse_timeframe(timeframe)
        # Old behaviour: reduce() looked at [start, next month 1st], delete() only at the month itself.
        last = end - pd.Timedelta(days=1) if for_delete else end
        return self.find_raw(fmt(start), fmt(last))

    def _iter_chunks(self, name: str, files: list[str]):
        for f in files:
            try:
                log.info("reading %s: %s (%.1f MB)", name, f, os.path.getsize(f) / 1e6)
                df = self.read_instrument(name, [f])
            except Exception as exc:
                log.warning("SKIPPING %s file %s: %s", name, f, exc)
                self.skipped.append(f)
                continue
            if df is not None and len(df):
                yield df

    def _read_all(self, name: str, files: list[str]) -> pd.DataFrame:
        chunks = list(self._iter_chunks(name, files))
        return pd.concat(chunks) if chunks else pd.DataFrame()

    def postprocess(self, df: pd.DataFrame) -> pd.DataFrame:
        return physics.add_derived(self.finalize(df))

    def metadata(self, cadence) -> dict:
        return {
            "spacecraft": self.name,
            "cadence": storage.cadence_label(cadence),
            "aggregation": "mean (+ rms for B), counts in n_<instrument>",
            "bin_label": "centre",
            "instruments": self.instruments,
            "units": physics.UNITS,
            "pipeline_version": config.PIPELINE_VERSION,
            "skipped_files": list(self.skipped),
        }

    # ------------------------------------------------------------------ main API
    def reduce(self, timeframe, cadence=None) -> pd.DataFrame:
        """Raw files -> one DataFrame on a common grid.

        cadence=None  : native cadence = timestamps of the first available `reference` instrument
        cadence='6min': regular grid, bins [t, t+6min), labelled at the centre
        """
        self.skipped = []
        start, end = parse_timeframe(timeframe)
        files = self.raw_files(timeframe)
        log.info("%s %s: files %s", self.name, fmt(start), {k: len(v) for k, v in files.items()})

        cache: dict[str, pd.DataFrame] = {}
        grid = None
        if cadence is None:
            for name in self.reference:
                if not files.get(name):
                    continue
                df = self._read_all(name, files[name])
                cache[name] = df
                if len(df):
                    grid = native_grid(df.index, start, end)
                    if grid is not None:
                        log.info("native grid from %s: %d points", name, grid.n)
                        break
            if grid is None:
                log.warning("no reference-instrument data; using a %s grid (coordinates only)", config.FALLBACK_CADENCE)
                grid = regular_grid(start, end, config.FALLBACK_CADENCE)
        else:
            grid = regular_grid(start, end, cadence)

        frames = []
        for name, cols in self.instruments.items():
            rms = self.rms.get(name, [])
            flist = files.get(name, [])
            if name in self.streaming:
                acc = BinAccumulator(grid, cols, rms)
                for chunk in self._iter_chunks(name, flist):
                    acc.add(chunk)
                frames.append(acc.result(name))
            else:
                df = cache[name] if name in cache else self._read_all(name, flist)
                frames.append(bin_instrument(df, grid, cols, rms, name))

        coord_df = coords.spacecraft_coordinates(self.horizons_id, grid.centers, step=self.coord_step)
        out = pd.concat([coord_df, *frames], axis=1)
        out.index.name = "Time"
        out["Spacecraft_ID"] = self.spacecraft_id
        if self.skipped:
            log.warning("%d raw file(s) were skipped; raw data will be kept", len(self.skipped))
        return self.postprocess(out)

    def rebin(self, df: pd.DataFrame, cadence, timeframe) -> pd.DataFrame:
        """Derive a coarser product from a finer one (no raw files, no network)."""
        start, end = parse_timeframe(timeframe)
        grid = regular_grid(start, end, cadence)
        binned = resample.rebin(df, self.instruments, self.rms, grid)
        coord_df = coords.interpolate(df[list(coords.COLS)], grid.centers)
        out = pd.concat([coord_df, binned], axis=1)
        out.index.name = "Time"
        out["Spacecraft_ID"] = self.spacecraft_id
        return self.postprocess(out)

    def apply_sw_filter(self, df: pd.DataFrame) -> pd.DataFrame:
        return filters.apply_limits(df, self.instruments, self.sw_limits, finalize=self.postprocess)

    def load(self, months="all", cadence=None, sw_filter: bool = False, legacy: bool | None = None) -> pd.DataFrame:
        """Load reduced data. A cadence that was not saved is derived from the native product.

        sw_filter=True always starts from the native product so the cuts act on
        samples, not on already-averaged bins.
        """
        if cadence == 'min':
            print('Using native instrument cadence')
            cadence = None
        legacy = config.LEGACY_COLUMNS if legacy is None else legacy
        if months == "all":
            months = storage.months(self.name, None)
        elif isinstance(months, str):
            months = [months]
        frames = []
        for m in months:
            cached = storage.path(self.name, m, cadence)
            print(cached)
            if not sw_filter and cached.exists():
                frames.append(storage.read(cached))
                continue
            native = storage.path(self.name, m, None)
            if not native.exists():
                log.warning("no reduced data for %s %s", self.name, m)
                continue
            df = storage.read(native)
            if sw_filter:
                df = self.apply_sw_filter(df)
            if cadence is not None:
                df = self.rebin(df, cadence, m)
            frames.append(df)
        if not frames:
            return pd.DataFrame()
        out = pd.concat(frames)
        out = out[~out.index.duplicated(keep="first")]
        return physics.add_legacy_aliases(out) if legacy else out

    def _pad_for_plot(self, months, cadence):
        """Electron PAD of the requested months -> (times, pitch_angle, flux averaged over energy) or None."""
        from .. import pad as pad_mod

        if self.name not in pad_mod.SPECS:
            return None
        if months == "all":
            months = storage.months(self.name, None)
        elif isinstance(months, str):
            months = [months]
        times, zs, pa = [], [], None
        for m in months:
            r = pad_mod.load(self.name, m, cadence)
            if r is None:
                continue
            t, flux, _, pitch = r
            if pa is None:
                pa = np.nanmean(pitch, axis=0)
            elif flux.shape[1] != len(pa):
                log.warning("PAD %s %s: %d pitch-angle bins differ from %d, skipped", self.name, m, flux.shape[1], len(pa))
                continue
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                zs.append(np.nanmean(flux, axis=2))              # (T, n_pa)
            times.append(t)
        if not zs:
            return None
        t = times[0].append(times[1:]) if len(times) > 1 else times[0]
        z = np.concatenate(zs)
        order = np.argsort(t.values, kind="stable")
        return t[order], pa, z[order]

    def visualize(self, months="all", cadence=None, sw_filter: bool = False, plot_pad=True, legacy: bool | None = None):
        """Interactive plotly figure: V, N, T, |B| by polarity, B_RTN, S_p (with O7/O6 if available),
        the electron PAD (if available) and spacecraft position R / LAT (if available).

        The PAD panel shows flux averaged over energy vs pitch angle (log colour scale); it is skipped for
        spacecraft without PAD data. Nothing is thinned, so long ranges at native cadence are heavy.
        """
        import plotly.graph_objects as go
        from plotly.subplots import make_subplots

        df = self.load(months, cadence, sw_filter, legacy)
        if df.empty:
            log.warning("%s: nothing to visualize", self.name)
            return None
        if plot_pad:
            pad = self._pad_for_plot(months, cadence)
        else:
            pad = None

        has_o76 = 'O7_O6_RATIO' in df.columns
        pos_cols = [c for c in ('R', 'LAT') if c in df.columns]

        # panel layout: 6 fixed panels, then PAD, then position at the very bottom
        sp_row = 6
        n_panels = sp_row
        pad_row = pos_row = None
        if pad is not None:
            n_panels += 1
            pad_row = n_panels
        if pos_cols:
            n_panels += 1
            pos_row = n_panels

        twin_rows = set()
        if has_o76:
            twin_rows.add(sp_row)
        if len(pos_cols) == 2:
            twin_rows.add(pos_row)
        specs = [[{'secondary_y': row in twin_rows}] for row in range(1, n_panels + 1)]

        fig = make_subplots(rows=n_panels, cols=1, shared_xaxes=True, vertical_spacing=0.015, specs=specs)
        x = df.index
        line = lambda c: dict(color=c, width=1)

        for row, (col, ylabel) in enumerate(
                [('V', 'V [km/s]'), ('N', 'N [cm⁻³]'), ('T', 'T [K]')], start=1):
            fig.add_trace(go.Scattergl(x=x, y=df[col], mode='lines', line=line('black'),
                                       name=col, showlegend=False), row=row, col=1)
            fig.update_yaxes(title_text=ylabel, row=row, col=1)

        # |B| coloured by polarity
        positive = df['POL'] > 0
        for mask, color, name in [(positive, '#d62728', 'B (+)'), (~positive, '#1f77b4', 'B (−)')]:
            fig.add_trace(go.Scattergl(x=x[mask.to_numpy()], y=df['B'][mask], mode='markers',
                                       marker=dict(size=3, color=color), name=name, legend='legend2'),
                          row=4, col=1)
        fig.update_yaxes(title_text='B [nT]', row=4, col=1)

        # B components
        for col, color in [('B_R', 'red'), ('B_T', 'green'), ('B_N', 'blue')]:
            fig.add_trace(go.Scattergl(x=x, y=df[col], mode='lines', line=line(color),
                                       name=col, legend='legend3'), row=5, col=1)
        fig.update_yaxes(title_text='B [nT]', row=5, col=1)

        # Plasma-beta-like S_p with the shaded 2.69–4 band (left axis), O7/O6 (right axis)
        fig.add_trace(go.Scattergl(x=x, y=df['S_P'], mode='lines', line=line('black'),
                                   name='S_p', showlegend=False), row=sp_row, col=1)
        fig.add_hrect(y0=2.69, y1=4, fillcolor='grey', opacity=0.5, line_width=0, row=sp_row, col=1)
        # secondary_y=False, otherwise the update also hits the right axis
        fig.update_yaxes(type='log', title_text='S_p [eV cm²]', row=sp_row, col=1, secondary_y=False)
        if has_o76:
            fig.add_trace(go.Scattergl(x=x, y=df['O7_O6_RATIO'], mode='lines', line=line('darkorange'),
                                       name='O7/O6', showlegend=False),
                          row=sp_row, col=1, secondary_y=True)
            fig.update_yaxes(type='log', title_text='O7/O6', color='darkorange', showgrid=False,
                             row=sp_row, col=1, secondary_y=True)

        # electron PAD: pitch angle vs time, flux averaged over energy
        if pad is not None:
            pt, pa, z = pad
            with np.errstate(divide='ignore', invalid='ignore'):
                logz = np.where(z > 0, np.log10(z), np.nan)
            fig.add_trace(go.Heatmap(x=pt, y=pa, z=logz.T, colorscale='Viridis', name='PAD',
                                     showscale=True, hovertemplate='%{x}<br>PA %{y:.0f}°<br>log10 flux %{z:.2f}<extra></extra>'),
                          row=pad_row, col=1)
            fig.update_yaxes(title_text='PA [deg]', range=[0, 180], row=pad_row, col=1)
            sub = fig.get_subplot(pad_row, 1)
            dom = sub.yaxis.domain
            fig.update_traces(colorbar=dict(title='log10 flux', len=dom[1] - dom[0], y=(dom[0] + dom[1]) / 2,
                                            yanchor='middle', thickness=10,
                                            x=sub.xaxis.domain[1] + 0.01, xanchor='left'),
                              selector=dict(type='heatmap'))

        # spacecraft position: R (left axis), LAT (right axis)
        if pos_cols:
            styles = {'R': ('R [au]', 'black'), 'LAT': ('LAT [deg]', 'purple')}
            for i, col in enumerate(pos_cols):
                label, color = styles[col]
                sec = {'secondary_y': i == 1} if pos_row in twin_rows else {}
                fig.add_trace(go.Scattergl(x=x, y=df[col], mode='lines', line=line(color),
                                           name=col, showlegend=False), row=pos_row, col=1, **sec)
                fig.update_yaxes(title_text=label, color=color, row=pos_row, col=1, **sec)
                if i == 1:
                    fig.update_yaxes(showgrid=False, row=pos_row, col=1, **sec)

        fig.update_layout(height=150 * n_panels, margin=dict(l=70, r=70, t=60, b=40),
                          template='simple_white')
        for lg, row in (('legend2', 4), ('legend3', 5)):    # the legends of the two B panels sit inside those panels
            sub = fig.get_subplot(row, 1)
            fig.update_layout(**{lg: dict(x=sub.xaxis.domain[1] - 0.005, y=sub.yaxis.domain[1],
                                          xanchor='right', yanchor='top',
                                          orientation='h', itemsizing='constant',
                                          bgcolor='rgba(255,255,255,0.75)')})
        fig.update_xaxes(type='date', range=[str(df.index[0]), str(df.index[-1])])
        return fig

    def delete_raw(self, timeframe) -> None:
        files = self.raw_files(timeframe, for_delete=True)
        paths = sorted({f for fl in files.values() for f in fl})
        log.info("deleting %d raw file(s)", len(paths))
        for p in paths:
            try:
                if os.path.isfile(p):
                    os.remove(p)
                elif os.path.isdir(p):
                    shutil.rmtree(p)
            except OSError as exc:
                log.warning("could not delete %s: %s", p, exc)


def install_module_api(sc: Spacecraft, ns: dict) -> None:
    """Keeps `from DRaD.spacecraft import psp; psp.load('2019-01')` style call sites working."""

    def download(timeframe):
        return sc.download(timeframe)

    def reduce(timeframe, cadence=None):
        return sc.reduce(timeframe, cadence)

    def load(month="all", cadence=None, **kw):
        return sc.load(month, cadence, **kw)

    def delete(month):
        return sc.delete_raw(month)

    def download_reduce_save_space(month, cadence=None, **kw):
        from .. import pipeline

        return pipeline.run(sc, month, cadences=pipeline.legacy_cadences(cadence), **kw)

    ns.update(instance=sc, download=download, reduce=reduce, load=load, delete=delete,
              download_reduce_save_space=download_reduce_save_space)