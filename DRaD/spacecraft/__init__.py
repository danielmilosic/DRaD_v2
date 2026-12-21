"""Registry: spacecraft.get('psp') -> Spacecraft instance."""
from __future__ import annotations

import importlib

_MODULES = {"psp": "psp", "solo": "solo", "stereo_a": "stereo_a", "omni": "omni", "maven": "maven",
            "ace": "ace", "wind": "wind", "stereo_b": "stereo_b", "dscovr": "dscovr", "solar_1": "solar_1"}


def names() -> list[str]:
    return sorted(_MODULES)


def get(name: str):
    try:
        mod = importlib.import_module(f"{__name__}.{_MODULES[name]}")
    except KeyError:
        raise KeyError(f"unknown spacecraft {name!r}; known: {names()}") from None
    return mod.instance
