import importlib.util
import logging
import os
import sys
import types
from unittest.mock import MagicMock

import pandas as pd

os.environ.setdefault("MODAL_ENVIRONMENT", "test")

for _mod in ("geopandas", "pyproj", "modal"):
    if _mod not in sys.modules and importlib.util.find_spec(_mod) is None:
        _stub = MagicMock()
        if _mod == "geopandas":
            _stub.GeoDataFrame = object
        elif _mod == "pyproj":
            _stub.CRS = object
        elif _mod == "modal":
            _stub.App.return_value.function.return_value = lambda fn: fn
            _stub.Volume.lookup = MagicMock()
            _stub.Volume.from_name = MagicMock()
            _funcs = types.SimpleNamespace(FunctionCall=object)
            _stub.functions = _funcs
            sys.modules["modal.functions"] = _funcs
        sys.modules[_mod] = _stub

from inference.utils import (  # noqa: E402
    PRECISION,
    decode_crosswalk_id,
    filter_coordinates,
    get_crosswalk_id,
)


def test_encode_decode_crosswalk_id():
    lat = 37.724522
    long = -122.503095

    # encode
    crosswalk_id = get_crosswalk_id(lat, long)
    assert crosswalk_id == "37724522N_122503095W"

    # decode
    decoded_coord = decode_crosswalk_id(crosswalk_id)
    assert decoded_coord == (37.724522, -122.503095)


def test_encode_decode_crosswalk_id_no_truncation_drift():
    coords = [
        (33.48, -111.9),
        (33.480008, -111.908777),
        (33.480011, -111.898294),
        (0.0, 0.0),
    ]
    for lat, long in coords:
        crosswalk_id = get_crosswalk_id(lat, long)
        decoded = decode_crosswalk_id(crosswalk_id)
        assert decoded == (lat, long)


def test_filter_coordinates_matches_existing_rounded_filenames(monkeypatch):
    df = pd.DataFrame(
        {
            "x": [-111.9, -111.908777, -111.898294],
            "y": [33.48, 33.480008, 33.458567],
        }
    )
    existing = [
        types.SimpleNamespace(path="crosswalk_33480000N_111900000W.jpeg"),
        types.SimpleNamespace(path="crosswalk_33480008N_111908777W.jpeg"),
    ]
    vol = MagicMock()
    vol.iterdir.return_value = existing
    monkeypatch.setattr("inference.utils.modal.Volume.from_name", lambda *a, **kw: vol)

    logger = logging.getLogger("test_filter")
    remaining = filter_coordinates(df, "sdl", -1, logger)
    assert remaining == {(round(33.458567, PRECISION), round(-111.898294, PRECISION))}
    for lat, long in remaining:
        assert type(lat) is float and type(long) is float
