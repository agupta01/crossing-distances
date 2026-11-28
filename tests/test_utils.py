import importlib.util
import logging
import os
import sys
import types
from io import BytesIO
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

import inference.cli as cli  # noqa: E402
from inference.utils import (  # noqa: E402
    decode_crosswalk_id,
    fuzzy_search_optimized,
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


def test_fuzzy_search_optimized_empty_candidates():
    query = "crosswalk_37724522N_122503095W.jpeg"
    assert fuzzy_search_optimized(query, set(), []) == ""
    assert fuzzy_search_optimized(query, []) == ""


def test_verify_handles_empty_volume(monkeypatch, tmp_path):
    coords_csv = BytesIO(b"x,y\n-149.900278,61.218056\n")
    empty_vol = MagicMock()
    empty_vol.listdir.return_value = []
    empty_vol.iterdir.return_value = []

    monkeypatch.setattr(cli, "get_from_volume", lambda *a, **kw: coords_csv)
    monkeypatch.setattr(cli.modal.Volume, "lookup", lambda *a, **kw: empty_vol)
    monkeypatch.setattr(cli.modal.Volume, "from_name", lambda *a, **kw: empty_vol)
    monkeypatch.setattr(
        "inference.utils.modal.Volume.from_name", lambda *a, **kw: empty_vol
    )
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    (tmp_path / "scratch").mkdir()

    logger = logging.getLogger("test_verify")
    cli.verify("anc", logger)

    out_csv = tmp_path / "scratch" / "missing_intersections_anc.csv"
    assert out_csv.exists()
    result = pd.read_csv(out_csv, keep_default_na=False)
    assert len(result) == 1
    assert result.loc[0, "best_match"] == ""
    assert result.loc[0, "error"] == len(result.loc[0, "filename"])


def test_verify_handles_nonempty_volume(monkeypatch, tmp_path):
    coords_csv = BytesIO(b"x,y\n-149.900278,61.218056\n")
    vol = MagicMock()
    candidate = "crosswalk_61218055N_149900278W.jpeg"
    vol.listdir.return_value = [types.SimpleNamespace(path=candidate)]
    vol.iterdir.return_value = [types.SimpleNamespace(path=candidate)]

    monkeypatch.setattr(cli, "get_from_volume", lambda *a, **kw: coords_csv)
    monkeypatch.setattr(cli.modal.Volume, "lookup", lambda *a, **kw: vol)
    monkeypatch.setattr(cli.modal.Volume, "from_name", lambda *a, **kw: vol)
    monkeypatch.setattr(
        "inference.utils.modal.Volume.from_name", lambda *a, **kw: vol
    )
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    (tmp_path / "scratch").mkdir()

    logger = logging.getLogger("test_verify_nonempty")
    cli.verify("anc", logger)

    out_csv = tmp_path / "scratch" / "missing_intersections_anc.csv"
    assert out_csv.exists()
    result = pd.read_csv(out_csv, keep_default_na=False)
    assert len(result) == 1
    assert result.loc[0, "best_match"] == candidate
    assert result.loc[0, "error"] == 1
