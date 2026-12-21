import importlib.util
from pathlib import Path

import pytest

from tests.synthetic_data import make_prices

SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "build_price_cache.py"


def _load_script():
    spec = importlib.util.spec_from_file_location("build_price_cache", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_build_cache_roundtrip(tmp_path, monkeypatch, capsys):
    from app import data_access

    closes, opens = make_prices()
    monkeypatch.setattr(data_access, "CACHE_PATH", tmp_path / "prices_cache.parquet")
    import data
    monkeypatch.setattr(data, "load_prices", lambda *a, **k: (closes, opens))

    assert _load_script().main() == 0
    assert (tmp_path / "prices_cache.parquet").exists()
    out = capsys.readouterr().out
    assert "Tickers" in out

    data_access.get_prices.clear()
    c2, o2, label = data_access.get_prices(False)
    assert label == data_access.REAL_LABEL
    assert c2.shape == closes.shape and o2.shape == opens.shape
    data_access.get_prices.clear()


def test_build_cache_failure_is_graceful(tmp_path, monkeypatch, capsys):
    from app import data_access
    import data

    monkeypatch.setattr(data_access, "CACHE_PATH", tmp_path / "x.parquet")

    def boom(*a, **k):
        raise OSError("network down")

    monkeypatch.setattr(data, "load_prices", boom)
    assert _load_script().main() == 1
    assert "ERROR" in capsys.readouterr().err
    data_access.get_prices.clear()


def test_refresh_replaces_existing_cache(tmp_path, monkeypatch):
    import data
    from app import data_access

    path = tmp_path / "prices_cache.parquet"
    monkeypatch.setattr(data_access, "CACHE_PATH", path)
    closes, opens = make_prices()
    data_access._write_cache(closes, opens)
    old = path.read_bytes()

    monkeypatch.setattr(data, "load_prices", lambda *a, **k: (closes * 2, opens * 2))
    assert _load_script().main() == 0
    assert path.read_bytes() != old
    c2, _ = data_access._read_cache()
    assert c2.iloc[0, 0] == pytest.approx(closes.iloc[0, 0] * 2)
    assert not list(tmp_path.glob("*.tmp"))


def test_failed_refresh_keeps_old_cache(tmp_path, monkeypatch):
    import data
    from app import data_access

    path = tmp_path / "prices_cache.parquet"
    monkeypatch.setattr(data_access, "CACHE_PATH", path)
    closes, opens = make_prices()
    data_access._write_cache(closes, opens)
    old = path.read_bytes()

    def boom(*a, **k):
        raise OSError("down")

    monkeypatch.setattr(data, "load_prices", boom)
    assert _load_script().main() == 1
    assert path.read_bytes() == old
    assert not list(tmp_path.glob("*.tmp"))
