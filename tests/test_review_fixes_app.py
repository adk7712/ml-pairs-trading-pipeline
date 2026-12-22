import sys
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


@pytest.fixture
def no_cache(tmp_path, monkeypatch):
    from app import data_access
    import data

    monkeypatch.setattr(data_access, "CACHE_PATH", tmp_path / "missing.parquet")
    calls = []

    def boom(*a, **k):
        calls.append(1)
        raise OSError("yahoo blocked")

    monkeypatch.setattr(data, "load_prices", boom)
    data_access.get_prices.clear()
    yield calls
    data_access.get_prices.clear()


def test_no_cache_defaults_to_demo_with_banner_and_no_download(no_cache):
    at = AppTest.from_file(str(ROOT / "app" / "streamlit_app.py"), default_timeout=240).run()
    assert not at.exception
    assert at.session_state["use_demo"] is True
    assert any("No price cache found, showing synthetic demo data" in i.value for i in at.sidebar.info)
    assert no_cache == []


def test_failed_download_attempted_once(no_cache):
    from app import data_access

    for _ in range(3):
        with pytest.raises(data_access.DataUnavailable):
            data_access.get_prices(False)
    assert len(no_cache) == 1


def test_real_mode_without_cache_does_not_download_on_render(no_cache):
    at = AppTest.from_file(str(ROOT / "app" / "streamlit_app.py"), default_timeout=240)
    at.session_state["use_demo"] = False
    at.run()  # the page itself may try once; the sidebar alone must not
    assert len(no_cache) <= 1
    at.run()
    assert len(no_cache) <= 1


def test_unexpected_error_shows_friendly_message(monkeypatch):
    from app import data_access

    def boom(*a, **k):
        raise ValueError("kaboom")

    monkeypatch.setattr(data_access, "get_results", boom)
    at = AppTest.from_file(str(ROOT / "app" / "views" / "overview.py"), default_timeout=60)
    at.query_params["dev"] = "1"  # the demo switch is only available in dev mode
    at.session_state["use_demo"] = True
    at.run()
    assert not at.exception
    assert at.error
    assert any("kaboom" in c.value for c in at.code)


def test_lab_results_dropped_when_source_changes():
    at = AppTest.from_file(str(ROOT / "app" / "views" / "strategy_lab.py"), default_timeout=240)
    at.query_params["dev"] = "1"  # the demo switch is only available in dev mode
    at.session_state["use_demo"] = True
    at.run()
    at.slider(key="lab_entry_z").set_value(2.5)
    at.button[0].click()
    at.run()
    assert not at.exception and len(at.dataframe) == 1
    at.session_state["use_demo"] = False
    at.run()
    assert not at.dataframe
    assert any("No run yet" in i.value for i in at.info)


def test_signal_dates_use_previous_bar():
    import pandas as pd
    from app import charts

    idx = pd.date_range("2022-01-03", periods=5, freq="B")
    assert charts._signal_dates(idx, [idx[2], idx[4]]) == [idx[1], idx[3]]
    # first bar has no earlier signal bar; unknown dates are skipped
    assert charts._signal_dates(idx, [idx[0], pd.Timestamp("2030-01-01")]) == []


def test_demo_toggle_hidden_on_public_app_but_available_in_dev_mode():
    from streamlit.testing.v1 import AppTest

    from app import data_access

    assert data_access.cache_exists()
    at = AppTest.from_file(str(Path(data_access.ROOT) / "app" / "streamlit_app.py"), default_timeout=120)
    at.run()
    assert not at.exception
    assert not [t for t in at.sidebar.toggle if t.key == "use_demo"]
    at = AppTest.from_file(str(Path(data_access.ROOT) / "app" / "streamlit_app.py"), default_timeout=120)
    at.query_params["dev"] = "1"
    at.run()
    assert [t for t in at.sidebar.toggle if t.key == "use_demo"]
