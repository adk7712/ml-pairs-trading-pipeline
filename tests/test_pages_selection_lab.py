import sys
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

TIMEOUT = 240


def _at(page):
    at = AppTest.from_file(str(ROOT / "app" / "views" / page), default_timeout=TIMEOUT)
    at.query_params["dev"] = "1"  # the demo switch is only available in dev mode
    at.session_state["use_demo"] = True
    return at


@pytest.fixture(scope="module")
def selection():
    return _at("pair_selection_page.py").run()


@pytest.fixture(scope="module")
def lab_run():
    at = _at("strategy_lab.py").run()
    at.slider(key="lab_entry_z").set_value(2.5)
    at.button[0].click()
    return at.run()


def test_pair_selection_renders_with_hurst_explainer(selection):
    assert not selection.exception
    assert selection.title[0].value == "Pair selection"
    html = " ".join(m.value for m in selection.markdown)
    assert "under review" not in html and "NaN" not in html
    assert any("H = 0.5 is a random walk" in c.value for c in selection.caption)
    assert len(selection.dataframe) >= 2  # clusters + traded pairs (rejected may be empty)


def test_strategy_lab_renders_baseline_only():
    at = _at("strategy_lab.py").run()
    assert not at.exception
    assert at.title[0].value == "Strategy lab"
    assert any("No run yet" in i.value for i in at.info)
    assert not at.dataframe


def test_validation_blocks_exit_above_entry():
    at = _at("strategy_lab.py").run()
    at.slider(key="lab_entry_z").set_value(1.0)
    at.slider(key="lab_exit_z").set_value(1.5)
    at.button[0].click()
    at.run()
    assert not at.exception
    assert any("Exit z-score must be below" in e.value for e in at.error)
    assert not at.dataframe


def test_run_shows_comparison(lab_run):
    assert not lab_run.exception, lab_run.exception
    assert not lab_run.error
    assert lab_run.session_state["config"].entry_z == 2.5
    df = lab_run.dataframe[0].value
    assert list(df.columns) == ["Metric", "A: defaults", "B: your settings", "Delta (B - A)"]
    assert len(df) == 6
