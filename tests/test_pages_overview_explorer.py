import sys
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def _run(page):
    at = AppTest.from_file(str(ROOT / "app" / "views" / page), default_timeout=180)
    at.query_params["dev"] = "1"  # the demo switch is only available in dev mode
    at.session_state["use_demo"] = True
    at.run()
    return at


@pytest.fixture(scope="module")
def overview():
    return _run("overview.py")


@pytest.fixture(scope="module")
def explorer():
    return _run("pair_explorer.py")


def test_overview(overview):
    assert not overview.exception
    assert overview.title[0].value == "Portfolio overview"
    html = " ".join(m.value for m in overview.markdown)
    for label in ("Total return", "Total PnL", "Sharpe ratio", "Max drawdown", "Capital", "Pairs traded"):
        assert label in html
    assert "Demo mode" in html
    assert any("About these numbers" in e.label for e in overview.expander)


def test_explorer_loads(explorer):
    assert not explorer.exception
    assert explorer.title[0].value == "Pair explorer"
    assert len(explorer.selectbox[0].options) > 1
    assert "Passes the current filters" in " ".join(m.value for m in explorer.markdown)


def test_explorer_switch(explorer):
    sb = explorer.selectbox[0]
    target = sb.options[-1]
    sb.select(target).run()
    assert not explorer.exception
    assert explorer.session_state["explorer_pair"] == target
    assert explorer.selectbox[0].value == target
