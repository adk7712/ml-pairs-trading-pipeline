"""Trades still open on the last data day are labelled 'End of data'; labelling changes no result."""
import pytest

from app import charts
from tests.test_app_foundation import res  # noqa: F401  (fixture)


def test_exit_reason_column_and_end_of_data_label(res):  # noqa: F811
    for pair in charts.pair_list(res):
        t = charts.pair_trades_table(res, pair)
        assert set(t["exit_reason"]) <= {"Signal", "End of data"}
        last_day = res.trade_log.loc[res.trade_log["pair"] == pair, "date"].max()
        forced = t[t["exit_reason"] == "End of data"]
        assert len(forced) <= 1
        assert (forced["exit_date"] == last_day).all()
