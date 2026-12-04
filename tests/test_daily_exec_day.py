"""每日链路的两道边界：

1) 周五的清单最早可执行日必须是下周一，不能写成周六；
2) akshare 日历偶发拉取失败不能伪装成「非交易日」并 exit 0，否则会静默漏跑。
"""

from datetime import date

import pandas as pd

from qdesk.data import calendar
from qdesk.strategy import daily, daily_track


def test_next_trading_day_skips_weekend(monkeypatch):
    idx = pd.DatetimeIndex(["2026-12-03", "2026-12-04", "2026-12-07"])
    monkeypatch.setattr(calendar, "_calendar", lambda: idx)
    assert calendar.next_trading_day(date(2026, 12, 4)) == pd.Timestamp("2026-12-07")


def test_next_exec_day_falls_back_to_estimate_without_calendar(monkeypatch):
    monkeypatch.setattr(calendar, "_calendar", lambda: pd.DatetimeIndex([]))
    dates = pd.DatetimeIndex(
        ["2026-12-01", "2026-12-02", "2026-12-03", "2026-12-04"])
    nxt, estimated = daily.next_exec_day(pd.Timestamp("2026-12-04"), dates)
    assert nxt == pd.Timestamp("2026-12-05")
    assert estimated is True


def test_calendar_unavailable_is_not_silent_success(monkeypatch):
    monkeypatch.setattr(calendar, "calendar_available", lambda: False)
    monkeypatch.setattr(daily_track, "_log", lambda msg: None)
    assert daily_track.main() == daily_track.EXIT_CALENDAR_UNAVAILABLE
    assert daily_track.EXIT_CALENDAR_UNAVAILABLE != 0