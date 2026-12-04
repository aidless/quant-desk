"""日更链路必须共用一个面板文件。

2026-12-04 事故：`daily_track` 判 `panel_all_delisted` 新鲜（末日 12-04），
`live_plan` 却读从不日更的 `panel_all`（末日 12-03）——清单 as_of 永远落后
一天，幂等键（数据日）也对不上，同一天会被反复登记。
"""

from pathlib import Path

from qdesk.config import DAILY_PANEL
from qdesk.data import append_day
from qdesk.strategy import daily_track, live_plan


def test_daily_panel_is_shared_by_writer_gate_and_planner():
    assert append_day.PANEL == DAILY_PANEL
    assert daily_track.PANEL == DAILY_PANEL
    assert live_plan.LONG == DAILY_PANEL


def test_planner_does_not_read_the_static_panel():
    assert live_plan.LONG != Path("cache/panel_all.parquet")
    assert Path(live_plan.LONG).name == "panel_all_delisted.parquet"