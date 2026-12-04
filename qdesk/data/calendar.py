"""交易日历与「最近已收盘交易日」。

为什么要有这个模块
------------------
同一个判断在 `collect_all` 和 `daily_track` 里各写一遍，必然漂移。
真实踩过两次同类 bug：

  1. `collect_all` 把新鲜度写成「末端在最近 30 个自然日内」→ 每日增量永远跳过全部票，
     跑完面板还是老日期，日志显示"已缓存跳过 5460 只"，看起来完全正常。
  2. 修好之后用「今天」当目标 → 北京时间 12-04 凌晨跑，目标算成 12-04，
     但当天还没开盘、不会有数据，于是把 5218 只全部重抓一遍（391 秒）却一无所获。

正确语义只有一个：**目标 = 最近一个已经收盘的交易日**。
  交易日且已过 15:30 CST → 今天
  否则 → 今天之前最近的那个交易日

时区也必须固定：本机是 America/Los_Angeles，实测与本机日期差一天
（本机 2026-12-03 08:11 PST 时，北京已是 2026-12-04）。
A 股的交易日在北京时间定义，用本机日期会在跨日窗口判断错日子。
"""

from __future__ import annotations

from datetime import date, datetime, time
from functools import lru_cache
from zoneinfo import ZoneInfo

import pandas as pd

CN = ZoneInfo("Asia/Shanghai")
CLOSE_TIME = time(15, 30)     # 收盘 15:00，留 30 分钟余量给数据发布


def cn_now() -> datetime:
    return datetime.now(CN)


def cn_today() -> date:
    """北京时间的今天。"""
    return cn_now().date()


@lru_cache(maxsize=1)
def _calendar() -> pd.DatetimeIndex:
    """官方交易日历（akshare）。拿不到时返回空索引，调用方需处理。"""
    try:
        import akshare as ak
        cal = ak.calendar_trade_date_hist_sina()
        return pd.DatetimeIndex(pd.to_datetime(cal["trade_date"]).dt.normalize()).sort_values()
    except Exception:  # noqa: BLE001
        return pd.DatetimeIndex([])


def calendar_available() -> bool:
    return len(_calendar()) > 0


def is_trading_day(d: date | pd.Timestamp) -> bool:
    """是否交易日。日历不可用时**保守返回 False**（宁可漏跑，不在非交易日下单）。"""
    cal = _calendar()
    if not len(cal):
        return False
    return pd.Timestamp(d).normalize() in set(cal)


def last_closed_trading_day(now: datetime | None = None) -> pd.Timestamp | None:
    """最近一个**已收盘**的交易日。这是所有"数据该到哪天"判断的唯一来源。"""
    cal = _calendar()
    if not len(cal):
        return None
    now = now or cn_now()
    today = pd.Timestamp(now.date())
    if today in set(cal) and now.time() >= CLOSE_TIME:
        return today
    earlier = cal[cal < today]
    return earlier.max() if len(earlier) else None


def last_trading_day_on_or_before(d: date | pd.Timestamp) -> pd.Timestamp | None:
    """<= d 的最近交易日（不要求已收盘）。"""
    cal = _calendar()
    if not len(cal):
        return None
    past = cal[cal <= pd.Timestamp(d).normalize()]
    return past.max() if len(past) else None


def next_trading_day(d: date | pd.Timestamp) -> pd.Timestamp | None:
    """严格晚于 d 的最近交易日；日历不可用时返回 None。

    这是「T 日收盘后出清单，最早何时能下单」的唯一正确来源：
    自然日 +1 会把周五的清单写成周六可执行（2026-12-04 实测踩到）。
    """
    cal = _calendar()
    if not len(cal):
        return None
    future = cal[cal > pd.Timestamp(d).normalize()]
    return future.min() if len(future) else None


def selftest() -> None:
    """3 道门。"""
    checks = 0
    assert CN.key == "Asia/Shanghai", "G1 失败：时区不是上海"
    print(f"  G1 时区：{CN.key}，北京现在 {cn_now():%Y-%m-%d %H:%M}  PASS")
    checks += 1

    cal = _calendar()
    assert len(cal) > 1000, f"G2 失败：交易日历只有 {len(cal)} 行"
    sat = pd.Timestamp("2026-12-05")
    thu = pd.Timestamp("2026-12-03")
    assert not is_trading_day(sat), "G2 失败：周六判成交易日"
    assert is_trading_day(thu), "G2 失败：周四判成非交易日"
    print(f"  G2 日历：{len(cal)} 行，{sat.date()} 非交易日 / {thu.date()} 交易日  PASS")
    checks += 1

    # G3 未收盘时必须回退到上一交易日
    from datetime import datetime as _dt
    early = _dt(2026, 12, 4, 0, 21, tzinfo=CN)     # 12-04 凌晨，未收盘
    late = _dt(2026, 12, 4, 16, 0, tzinfo=CN)      # 12-04 收盘后
    lc_early = last_closed_trading_day(early)
    lc_late = last_closed_trading_day(late)
    assert lc_early == pd.Timestamp("2026-12-03"), \
        f"G3 失败：12-04 凌晨应回退到 12-03，得到 {lc_early}"
    assert lc_late == pd.Timestamp("2026-12-04"), \
        f"G3 失败：12-04 收盘后应为 12-04，得到 {lc_late}"
    print(f"  G3 已收盘判定：12-04 00:21→{lc_early.date()} / "
          f"12-04 16:00→{lc_late.date()}  PASS")
    checks += 1

    print(f"selftest {checks}/{checks} 通过：交易日判断只有一个来源\n")


if __name__ == "__main__":
    selftest()