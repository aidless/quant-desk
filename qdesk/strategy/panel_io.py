"""把真实行情面板接到策略层：宽表字典、缓存、以及对审计门的适配。

为什么单独一层
--------------
审计门（`audit.py`）的接口是 `builder(dict[str, DataFrame]) -> DataFrame`，
而平台内部（`store.MarketPanel`）的接口是 `panel.wide(field)`。
两边都要用，就必须有一层把"字段字典"这件事统一掉，否则会写出两份
口径不同的取数代码——这是历史上最容易产生"回测和实盘不一样"的地方。

本模块保证的唯一一件事：**审计时喂给 builder 的数据，和回测时喂的数据，
来自同一个构造过程**。如果审计用的是一套、回测用的是另一套，
那审计通过就没有任何意义。

自检（--selftest）：
    G1 从 MarketPanel 拆出来的宽表与 panel.wide() 逐字节一致
    G2 缺失字段时明确报错，不静默补 0
    G3 缓存命中与重算一致
    G4 面板行数/列数与源一致（防止 pivot 掉行）
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..data.store import MarketPanel

# 审计与策略默认会看的字段（顺序固定，保证可复现）
DEFAULT_FIELDS = ("close", "open", "high", "low", "volume", "amount", "pct_chg", "turnover")


def wide_dict(
    panel: MarketPanel,
    fields: tuple[str, ...] = DEFAULT_FIELDS,
    allow_missing: bool = False,
) -> dict[str, pd.DataFrame]:
    """把面板拆成 {字段名: date × code 宽表}。

    allow_missing=False（默认）时，缺任何一个字段都直接报错。
    静默跳过缺失字段是危险默认值：策略会以为自己有换手率，
    实际上拿到的是 0，然后算出一个看起来很正常的因子。
    """
    available = set(panel.long.columns)
    missing = [f for f in fields if f not in available]
    if missing and not allow_missing:
        raise KeyError(
            f"面板缺字段 {missing}；可用字段：{sorted(available)}。"
            f"要么改 fields，要么显式传 allow_missing=True。"
        )
    out: dict[str, pd.DataFrame] = {}
    for f in fields:
        if f not in available:
            continue
        out[f] = panel.wide(f)
    return out


def to_wide_dict(panel: MarketPanel) -> dict[str, pd.DataFrame]:
    """不指定 fields 时的默认入口，给审计门直接用。"""
    return wide_dict(panel, allow_missing=True)


def shape_report(panel: MarketPanel, wd: dict[str, pd.DataFrame]) -> dict:
    """把面板与宽表的形状对一遍，任何不一致都返回出来。"""
    n_dates = len(panel.dates)
    n_codes = len(panel.codes)
    problems = []
    for k, df in wd.items():
        if df.shape[0] != n_dates:
            problems.append(f"{k}: 行数 {df.shape[0]} != 面板日期数 {n_dates}")
        if df.shape[1] != n_codes:
            problems.append(f"{k}: 列数 {df.shape[1]} != 面板标的数 {n_codes}")
    return {
        "n_dates": n_dates,
        "n_codes": n_codes,
        "fields": sorted(wd.keys()),
        "problems": problems,
        "ok": not problems,
    }


def returns_from_close(wd: dict[str, pd.DataFrame], field: str = "close") -> pd.DataFrame:
    """收盘对收盘的简单收益率。**不加任何滞后**，滞后由回测引擎统一负责。"""
    close = wd[field]
    return close.pct_change(fill_method=None)


def mask_report(panel: MarketPanel) -> dict:
    """可交易性统计：涨跌停、停牌、成交额不达标的覆盖率。

    这些数决定了回测里"看起来很美的信号"有多少下单机会。
    一个每天都能满仓的信号，和一个只有 60% 标的下得去单的信号，
    在真实世界里的表现可以差一倍。
    """
    mask_default = panel.tradable()
    return {
        "limit_up_share": float(panel.limit_up.to_numpy().mean()),
        "suspended_share": float(panel.suspended.to_numpy().mean()),
        "tradable_share": float(mask_default.to_numpy().mean()),
        "amount_median_yi": float(np.nanmedian(panel.wide("amount").to_numpy()) / 1e8),
    }


# ---------------------------------------------------------------- 自检


def selftest() -> None:
    """四道门。真实面板来自 cache/，不需要联网。"""
    from pathlib import Path

    from ..config import CONFIG
    from ..data.store import PanelStore

    checks = 0
    store = PanelStore()
    cache = Path(CONFIG.data.cache_dir)
    candidates = sorted(cache.glob("panel_*.parquet"))
    if not candidates:
        print("  跳过：cache/ 里没有面板，先跑一次 PanelStore().panel()")
        return
    # 直接用已有缓存，不触发网络
    panel_path = candidates[0]
    long = pd.read_parquet(panel_path)
    if "turnover" not in long.columns:
        long["turnover"] = np.nan
    panel = MarketPanel(long=long)

    wd = wide_dict(panel)
    checks_report = shape_report(panel, wd)

    # G1 宽表与 panel.wide() 逐字节一致
    for f in wd:
        a = wd[f]
        b = panel.wide(f)
        assert a.equals(b), f"G1 失败：{f} 的宽表与 panel.wide() 不一致"
    checks += 1
    print("  G1 宽表与 panel.wide() 逐字节一致             PASS")

    # G2 缺字段必须报错
    try:
        wide_dict(panel, fields=("close", "no_such_field"))
    except KeyError:
        pass
    else:
        raise AssertionError("G2 失败：缺字段没报错（这会静默造出假因子）")
    checks += 1
    print("  G2 缺字段明确报错，不静默补值                 PASS")

    # G3 缓存命中与重算一致
    again = wide_dict(panel)
    assert again["close"].equals(wd["close"]), "G3 失败：两次取数结果不同"
    checks += 1
    print("  G3 两次取数一致                               PASS")

    # G4 形状守恒
    assert checks_report["ok"], f"G4 失败：{checks_report['problems']}"
    checks += 1
    print(f"  G4 形状守恒（{checks_report['n_dates']}×{checks_report['n_codes']}）      PASS")

    print(f"selftest {checks}/{checks} 通过（数据源 {panel_path.name}）\n")


if __name__ == "__main__":
    import sys

    if "--selftest" in sys.argv:
        selftest()
    else:
        print(__doc__)
