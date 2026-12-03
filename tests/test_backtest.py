"""回测引擎：T+1 滞后、成本、执行掩码、指标已知答案。"""

import numpy as np
import pandas as pd
import pytest

from qdesk.backtest import metrics
from qdesk.backtest.engine import run
from qdesk.config import CONFIG, BacktestConfig
from qdesk.data.store import make_synthetic_panel

PANEL = make_synthetic_panel(n_codes=20, n_days=120, seed=11)


# ---------- 指标已知答案 ----------

def test_total_return():
    nav = pd.Series([1.0, 1.1, 1.21])
    assert np.isclose(metrics.total_return(nav), 0.21)


def test_annual_return_constant():
    # 每天 0.1%，252 天：年化 = (1.001^252 - 1)
    daily = 0.001
    nav = pd.Series((1 + daily) ** np.arange(253))
    assert np.isclose(metrics.annual_return(nav), (1 + daily) ** 252 - 1, rtol=1e-9)


def test_max_drawdown_known():
    nav = pd.Series([1.0, 1.2, 0.9, 1.0, 0.6])
    # 峰值 1.2，谷 0.6 → -50%
    assert np.isclose(metrics.max_drawdown(nav), -0.5)


def test_sharpe_zero_vol_safe():
    flat = pd.Series([0.0] * 50)
    assert metrics.sharpe(flat) == 0.0


def test_win_rate():
    ret = pd.Series([0.01, -0.01, 0.02, 0.0, -0.005])
    assert np.isclose(metrics.win_rate(ret), 2 / 5)


# ---------- T+1 与泄露防护 ----------

def _cfg(**kw):
    c = BacktestConfig(**{**CONFIG.backtest.__dict__, **kw})
    return c


def test_perfect_foresight_cannot_leak():
    """未来函数防护：修改因子最后一行的取值，不得改变最后一日的收益。

    引擎约定因子 T 日收盘算出、T+lag 日生效。因此 T 日（最后一天）的收益
    只能由 T-1 日及之前的因子决定——篡改最后一天的因子值对最后一日净值
    必须零影响。若影响了，就是泄露。
    """
    mom = PANEL.close.pct_change(5)
    r1 = run(mom, PANEL, _cfg(), lag=1)
    tampered = mom.copy()
    tampered.iloc[-1] = 100.0        # 极端值
    tampered.iloc[-2] = -100.0
    r2 = run(tampered, PANEL, _cfg(), lag=1)
    assert np.isclose(r1.daily_ret.iloc[-1], r2.daily_ret.iloc[-1])
    # 同时第一天的收益必须是 0（没有任何历史因子可依赖）
    assert r1.daily_ret.iloc[0] == 0.0


def test_lag0_vs_lag1_diverge():
    """lag=0 会泄露未来收益，lag=1 不会——两者净值必须不同。"""
    mom = PANEL.close.pct_change(5)
    r0 = run(mom, PANEL, _cfg(), lag=0)
    r1 = run(mom, PANEL, _cfg(), lag=1)
    assert not np.isclose(r0.metrics["annual_return"], r1.metrics["annual_return"])


# ---------- 成本 ----------

def test_costs_reduce_returns():
    mom = PANEL.close.pct_change(5)
    free = run(mom, PANEL, _cfg(commission_bp=0, stamp_bp=0, slippage_bp=0))
    costly = run(mom, PANEL, _cfg())
    assert costly.metrics["total_return"] < free.metrics["total_return"]
    assert (costly.cost > 0).any()
    assert (free.cost == 0).all()


def test_stamp_tax_scales_with_selling():
    mom = PANEL.close.pct_change(5)
    r = run(mom, PANEL, _cfg(commission_bp=0, slippage_bp=0))
    # 成本全部来自印花税，应与卖出额成正比
    delta = r.weights.diff().fillna(r.weights.iloc[0])
    sells = (-delta.clip(upper=0)).sum(axis=1)
    expected = sells * 5.0 / 1e4
    assert np.allclose(r.cost.to_numpy(), expected.to_numpy(), atol=1e-12)


# ---------- 执行掩码 ----------

def test_execution_mask_respects_limit_up():
    """**新建**仓位在涨停日不得成交。

    ★ 这个测试原先写的是 `viol = ((w > 1e-9) & limit_up).sum() == 0`，
      即"任何持仓都不许出现在涨停日"。它把 bug 当成了规格：

      引擎当时每天把涨停的持仓清零再按行归一，等于**每天在最优点位强制清仓、
      反手买入平庸的票**。实测同一因子毛年化 -24.4%（每日过滤）vs +3.7%（不过滤），
      复利差约 37 个百分点/年，11 条预检信号因此全部 DEAD，而判决看起来完全正常。
      测试全绿是因为它断言的正是那个错误行为 —— 这是「测试固化了 bug」的典型。

      正确规格分两条：
        (1) 想**加仓**而当日买不进（涨停/成交额不足）→ 保持原仓位，不得成交；
        (2) 已持有的仓位在涨停日**不许被清掉**——涨停的票当天涨得最多，
            清掉它等于系统性放跑收益。
      这里测 (1)；第 (2) 条见 test_limit_up_does_not_force_selling。
    """
    mom = PANEL.close.pct_change(5)
    res = run(mom, PANEL, _cfg(), lag=1)
    w = res.weights
    limit_up = PANEL.limit_up.reindex(index=w.index, columns=w.columns).fillna(False).astype(bool)
    prev = w.shift(1).fillna(0.0)
    newly_bought = (w > prev + 1e-12) & (prev <= 1e-12)
    viol = (newly_bought & limit_up).sum().sum()
    assert viol == 0, f"{viol} 个新建仓位落在涨停日"


def test_limit_up_does_not_force_selling():
    """已持有的票在涨停日必须保留仓位，且当天的涨幅必须进账。

    构造：单票、连续持有，第 60 天强行涨停（+10%）。
    期望：该日权重仍 ≈ 1.0（不被清零），当日组合收益 ≈ +10%。
    """
    n, m = 80, 1
    dates = pd.date_range("2022-01-03", periods=n, freq="B")
    px = np.full((n, m), 10.0)
    # 第 40 天起每天 +1%，第 60 天涨停 +10%
    for i in range(1, n):
        px[i] = px[i - 1] * (1.10 if i == 60 else 1.001)
    close = pd.DataFrame(px, index=dates, columns=["600000"])
    rows = []
    for i, d in enumerate(dates):
        c = float(close.iloc[i, 0])
        prev = float(close.iloc[i - 1, 0]) if i else c
        rows.append({"code": "600000", "name": "浦发银行", "date": d,
                     "open": c, "high": c, "low": c, "close": c,
                     "volume": 1e7, "amount": 1e10,
                     "pct_chg": (c / prev - 1) * 100 if i else 0.0, "turnover": 1.0})
    from qdesk.data.store import build_panel_from_long

    p = build_panel_from_long(pd.DataFrame(rows))
    assert bool(p.limit_up.iloc[60, 0]), "构造失败：第 60 天不是涨停"
    factor = pd.DataFrame(1.0, index=dates, columns=["600000"])
    res = run(factor, p, _cfg(min_holdings=1, max_holdings=1, top_frac=1.0, rebalance_days=1), lag=1)
    w60 = float(res.weights.iloc[60, 0])
    assert w60 > 0.9, f"涨停日仓位被强制清掉（权重 {w60:.3f}）——不能买被实现成了必须卖"
    r60 = float(res.daily_ret.iloc[60])
    assert r60 > 0.08, f"涨停日的涨幅没有进账（当日收益 {r60:.3f}，应约 +10%）"


def test_holdings_bounds():
    mom = PANEL.close.pct_change(5)
    res = run(mom, PANEL, _cfg(min_holdings=5, max_holdings=20), lag=1)
    held = (res.weights > 1e-9).sum(axis=1)
    active = held[held > 0]
    assert (active <= 20).all()


# ---------- 行为 ----------

def test_nav_starts_near_one_and_benchmark_present():
    mom = PANEL.close.pct_change(5)
    res = run(mom, PANEL, _cfg(), lag=1)
    assert 0.98 <= res.nav.iloc[0] <= 1.02
    assert len(res.benchmark_nav) == len(res.nav)
    assert res.metrics["benchmark_annual"] is not None
