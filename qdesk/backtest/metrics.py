"""绩效指标。全部可手算复现，不引入第三方绩效库。"""

from __future__ import annotations

import numpy as np
import pandas as pd


def total_return(nav: pd.Series) -> float:
    """区间总收益。"""
    if len(nav) < 2:
        return 0.0
    return float(nav.iloc[-1] / nav.iloc[0] - 1)


def annual_return(nav: pd.Series, trading_days: int = 252) -> float:
    """年化收益（几何）。"""
    if len(nav) < 2 or nav.iloc[0] <= 0:
        return 0.0
    periods = len(nav) - 1
    growth = nav.iloc[-1] / nav.iloc[0]
    if growth <= 0:
        return -1.0
    return float(growth ** (trading_days / periods) - 1)


def annual_vol(daily_ret: pd.Series, trading_days: int = 252) -> float:
    clean = daily_ret.dropna()
    if len(clean) < 2:
        return 0.0
    return float(clean.std(ddof=1) * np.sqrt(trading_days))


def sharpe(daily_ret: pd.Series, rf_annual: float = 0.0, trading_days: int = 252) -> float:
    clean = daily_ret.dropna()
    if len(clean) < 2:
        return 0.0
    excess = clean - rf_annual / trading_days
    std = excess.std(ddof=1)
    if std == 0 or np.isnan(std):
        return 0.0
    return float(excess.mean() / std * np.sqrt(trading_days))


def max_drawdown(nav: pd.Series) -> float:
    """最大回撤，返回负数（-0.25 表示回撤 25%）。"""
    if len(nav) < 2:
        return 0.0
    running_max = nav.cummax()
    drawdown = nav / running_max - 1.0
    return float(drawdown.min())


def drawdown_series(nav: pd.Series) -> pd.Series:
    if len(nav) < 1:
        return nav
    return nav / nav.cummax() - 1.0


def calmar(nav: pd.Series, trading_days: int = 252) -> float:
    mdd = abs(max_drawdown(nav))
    if mdd < 1e-9:
        return 0.0
    return float(annual_return(nav, trading_days) / mdd)


def win_rate(daily_ret: pd.Series) -> float:
    clean = daily_ret.dropna()
    if len(clean) == 0:
        return 0.0
    return float((clean > 0).mean())


def t_stat(daily_ret: pd.Series) -> float:
    """日收益均值的 t 统计量（检验是否显著异于 0）。"""
    clean = daily_ret.dropna()
    if len(clean) < 3:
        return 0.0
    std = clean.std(ddof=1)
    if std == 0 or np.isnan(std):
        return 0.0
    return float(clean.mean() / (std / np.sqrt(len(clean))))


def information_ratio(excess_ret: pd.Series, trading_days: int = 252) -> float:
    clean = excess_ret.dropna()
    if len(clean) < 2:
        return 0.0
    std = clean.std(ddof=1)
    if std == 0 or np.isnan(std):
        return 0.0
    return float(clean.mean() / std * np.sqrt(trading_days))


def benchmark_window(
    daily_ret: pd.Series,
    benchmark_ret: pd.Series | None,
) -> tuple[pd.Series, pd.Series, int]:
    """把基准收益率裁到「策略与基准都有数据」的共同窗口。

    2026-12-04（五问 B1/B2）：这里原来是
    ``benchmark_nav.pct_change().reindex(daily_ret.index).fillna(0.0)``。
    基准没覆盖的日子被当成「基准零收益」，而策略那天的真实涨跌照算，于是超额
    凭空多出一块；同时 ``bench_ann`` 用的是基准全窗口、``excess_annual`` 却拿
    策略窗口去减 —— 两处偏差同向，且全程无告警。

    实测（25% 缺口，200 天里缺 50 天）：IR 从 -2.020 变成 -1.510（差 0.51），
    超额年化虚高 12.47 个百分点。这与 ``qdesk/data/index_data.py`` 里
    ``trim_to()`` 的 docstring 记的教训是同一条，此处只是把它落进活路径。

    返回 ``(excess_ret, bench_ret_common, common_days)``：前两者等长、无 NaN，
    共同窗口之外的日子整段丢弃，绝不补 0。
    """
    if benchmark_ret is None:
        return pd.Series(dtype=float), pd.Series(dtype=float), 0
    bench = benchmark_ret.reindex(daily_ret.index)
    both = daily_ret.notna() & bench.notna()
    common_days = int(both.sum())
    excess = (daily_ret - bench)[both]
    return excess, bench[both], common_days


def summarize(
    nav: pd.Series,
    daily_ret: pd.Series,
    *,
    benchmark_nav: pd.Series | None = None,
    benchmark_ret: pd.Series | None = None,
    turnover: pd.Series | None = None,
    trading_days: int = 252,
) -> dict:
    """把所有指标折成一个 dict（前端/报告直接用）。

    ``benchmark_ret`` 优先（已按日期对齐、未覆盖处为 NaN）；只给
    ``benchmark_nav`` 时按 ``pct_change`` 反推，同样不补 0。
    """
    ann = annual_return(nav, trading_days)
    vol = annual_vol(daily_ret, trading_days)
    if benchmark_ret is None and benchmark_nav is not None:
        benchmark_ret = benchmark_nav.pct_change(fill_method=None)
    excess, bench_common, common_days = benchmark_window(daily_ret, benchmark_ret)
    bench_ann = None
    if len(bench_common) >= 2:
        bench_ann = annual_return((1 + bench_common).cumprod(), trading_days)

    result = {
        "total_return": round(total_return(nav), 4),
        "annual_return": round(ann, 4),
        "annual_vol": round(vol, 4),
        "sharpe": round(sharpe(daily_ret, trading_days=trading_days), 3),
        "max_drawdown": round(max_drawdown(nav), 4),
        "calmar": round(calmar(nav, trading_days), 3),
        "win_rate": round(win_rate(daily_ret), 4),
        "t_stat": round(t_stat(daily_ret), 3),
        "days": int(len(daily_ret.dropna())),
        "start": str(nav.index[0].date()) if len(nav) else None,
        "end": str(nav.index[-1].date()) if len(nav) else None,
    }
    if turnover is not None and len(turnover.dropna()) > 0:
        # 平均单边换手率（按调仓日计）与年化成本拖累
        result["avg_turnover"] = round(float(turnover.dropna().mean()), 4)
        result["annual_turnover"] = round(
            float(turnover.dropna().mean() * trading_days / max(1, len(turnover.dropna())))
            * len(turnover.dropna()) / trading_days * trading_days, 4
        )
    if bench_ann is not None:
        result["benchmark_annual"] = round(bench_ann, 4)
        # ann 是策略全窗口、bench_ann 是共同窗口 —— 两者不一致时宁可给 NaN，
        # 也不拿两个长度不同的窗口相减（B2）。
        same_window = int(len(daily_ret.dropna())) == common_days
        result["excess_annual"] = round(ann - bench_ann, 4) if same_window else None
    if common_days >= 2:
        result["information_ratio"] = round(information_ratio(excess, trading_days), 3)
    # 覆盖率要显式写出来：改之前这两处缺口是静默的，报告里看不出来。
    result["benchmark_days"] = int(benchmark_ret.notna().sum()) if benchmark_ret is not None else 0
    result["common_days"] = common_days
    return result
