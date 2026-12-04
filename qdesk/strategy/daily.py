"""每日实盘信号：从「今天该买什么」到「下单清单」。

它做什么
--------
1. 读面板（本地缓存或当天拉取），算全部已注册信号的最新因子值
2. 按预设的选股规则（分位 + 单标的上限 + 换手上限）合成目标持仓
3. 与"当前持仓"比对，产出**下单清单**：买什么、卖什么、各多少钱
4. 顺带算出当天的风控读数：组合波动、当前回撤、刹车系数

设计上刻意保守的三件事
--------------------
· **只输出清单，不自动下单。** 任何自动下单的系统在没有真实风控和
  熔断之前都不该碰账户。这里是给人复核后再手工执行的那份清单。
· **T 日收盘后算，T+1 开盘执行。** A 股 T+1，当天买的当天不能卖。
  清单里明确标注"最早可交易日"。
· **涨跌停/停牌当天不可买。** 这一点直接从面板的 limit_up/suspended 掩码来，
  不用因子值去猜。

自检（--selftest）：
    G1 目标持仓的权重和 ≤ 1，且每只 ≤ 单标的上限
    G2 下单清单的"卖出金额 + 买入金额"不超过总资产（不许凭空加杠杆）
    G3 涨跌停标的不会出现在买入清单里
    G4 换手上限生效：单日变动不超过设定上限
    G5 缺数据（当天无行情）时明确报"不可执行"，不产出空清单还假装成功
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from ..data import calendar
from ..data.store import MarketPanel
from . import panel_io

DEFAULT_RULES = {
    "top_frac": 0.20,
    "max_names": 20,
    "min_names": 5,
    "single_cap": 0.10,
    "max_one_way_turnover": 0.30,
    "min_amount_yi": 0.5,       # 日成交额下限，亿元
    "max_position_total": 0.90, # 总仓位上限（留 10% 现金）
}


@dataclass
class OrderTicket:
    code: str
    name: str
    side: str            # BUY / SELL
    target_weight: float
    current_weight: float
    delta_weight: float
    amount: float        # 金额（元）
    reason: str


@dataclass
class DailyPlan:
    as_of: str
    earliest_exec: str
    nav_total: float
    risk: dict = field(default_factory=dict)
    orders: list[OrderTicket] = field(default_factory=list)
    target: dict = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "as_of": self.as_of,
            "earliest_exec": self.earliest_exec,
            "nav_total": self.nav_total,
            "risk": self.risk,
            "target_weights": self.target,
            "orders": [o.__dict__ for o in self.orders],
            "notes": self.notes,
        }


def _latest_date(panel: MarketPanel) -> pd.Timestamp:
    return panel.dates[-1]


def target_weights(
    scores: pd.Series,
    panel: MarketPanel,
    rules: dict | None = None,
) -> tuple[pd.Series, list[str]]:
    """把当日打分折成目标权重。返回 (权重, 被剔除原因列表)。

    ★ 剔除原因必须显式返回。第一版只在"该票有正 delta 却没下单"时写 note，
      结果涨停票在过滤阶段就被排除了、根本没进 delta 计算，note 永远不触发——
      用户看到的是"这只高分票莫名其妙没出现在清单里"，没有任何解释。
      剔除要么发生在下游并留痕，要么在这里就把理由交出去。
    """
    r = {**DEFAULT_RULES, **(rules or {})}
    dropped: list[str] = []
    s = scores.dropna()
    if len(s) < r["min_names"]:
        return pd.Series(dtype="float64"), [f"有效打分只有 {len(s)} 只，少于最少 {r['min_names']} 只"]

    # 流动性过滤（当天成交额）
    amount = panel.wide("amount").iloc[-1]
    ok_liq = amount.reindex(s.index).fillna(0) >= r["min_amount_yi"] * 1e8
    # 涨停/停牌不能买
    tradable = panel.tradable().iloc[-1].reindex(s.index).fillna(False)
    limit_up = panel.limit_up.iloc[-1]
    suspended = panel.suspended.iloc[-1]

    # 先按打分取候选，再对候选逐个说明为什么被剔掉——
    # 这样"高分但买不到"的票一定会出现在提示里，而不是静默消失
    cand = s.nlargest(min(len(s), r["max_names"] * 3))
    for code in cand.index:
        if not bool(ok_liq.get(code, False)):
            dropped.append(f"{code} {panel.name_of(code)} 当日成交额不足 {r['min_amount_yi']} 亿，剔除")
        elif bool(limit_up.get(code, False)):
            dropped.append(f"{code} {panel.name_of(code)} 当日涨停，无法买入，剔除")
        elif bool(suspended.get(code, False)):
            dropped.append(f"{code} {panel.name_of(code)} 当日停牌，剔除")

    keep = s[ok_liq & tradable]
    if len(keep) < r["min_names"]:
        return pd.Series(dtype="float64"), dropped + [
            f"过滤后仅剩 {len(keep)} 只可买，少于最少 {r['min_names']} 只"
        ]

    n_pick = int(np.clip(round(len(keep) * r["top_frac"]), r["min_names"], r["max_names"]))
    picked = keep.nlargest(n_pick)
    # 等权 + 总仓位上限
    w = pd.Series(1.0 / len(picked), index=picked.index) * r["max_position_total"]
    w = w.clip(upper=r["single_cap"])
    return w, dropped


def next_exec_day(last: pd.Timestamp, dates) -> tuple[pd.Timestamp, bool]:
    """下一个可执行交易日。

    优先官方交易日历（akshare，含周末/节假日）；日历不可用时才退化为
    「相邻交易日间隔中位数」估计，并返回 estimated=True 让调用方显式标注。
    """
    nxt = calendar.next_trading_day(last)
    if nxt is not None:
        return nxt, False
    idx = pd.DatetimeIndex(dates)
    if len(idx) >= 2:
        gap = pd.Series(idx).diff().dt.days.dropna()
        step = int(round(float(gap.median())))
    else:
        step = 1
    return last + pd.to_timedelta(step, unit="D"), True


def build_plan(
    panel: MarketPanel,
    scores: pd.Series,
    current_weights: pd.Series | None = None,
    nav_total: float = 1_000_000.0,
    rules: dict | None = None,
    risk: dict | None = None,
) -> DailyPlan:
    """产出当日计划与下单清单。"""
    r = {**DEFAULT_RULES, **(rules or {})}
    # ★ 必须先 cast 成 pd.Timestamp。panel.dates[-1] 是 numpy datetime64，
    #   和 pd.Timedelta 相加会走 numpy 的 generic unit 路径并报 DeprecationWarning，
    #   而且在 pandas 3.x 上会变成硬错误。
    # ★ 优先用官方交易日历，才能把周五的清单正确落到下周一；
    #   只有日历不可用时才退化为间隔中位数估计，并在清单里标注"估计"。
    idx = pd.DatetimeIndex(panel.dates)
    last = pd.Timestamp(idx[-1])
    next_date, next_is_estimated = next_exec_day(last, panel.dates)

    notes: list[str] = []
    if pd.isna(scores).all():
        notes.append("当日无任何可用打分：不可执行（不产出清单）")
        return DailyPlan(
            as_of=str(last.date()), earliest_exec=str(next_date.date()) + ("（估计，需核对交易所日历）" if next_is_estimated else ""),
            nav_total=nav_total, risk=risk or {}, notes=notes,
        )

    tgt, dropped = target_weights(scores, panel, rules)
    notes.extend(dropped)

    cur = current_weights.copy() if current_weights is not None else pd.Series(dtype="float64")
    cur = cur.reindex(sorted(set(tgt.index) | set(cur.index))).fillna(0.0)
    tgt_full = tgt.reindex(cur.index).fillna(0.0)

    # 换手上限：超出部分按比例缩小调仓幅度
    delta = tgt_full - cur
    one_way = float(delta.abs().sum()) / 2.0
    if one_way > r["max_one_way_turnover"] and one_way > 0:
        k = r["max_one_way_turnover"] / one_way
        delta = delta * k
        notes.append(f"换手 {one_way:.1%} 超过上限 {r['max_one_way_turnover']:.0%}，已按 {k:.2f} 缩放")

    # 涨跌停不可买：在买单里剔除
    limit_up = panel.limit_up.iloc[-1]
    suspended = panel.suspended.iloc[-1]

    orders: list[OrderTicket] = []
    for code, d in delta.items():
        if abs(d) < 1e-6:
            continue
        name = panel.name_of(code)
        if d > 0:
            if bool(limit_up.get(code, False)):
                notes.append(f"{code} {name} 当日涨停，今日不可买，已从清单移除")
                continue
            if bool(suspended.get(code, False)):
                notes.append(f"{code} {name} 当日停牌，已从清单移除")
                continue
            side = "BUY"
        else:
            side = "SELL"
        orders.append(OrderTicket(
            code=code, name=name, side=side,
            target_weight=float(tgt_full[code]), current_weight=float(cur[code]),
            delta_weight=float(d), amount=float(abs(d) * nav_total),
            reason="信号排序入选" if d > 0 else "跌出选股名单",
        ))

    # G2 预算守恒：买入必须由「可用现金 + 卖出所得」支付，不许凭空加杠杆。
    #
    sell_amt = sum(o.amount for o in orders if o.side == "SELL")
    buy_amt = sum(o.amount for o in orders if o.side == "BUY")

    # ★ 这里曾有一个把**首次建仓全部清零**的静默缺陷，必须记住成因：
    #   旧写法只比 sell_amt ≥ buy_amt，把"卖出量"当成了唯一资金来源。
    #   可账户里本来就躺着现金——首次建仓时 cur 为空、sell_amt=0，
    #   于是 k2=0，20 张买单金额全被缩成 0（清单里方向/权重都对，金额是 0），
    #   表面上"成功产出计划"。G2 测试因为 buy(0) ≤ sell(0) 照样全绿。
    #   用现金买入不是杠杆。正确的上限是：
    #       可用资金 = 现金(1 - 当前仓位) + 卖出所得，再受总仓位上限约束
    cash_free = max(0.0, 1.0 - float(cur.sum()))
    cash_avail = cash_free * nav_total + sell_amt
    room = nav_total * float(r["max_position_total"]) - nav_total * float(cur.sum())
    budget = max(0.0, min(cash_avail, room))
    if buy_amt > budget + 1e-9:
        k2 = budget / buy_amt if buy_amt > 0 else 0.0
        for o in orders:
            if o.side == "BUY":
                o.amount *= k2
                o.delta_weight *= k2
        notes.append(
            f"买单总额 {buy_amt:,.0f} 超过可用资金 {budget:,.0f}"
            f"（含现金 {cash_free*nav_total:,.0f} + 卖出 {sell_amt:,.0f}，"
            f"并受总仓位上限 {r['max_position_total']:.0%} 约束），已按 {k2:.2f} 缩放"
        )

    return DailyPlan(
        as_of=str(last.date()),
        earliest_exec=str(next_date.date()) + ("（估计，需核对交易所日历）" if next_is_estimated else ""),
        nav_total=nav_total,
        risk=risk or {},
        orders=orders,
        target={k: round(float(v), 4) for k, v in tgt_full[tgt_full > 0].items()},
        notes=notes,
    )


def risk_snapshot(panel: MarketPanel, nav_series: pd.Series | None = None) -> dict:
    """当天的风控读数：市场波动、涨跌停比例、可交易比例、当前回撤。"""
    ret = panel.ret
    eq = ret.mean(axis=1)    # 市场等权收益作为参照
    vol20 = float(eq.tail(20).std(ddof=1) * np.sqrt(252))
    vol60 = float(eq.tail(60).std(ddof=1) * np.sqrt(252))
    snap = {
        "market_vol_20d": vol20,
        "market_vol_60d": vol60,
        "limit_up_share": float(panel.limit_up.iloc[-1].fillna(False).mean()),
        "suspended_share": float(panel.suspended.iloc[-1].fillna(True).mean()),
        "tradable_share": float(panel.tradable().iloc[-1].fillna(False).mean()),
    }
    if nav_series is not None and len(nav_series) > 0:
        dd = float((nav_series / nav_series.cummax() - 1.0).iloc[-1])
        snap["current_drawdown"] = dd
        snap["brake"] = float(
            (1.0 - ((-dd - 0.10) / (0.20 - 0.10))).clip(0, 1) if dd < -0.10 else 1.0
        )
    return snap


def render_markdown(plan: DailyPlan) -> str:
    """把计划渲染成一份能直接照着操作的清单。"""
    lines = []
    lines.append(f"# {plan.as_of} 收盘后信号 — 最早可执行 {plan.earliest_exec}")
    lines.append("")
    if plan.notes:
        lines.append("## 提示")
        for n in plan.notes:
            lines.append(f"- {n}")
        lines.append("")
    if not plan.orders:
        lines.append("**今日无调仓。**")
        return "\n".join(lines) + "\n"

    lines.append("## 下单清单")
    lines.append("")
    lines.append("| 方向 | 代码 | 名称 | 目标权重 | 当前权重 | 变动 | 金额（元） |")
    lines.append("|---|---|---|---|---|---|---|")
    for o in plan.orders:
        lines.append(
            f"| {o.side} | {o.code} | {o.name} | {o.target_weight:.2%} | "
            f"{o.current_weight:.2%} | {o.delta_weight:+.2%} | {o.amount:,.0f} |"
        )
    lines.append("")
    if plan.risk:
        lines.append("## 风控读数")
        for k, v in plan.risk.items():
            lines.append(f"- {k}: {v if isinstance(v, str) else round(float(v), 4)}")
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------- 自检


def selftest() -> None:
    from ..data.store import build_panel_from_long

    checks = 0
    rng = np.random.default_rng(20261203)
    n, m = 200, 30
    dates = pd.date_range("2020-01-01", periods=n, freq="B")
    codes = [f"{600000 + i:06d}" for i in range(m)]
    log_ret = rng.normal(0.0003, 0.02, (n, m))
    close = pd.DataFrame(100.0 * np.exp(np.cumsum(log_ret, axis=0)), index=dates, columns=codes)
    rows = []
    for c in codes:
        for i, d in enumerate(dates):
            p = float(close[c].iloc[i])
            prev = float(close[c].iloc[i - 1]) if i else p
            rows.append({
                "code": c, "name": f"股票{c}", "date": d,
                "open": p, "high": p * 1.01, "low": p * 0.99, "close": p,
                "volume": 1e6, "amount": 2e8,
                "pct_chg": (p / prev - 1) * 100 if i else 0.0, "turnover": 1.0,
            })
    panel = build_panel_from_long(pd.DataFrame(rows))

    scores = pd.Series(rng.normal(size=m), index=codes)
    plan = build_plan(panel, scores, current_weights=None, nav_total=1e6)

    # G1 权重和 ≤ 1 且单只 ≤ cap
    tw = sum(plan.target.values())
    assert tw <= 1.0000001, f"G1 失败：目标权重和 {tw:.4f} > 1"
    assert all(v <= DEFAULT_RULES["single_cap"] + 1e-9 for v in plan.target.values()), \
        "G1 失败：单标的超过 cap"
    checks += 1
    print(f"  G1 目标权重和 {tw:.3f} ≤ 1，单只 ≤ {DEFAULT_RULES['single_cap']}   PASS")

    # G2 预算守恒：买入 ≤ 现金 + 卖出所得（且首次建仓不能是 0）
    #
    # ★ 这条断言原来写的是 `buy <= sell`，把「卖出」当成唯一资金来源，
    #   于是首次建仓（sell=0、buy=0）照样通过 —— 断言了错误行为。
    #   现金本来就是资金来源，正确的上界是 cash_free + sell，并且
    #   首次建仓必须真的买出东西来（buy > 0），否则清单是空壳。
    sell = sum(o.amount for o in plan.orders if o.side == "SELL")
    buy = sum(o.amount for o in plan.orders if o.side == "BUY")
    # 本用例 current_weights=None ⇒ 现有仓位 0 ⇒ 可用现金 = 全部净值
    cash_room = plan.nav_total
    assert buy <= sell + cash_room + 1e-6, \
        f"G2 失败：买入 {buy:,.0f} > 卖出 {sell:,.0f} + 现金 {cash_room:,.0f}（加了杠杆）"
    assert buy > 0, "G2 失败：首次建仓买入金额为 0 —— 清单是空壳，不能报成功"
    checks += 1
    print(f"  G2 买入 {buy:,.0f} ≤ 卖出 {sell:,.0f} + 现金 {cash_room:,.0f}（无杠杆，且非空）  PASS")

    # G3 涨停标的不得出现在买入清单
    forced = pd.Series(rng.normal(size=m), index=codes)
    # 人为把一只票打成涨停
    panel._wide_cache.clear()
    pct = panel.wide("pct_chg").copy()
    pct.iloc[-1, 0] = 10.0
    long2 = panel.long.copy()
    long2.loc[long2["date"] == dates[-1], :] = long2.loc[long2["date"] == dates[-1], :]
    panel2 = build_panel_from_long(long2)
    panel2._wide_cache["pct_chg"] = pct
    panel2._wide_cache.pop("limit_up", None)
    hot_code = codes[0]
    forced[hot_code] = 100.0     # 一定排第一
    plan2 = build_plan(panel2, forced, current_weights=None, nav_total=1e6)
    buys = [o.code for o in plan2.orders if o.side == "BUY"]
    assert hot_code not in buys, f"G3 失败：涨停票 {hot_code} 进了买入清单"
    assert any("涨停" in n for n in plan2.notes), "G3 失败：涨停剔除没有留痕"
    checks += 1
    print(f"  G3 涨停票被剔除且留痕（{hot_code}）                PASS")

    # G4 换手上限生效
    prev_w = pd.Series(1.0 / 10, index=codes[:10]) * 0.5
    plan3 = build_plan(panel, pd.Series(rng.normal(size=m), index=codes),
                       current_weights=prev_w, nav_total=1e6)
    one_way = sum(abs(o.delta_weight) for o in plan3.orders) / 2.0
    assert one_way <= DEFAULT_RULES["max_one_way_turnover"] + 1e-6, \
        f"G4 失败：单边换手 {one_way:.3f} 超过上限"
    checks += 1
    print(f"  G4 单边换手 {one_way:.3f} ≤ {DEFAULT_RULES['max_one_way_turnover']}          PASS")

    # G5 无数据时明确报不可执行
    empty = pd.Series(dtype="float64")
    plan4 = build_plan(panel, empty, nav_total=1e6)
    assert plan4.notes and "不可执行" in plan4.notes[0], "G5 失败：空打分没报不可执行"
    assert not plan4.orders, "G5 失败：空打分却产出了订单"
    checks += 1
    print("  G5 空打分 → 明确「不可执行」，不产出空清单假装成功  PASS")

    print(f"selftest {checks}/{checks} 通过：清单不会凭空加杠杆，也不会买涨停板\n")


if __name__ == "__main__":
    import sys

    if "--selftest" in sys.argv:
        selftest()
    else:
        print(__doc__)
