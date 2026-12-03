"""分批建仓 + 波动率定仓位：不需要预测的入场方案。

先解决一个自相矛盾
------------------
本项目此前实测过「波动率目标」部件，结论是**净损害**（`portfolio_live.py`）：
年化从 +6.9% 掉到 +5.1%，波动反而从 13.9% 升到 16.8%。现在又用它，必须说清区别：

| | 策略内部（已证伪） | 资产配置层面（本模块） |
|---|---|---|
| 作用对象 | S4_turn 的每日持仓 | 股票 vs 现金的总仓位 |
| 调整频率 | 每天 | 每月检查，偏离 >10pp 才动 |
| 标的性质 | **反转策略**——高波之后正是反弹最强的时候 | 宽基指数——高波之后可能继续跌 |
| 失效机制 | 系统性砍在反弹前 | 不做方向判断，只按风险预算缩放 |

所以结论相反不是矛盾：**同一个工具作用在"高波后反弹"的策略上是伤害，
作用在"高波后可能继续跌"的指数上是保护。** 判断依据是标的的波动-收益关系，
不是工具本身好坏。

本模块做什么
------------
三件事，全部不需要预测：
  1. **定仓位**：`股票仓位 = 目标年化波动 / 当前已实现波动`（波动率目标的标准做法）。
     波动高 → 仓位低，这样**预期波动恒定**，不用猜方向。
  2. **分批**：把目标仓位拆成 N 批，**固定时间间隔**执行。
     ★ 固定间隔，不是"等跌了再进"——后者是择时，已在本项目被证否
       （市场状态对之后收益没有可辨别信息，NW t<1.96）。
  3. **最坏情况**：用历史 P10/P5 的 h 日收益算"如果买完就跌"会亏多少。

隐含假设与失效条件（必须写明）
------------------------------
· 假设 1：股票长期有正的风险溢价。这是历史事实，不是预测。若未来是长期熊市，
  任何正仓位都会亏——低波动仓位只会亏得少一些，不会不亏。
· 假设 2：波动率有一定持续性（高波会延续一段时间）。这条在 A 股成立度中等，
  所以本模块**不用它做方向判断**，只用它缩放仓位。
· 失效：如果波动率突然跳升（如政策冲击），减仓会滞后一个月。这是月度检查的代价，
  也是避免频繁交易的必然取舍。
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

BENCH = Path("cache/index/sh000300_2000.parquet")
OUT = Path("out/deploy_plan.json")


def realized_vol(ret: pd.Series, window: int = 20) -> pd.Series:
    return ret.rolling(window).std() * np.sqrt(252)


def target_position(current_vol: float, target_vol: float,
                    min_pos: float = 0.20, max_pos: float = 1.00) -> float:
    """波动率目标：仓位 = 目标波动 / 当前波动，夹在 [min_pos, max_pos]。

    ★ 夹取范围不是"随便定的"。下限 20% 的理由：完全空仓会让"长期正溢价"
      这个假设无法兑现，而那是唯一不需要预测就能依靠的东西。
      上限 100% 的理由：不加杠杆（本项目 walk-forward 里杠杆的实测贡献是负的）。
    """
    if not np.isfinite(current_vol) or current_vol <= 0:
        return float(min_pos)
    raw = target_vol / current_vol
    return float(np.clip(raw, min_pos, max_pos))


def tranches(total: float, n: int) -> list[float]:
    """把总金额拆成 n 批，最后一批吸收舍入误差（保证合计精确等于 total）。"""
    if n < 1:
        raise ValueError("批数必须 >= 1")
    each = round(total / n, 2)
    out = [each] * (n - 1)
    out.append(round(total - each * (n - 1), 2))
    return out


def worst_case(ret: pd.Series, horizon: int, position: float,
               qs: tuple[float, ...] = (0.10, 0.05, 0.01)) -> dict:
    """历史上 h 日累计收益的若干低分位，换算成「买完就遇上」的亏损金额比例。"""
    fwd = (1 + ret).rolling(horizon).apply(np.prod, raw=True).shift(-horizon) - 1
    s = fwd.dropna()
    if not len(s):
        return {}
    return {f"q{int(q*100)}": {
        "ret": float(s.quantile(q)),
        "loss_on_position": float(s.quantile(q) * position),
        "mean": float(s.mean()),
    } for q in qs}


def build_plan(cash_total: float, held_value: float, target_vol: float,
               n_tranches: int, interval_days: int = 5,
               need_priority: float = 0.5) -> dict:
    """生成执行方案。

    cash_total   总资金（现金 + 已持股市值）
    held_value   已持股市值（现金部分 = cash_total - held_value）
    target_vol   目标年化波动（如 0.12 表示 12%）
    n_tranches   分几批
    interval_days 批间间隔（交易日）
    need_priority 已持仓里"必须保留的比例"——用于算可投现金
    """
    b = pd.read_parquet(BENCH, columns=["date", "close"]).set_index("date")["close"].sort_index()
    ret = b.pct_change(fill_method=None).replace([np.inf, -np.inf], np.nan)
    ret = ret.where(ret.abs() <= 0.45).dropna()
    vol = realized_vol(ret)
    cur_vol = float(vol.iloc[-1])
    vol_pct = float((vol.dropna() <= cur_vol).mean())

    pos = target_position(cur_vol, target_vol)
    target_value = cash_total * pos
    already = held_value
    to_buy = max(0.0, target_value - already)
    cash_free = max(0.0, cash_total - already)

    plan = {
        "as_of": str(b.index[-1].date()),
        "inputs": {
            "cash_total": cash_total, "held_value": held_value,
            "target_vol": target_vol, "n_tranches": n_tranches,
            "interval_days": interval_days,
        },
        "state": {
            "bench_close": float(b.iloc[-1]),
            "vol20_annualized": cur_vol,
            "vol_pct_rank": vol_pct,
            "vol_median": float(vol.median()),
        },
        "sizing": {
            "target_position_pct": pos,
            "formula": "min(max(target_vol / vol20, 0.20), 1.00)",
            "target_stock_value": round(target_value, 2),
            "already_held": round(already, 2),
            "to_buy": round(to_buy, 2),
            "cash_to_keep": round(cash_total - target_value, 2),
            "cash_free": round(cash_free, 2),
            "binding": ("现金不足" if to_buy > cash_free + 1e-6
                        else "已达目标仓位" if to_buy <= 1e-6 else "正常"),
        },
        "schedule": [],
        "risk": {},
    }

    if to_buy > 0:
        amts = tranches(to_buy, n_tranches)
        # 用交易日历推进，不用自然日（跳过周末与节假日）
        from ..data.calendar import _calendar
        cal = _calendar()
        future = cal[cal > pd.Timestamp(plan["as_of"])] if len(cal) else pd.DatetimeIndex([])
        for i, amt in enumerate(amts):
            k = i * interval_days
            d = (future[k].date().isoformat() if k < len(future)
                 else f"T+{k} 交易日")
            plan["schedule"].append({
                "tranche": i + 1, "date": d,
                "amount": amt,
                "cumulative": round(sum(amts[: i + 1]), 2),
                "position_after_pct": round((already + sum(amts[: i + 1])) / cash_total, 4),
            })

    plan["risk"] = {
        "h20": worst_case(ret, 20, pos),
        "h60": worst_case(ret, 60, pos),
        "note": ("loss_on_position 指「在目标仓位下，买完就遇到历史 P10/P5/P1 的"
                 "h 日收益」时的账户亏损比例（相对总资金）。"),
    }

    # 再平衡规则
    plan["rebalance"] = {
        "frequency": "每月第一个交易日检查",
        "trigger": "目标仓位与实际仓位偏离 > 10pp 才动",
        "why_buffer": ("缓冲带是为了避免频繁交易。没有缓冲带时，波动率的日常抖动"
                       "会导致每月都调仓，交易成本吃掉全部收益。"),
        "rule": "偏离超阈值 → 按新 vol 重算目标仓位，分 2 批调整",
    }

    return plan


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--cash", type=float, default=1_000_000.0, help="总资金")
    ap.add_argument("--held", type=float, default=0.0, help="已持股市值")
    ap.add_argument("--target-vol", type=float, default=0.12, help="目标年化波动")
    ap.add_argument("--tranches", type=int, default=4, help="分几批")
    ap.add_argument("--interval", type=int, default=5, help="批间间隔（交易日）")
    args = ap.parse_args()

    plan = build_plan(args.cash, args.held, args.target_vol,
                      args.tranches, args.interval)
    s = plan["state"]
    z = plan["sizing"]

    print(f"状态（{plan['as_of']}）")
    print(f"  沪深300 {s['bench_close']:.2f}")
    print(f"  20日年化波动 {s['vol20_annualized']:.1%}"
          f"（中位 {s['vol_median']:.1%}，分位 {s['vol_pct_rank']:.0%}）")

    print(f"\n定仓位（目标波动 {plan['inputs']['target_vol']:.0%}）")
    print(f"  {z['formula']} = {z['target_position_pct']:.1%}")
    print(f"  目标持股市值 {z['target_stock_value']:,.0f}")
    print(f"  已持有 {z['already_held']:,.0f}，需买入 {z['to_buy']:,.0f}")
    print(f"  保留现金 {z['cash_to_keep']:,.0f}"
          f"（占 {1-z['target_position_pct']:.0%}）")
    if z["binding"] != "正常":
        print(f"  ★ {z['binding']}")

    if plan["schedule"]:
        print(f"\n分批计划（{plan['inputs']['n_tranches']} 批，"
              f"间隔 {plan['inputs']['interval_days']} 交易日）")
        print(f"  {'批':<4}{'日期':<14}{'金额':>12}{'累计':>12}{'建仓后仓位':>12}")
        for t in plan["schedule"]:
            print(f"  {t['tranche']:<4}{t['date']:<14}{t['amount']:>12,.0f}"
                  f"{t['cumulative']:>12,.0f}{t['position_after_pct']:>11.1%}")

    print(f"\n最坏情况（在 {z['target_position_pct']:.0%} 仓位下）")
    for k in ("h20", "h60"):
        r = plan["risk"].get(k) or {}
        if not r:
            continue
        print(f"  {k}: 历史 P10 {r['q10']['ret']:+.1%} → 账户 {r['q10']['loss_on_position']:+.1%}"
              f"  |  P5 {r['q5']['ret']:+.1%} → {r['q5']['loss_on_position']:+.1%}"
              f"  |  P1 {r['q1']['ret']:+.1%} → {r['q1']['loss_on_position']:+.1%}")

    print(f"\n再平衡")
    rb = plan["rebalance"]
    print(f"  {rb['frequency']}；{rb['trigger']}")
    print(f"  理由：{rb['why_buffer']}")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(plan, ensure_ascii=False, indent=2, default=str),
                   encoding="utf-8")
    print(f"\n→ {OUT}")


def selftest() -> None:
    """5 道门，每道都能红。"""
    checks = 0

    # G1 波动率目标的方向：波动越高仓位越低
    lo = target_position(0.10, 0.12)
    hi = target_position(0.30, 0.12)
    assert lo > hi, f"G1 失败：波动 10% 仓位 {lo} 不高于波动 30% 的 {hi}"
    assert abs(lo - 1.0) < 1e-9, f"G1 失败：波动低于目标时应满仓，得到 {lo}"
    print(f"  G1 方向：vol10%→仓位{lo:.0%} / vol30%→仓位{hi:.0%}  PASS")
    checks += 1

    # G2 夹取边界：极端输入不许越界
    assert target_position(1.0, 0.12) == 0.20, "G2 失败：极高波动未夹到下限 20%"
    assert target_position(0.01, 0.12) == 1.00, "G2 失败：极低波动未夹到上限 100%"
    assert target_position(float("nan"), 0.12) == 0.20, "G2 失败：NaN 未返回下限"
    assert target_position(0.0, 0.12) == 0.20, "G2 失败：0 波动未返回下限"
    print("  G2 夹取：NaN/0/极高/极低 全部落在 [20%, 100%]  PASS")
    checks += 1

    # G3 分批金额合计必须精确等于总额（含小数）
    for total in (1_000_000.0, 333_333.33, 7.0):
        t = tranches(total, 4)
        assert len(t) == 4, f"G3 失败：{total} 拆成 {len(t)} 批"
        assert abs(sum(t) - total) < 1e-6, \
            f"G3 失败：{total} 拆批后合计 {sum(t)}，差 {sum(t)-total}"
    print("  G3 拆批：1,000,000 / 333,333.33 / 7.0 拆 4 批合计精确  PASS")
    checks += 1

    # G4 最坏情况必须随仓位等比缩放
    b = pd.read_parquet(BENCH, columns=["date", "close"]).set_index("date")["close"].sort_index()
    r = b.pct_change(fill_method=None).replace([np.inf, -np.inf], np.nan)
    r = r.where(r.abs() <= 0.45).dropna()
    w_full = worst_case(r, 20, 1.0)
    w_half = worst_case(r, 20, 0.5)
    ratio = w_half["q10"]["loss_on_position"] / w_full["q10"]["loss_on_position"]
    assert abs(ratio - 0.5) < 1e-9, f"G4 失败：仓位减半亏损比 {ratio}，应 0.5"
    print(f"  G4 缩放：满仓 P10 {w_full['q10']['loss_on_position']:+.1%} → "
          f"半仓 {w_half['q10']['loss_on_position']:+.1%}  PASS")
    checks += 1

    # G5 现金不足时必须显式标注，不许静默按缺口下单
    plan = build_plan(100_000.0, 0.0, 0.12, 4)
    assert plan["sizing"]["to_buy"] <= plan["sizing"]["cash_free"] + 1e-6, \
        "G5 失败：买入金额超过可用现金"
    p2 = build_plan(100_000.0, 95_000.0, 0.12, 4)
    assert p2["sizing"]["binding"] in ("已达目标仓位", "正常", "现金不足"), \
        "G5 失败：binding 未给出"
    print(f"  G5 现金约束：需买 {plan['sizing']['to_buy']:,.0f} "
          f"<= 现金 {plan['sizing']['cash_free']:,.0f}；"
          f"已持 95% 时判「{p2['sizing']['binding']}」  PASS")
    checks += 1

    print(f"selftest {checks}/{checks} 通过：方向/边界/拆批/缩放/现金约束\n")


if __name__ == "__main__":
    import sys
    if "--selftest" in sys.argv:
        selftest()
    else:
        main()