"""用唯一通过样本外检验的因子，产出「今天该买什么」的下单清单。

因子：S4_turn = -(ts_mean(turnover, 20))
  经济理由：高换手代表分歧与注意力驱动的过度交易，未来收益被高估后回吐；
            低换手票被忽视，定价不足。做多低换手。
  它为什么是唯一活下来的：两段检验 0.61→0.84、三段 0.86/0.14/0.84，
            三段里 3 段夏普为正、2 段跑赢同期沪深300；IC 在 7 年里稳定在
            0.088~0.099（区间宽度只有 0.011）。
  代价：年化只有 6.9%，最大回撤 -18.9%。这是一条**低波动、低换手、低预期**
            的路线，不是高收益策略。

纪律（写在这里，每次跑都照做）
------------------------------
1. **只用这一个因子。** 加别的因子会同时推高试验数（DSR 门槛上升）
   且实测组合反而降夏普（S3 与 S4 的 IC 相关 0.85，S3 已被三段检验证伪）。
2. **池 = 中位成交额 ≥ 5000 万的绝对流动性门槛**（2746 只）。不用"排名前N"：
   实测排名池比指数差 6.5pp/年，会把池子的亏损记到信号头上。
3. **20 日调仓**，与注册表的 horizon/rebalance_days 一致。不做日内、不做择时。
4. **先看有没有持仓，再算清单。** 首次运行没有 current_weights 时，
   清单全是 BUY，此时必须提醒用户"这只是建仓清单，不是加仓"。
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from ..backtest import engine as bt
from ..config import CONFIG
from ..data.store import MarketPanel
from ..factors import engine as fe
from . import daily, fast_ic, panel_io
from .run_all_market import liquid_pool

LONG = Path("cache/panel_all.parquet")
REG = Path("signals/registry.jsonl")
KEY = "S4_turn"

# 实盘规则：比回测更保守
LIVE_RULES = {
    "top_frac": 0.20,
    "max_names": 20,
    "min_names": 5,
    "single_cap": 0.08,          # 回测 0.10 → 实盘 0.08，单票风险再压
    "max_one_way_turnover": 0.30,
    "min_amount_yi": 0.5,
    "max_position_total": 0.90,
}


def latest_scores(panel: MarketPanel, key: str = KEY, expr: str | None = None,
                  sign: int = 1) -> pd.Series:
    fr = fe.compute(expr, panel, standardize=True)
    z = fr.values * sign
    return z.iloc[-1]


def main(as_of: str | None = None, cash: float = 1_000_000.0,
         holdings: str | None = None, out: str = "out/plan_latest.json",
         allow_full_build: bool = False) -> dict:
    reg = {json.loads(l)["key"]: json.loads(l)
           for l in REG.read_text(encoding="utf-8").splitlines() if l.strip()}
    s = reg[key := KEY]

    long = pd.read_parquet(LONG)
    if as_of:
        long = long[long["date"] <= pd.Timestamp(as_of)]
    long = long[long["date"] >= "2019-01-01"]
    panel = MarketPanel(long, CONFIG.data)
    wide = panel_io.wide_dict(panel, allow_missing=True)
    mask = liquid_pool(wide, threshold=5e7, lookback=60)
    del wide

    last = pd.Timestamp(panel.dates[-1])
    # 当天池：只保留最后一根仍在池内的票
    in_pool = mask.loc[last]
    codes = [c for c in in_pool.index if bool(in_pool.get(c, False))]
    print(f"数据截至 {last.date()}，当日池内 {len(codes)} 只", flush=True)

    fr = fe.compute(s["expression"], panel, standardize=True)
    z = (fr.values * s["sign"]).loc[:, [c for c in fr.values.columns if c in codes]]
    scores = z.iloc[-1].dropna()
    print(f"有效打分 {len(scores)} 只（区间 {scores.min():+.2f} ~ {scores.max():+.2f}）", flush=True)

    cur = None
    if holdings:
        cur = pd.Series(json.loads(Path(holdings).read_text()), dtype=float)
        print(f"读入现有持仓 {len(cur)} 只，权重合计 {cur.sum():.3f}", flush=True)

    risk = daily.risk_snapshot(panel)
    rules = dict(LIVE_RULES)
    if allow_full_build and cur is None:
        # 首次建仓允许一次到位：换手上限本来是为「增量调仓」设的，
        # 用它卡建仓会让人只买入 60% 仓位，与实际意图不符。
        rules["max_one_way_turnover"] = 1.0
    plan = daily.build_plan(panel, scores, current_weights=cur,
                            nav_total=cash, rules=rules, risk=risk)

    # 补名称：面板长表里没带 name，从 sina_all 补，否则清单里显示的是代码
    names = {}
    try:
        u = pd.read_parquet("cache/universe/sina_all.parquet")
        names = dict(zip(u["code"].astype(str), u["name"].astype(str)))
    except Exception:  # noqa: BLE001
        pass
    for o in plan.orders:
        if o.name in names:
            o.name = names[o.name]

    if cur is None:
        plan.notes.append(
            "★ 本次未提供现有持仓（--holdings），清单中所有 BUY 都是「建仓」，"
            "不是「加仓」。若账户已有持仓，必须先用 --holdings 传入，否则会重复买入。"
        )
    # 若当日不在调仓节奏上，提示
    plan.notes.append(
        f"本因子注册为 {s['rebalance_days']} 日调仓；若距上次调仓不足 "
        f"{s['rebalance_days']} 个交易日，应**继续持有**而非照抄本清单。"
    )

    md = daily.render_markdown(plan)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(plan.to_dict(), ensure_ascii=False, indent=2),
                         encoding="utf-8")
    md_path = Path(out).with_suffix(".md")
    md_path.write_text(md, encoding="utf-8")
    print("\n" + md)
    print(f"\n→ {out}\n→ {md_path}")
    return plan.to_dict()


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--as-of", default=None)
    ap.add_argument("--cash", type=float, default=1_000_000.0)
    ap.add_argument("--holdings", default=None, help="JSON 文件：{code: weight}")
    ap.add_argument("--out", default="out/plan_latest.json")
    ap.add_argument("--allow-full-build", action="store_true",
                    help="首次建仓时放开换手上限（默认受 30% 限制，只能建到 60%% 仓位）")
    a = ap.parse_args()
    main(a.as_of, a.cash, a.holdings, a.out, a.allow_full_build)