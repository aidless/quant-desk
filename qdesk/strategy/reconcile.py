"""把两套回测实现对齐：同一份因子、同一份面板，逐项比净值。

为什么必须做
------------
池化修好后（bug C 已修），同一段行情里我有两个互相矛盾的数字：

    回测引擎 bt.run()          S1_rev5 年化 **-34.7%**，回撤 **-97.1%**
    诊断脚本 run_weighted()    同一信号 年化 **-1.8%**（毛）

两者用的面板、信号、成本参数都一样。差 33 个百分点不能靠"挑一个更可信的"了事，
必须定位到具体的那一行。否则后面每条信号是死是活都无从判断。

比对项
------
1. 选出的票是否一致（逐调仓日算交集大小）
2. 目标权重是否一致（最大绝对差）
3. 日收益序列是否一致（最大绝对差、相关系数）
4. 成本项是否一致

任何一项对不上，就打印第一个分歧日与当时的具体数值。
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import CONFIG
from ..data.store import MarketPanel
from ..factors import engine as fe
from ..backtest import engine as bt
from . import panel_io
from .run_all_market import apply_pool_to_panel, apply_pool_to_wide, dynamic_pool, load_panel
from .diag_pool import _ann, _nav_from_ret, run_weighted

OUT = Path("out/reconcile.json")


def main() -> None:
    cfg = CONFIG.backtest
    cost_bp = cfg.commission_bp * 2 + cfg.slippage_bp * 2 + (cfg.stamp_bp * 0.5)

    panel0 = load_panel("2019-01-01", None)
    wide0 = panel_io.wide_dict(panel0, allow_missing=True)
    mask = dynamic_pool(wide0, top_n=300, lookback=60)
    panel = apply_pool_to_panel(panel0, mask)
    print(f"池内 {len(panel.codes)} 只 × {len(panel.dates)} 日", flush=True)

    expr = "-(close / delay(close, 5) - 1)"
    fr = fe.compute(expr, panel, standardize=True)
    factor = fr.values
    print(f"因子 {expr}：有效值 {int(factor.notna().sum().sum()):,}", flush=True)

    # ---------- 引擎侧：目标权重 ----------
    cfg2 = bt.BacktestConfig(**{**{k: getattr(cfg, k) for k in cfg.__dataclass_fields__}})
    cfg2.rebalance_days = 5
    tw_engine = bt._target_weights(factor, panel, cfg2, selection_sign=1)

    # ---------- 诊断侧：目标权重（复刻 diag_pool 的写法）----------
    dates = panel.dates
    codes = factor.columns
    rb = dates[::5]
    ranked = (factor * 1).rank(axis=1, pct=True)
    trad = panel.tradable(cfg.min_amount)
    w_diag = pd.DataFrame(np.nan, index=dates, columns=codes)
    for d in rb:
        r = ranked.loc[d].dropna()
        if len(r) == 0:
            continue
        t = trad.loc[d].reindex(r.index).fillna(False).astype(bool)
        r = r[t]
        if len(r) < cfg.min_holdings:
            continue
        n_pick = int(np.clip(round(len(r) * cfg.top_frac), cfg.min_holdings, cfg.max_holdings))
        pick = r.nlargest(min(n_pick, len(r))).index
        w_diag.loc[d, :] = 0.0
        w_diag.loc[d, pick] = 1.0 / len(pick)

    # ---------- 比对目标权重 ----------
    diffs = []
    for d in rb:
        a = tw_engine.loc[d][tw_engine.loc[d].fillna(0) > 0].index
        b = w_diag.loc[d][w_diag.loc[d].fillna(0) > 0].index
        if len(a) or len(b):
            diffs.append({"date": str(d.date()), "n_engine": len(a), "n_diag": len(b),
                          "n_common": len(set(a) & set(b))})
    n_eng = [x["n_engine"] for x in diffs]
    n_dg = [x["n_diag"] for x in diffs]
    common = [x["n_common"] for x in diffs]
    print(f"\n目标权重选票：引擎 avg {np.mean(n_eng):.1f} 只 / 诊断 avg {np.mean(n_dg):.1f} 只 / "
          f"交集 avg {np.mean(common):.1f} 只", flush=True)
    first_bad = next((x for x in diffs if x["n_common"] < min(x["n_engine"], x["n_diag"])), None)
    if first_bad:
        print(f"首个分歧调仓日 {first_bad}", flush=True)

    # ---------- 两套实现跑同一因子 ----------
    res = bt.run(factor, panel, cfg2, selection_sign=1, lag=1, benchmark="equal_weight")
    mine = run_weighted(panel, w_diag, cost_bp)

    print(f"\n引擎 bt.run()     毛 {res.metrics.get('gross_annual'):+.1%}  "
          f"净 {res.metrics.get('annual_return'):+.1%}  "
          f"换手 {res.turnover.mean():.3f}", flush=True)
    print(f"诊断 run_weighted 毛 {mine['ann_gross']:+.1%}  "
          f"净 {mine['ann_net']:+.1%}  换手 {mine['avg_turnover']:.3f}", flush=True)

    # 逐日对比：把诊断权重喂进引擎的同一套净值算法
    r_eng = res.daily_ret.reindex(panel.dates)
    r_mine = mine["net_ret"].reindex(panel.dates)
    both = pd.concat([r_eng.rename("eng"), r_mine.rename("mine")], axis=1).dropna()
    if len(both):
        d = (both["eng"] - both["mine"]).abs()
        print(f"\n逐日净收益：共同 {len(both)} 天  最大差 {d.max():.6f}  "
              f"相关 {both.corr().iloc[0, 1]:.4f}", flush=True)
        if len(both):
            worst = d.idxmax()
            print(f"最大分歧日 {worst.date()}：引擎 {both.loc[worst,'eng']:+.6f} / "
                  f"诊断 {both.loc[worst,'mine']:+.6f}", flush=True)

    # 权重之和的演化（引擎侧）
    eff = tw_engine.fillna(0.0).ffill().shift(1).ffill()
    ssum = eff.sum(axis=1)
    print(f"\n引擎侧生效权重之和：min {ssum.min():.3f} max {ssum.max():.3f} "
          f"mean {ssum.mean():.3f}", flush=True)
    mine_eff = w_diag.fillna(0.0).ffill().shift(1).ffill()
    msum = mine_eff.sum(axis=1)
    print(f"诊断侧生效权重之和：min {msum.min():.3f} max {msum.max():.3f} "
          f"mean {msum.mean():.3f}", flush=True)

    # 持仓只数演化
    n_hold_eng = (eff > 1e-9).sum(axis=1)
    n_hold_diag = (mine_eff > 1e-9).sum(axis=1)
    print(f"引擎侧持仓只数：mean {n_hold_eng.mean():.1f} max {n_hold_eng.max()}", flush=True)
    print(f"诊断侧持仓只数：mean {n_hold_diag.mean():.1f} max {n_hold_diag.max()}", flush=True)

    out = {
        "expr": expr,
        "engine": {"gross": res.metrics.get("gross_annual"),
                   "net": res.metrics.get("annual_return"),
                   "turnover": float(res.turnover.mean()),
                   "max_dd": res.metrics.get("max_drawdown")},
        "diag": {"gross": mine["ann_gross"], "net": mine["ann_net"],
                 "turnover": mine["avg_turnover"]},
        "select_overlap": {"mean_engine": float(np.mean(n_eng)),
                           "mean_diag": float(np.mean(n_dg)),
                           "mean_common": float(np.mean(common))},
        "weight_sum_engine": {"min": float(ssum.min()), "max": float(ssum.max())},
        "weight_sum_diag": {"min": float(msum.min()), "max": float(msum.max())},
        "daily_max_diff": float(d.max()) if len(both) else None,
    }
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n→ {OUT}")


if __name__ == "__main__":
    main()
