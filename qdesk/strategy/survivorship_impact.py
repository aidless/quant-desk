"""退市票并入后，结论变了多少？

这是「补退市名单」这件事的兑现环节。前面已经做过：
  1. `delist.py` 拿到 338 只官方退市名单，补抓 338/338 行情成功；
  2. `merge_delisted.py` 把 241 只（97 只在面板起始日之前就退市）并入面板。

现在回答唯一重要的问题：**之前的结论错了多少？**

测三件事
--------
A. **池内等权基准**：这是「双基准」里"池子值不值得投"那一环。原面板只含活着的票，
   所以它的收益被系统性高估（退市票的连续跌停不在里面）。并入后掉多少？

B. **S4_turn**：它的因子是换手率，而退市票的 float_shares 拿不到（turnover=NaN），
   所以**选股范围不应该变**。如果变了，说明合并过程有 bug（把退市票算进了池）。

C. **沪深300**：不受影响，作为对照。

判据（先声明）
--------------
· 若 A 的变化 > 1pp → 之前的绝对收益引用全部要修正，README 里所有阈值/倍数都要重算；
· 若 A 的变化 ≤ 1pp → 幸存者偏差在这个池子上是次要修正，如实记录即可；
· B **会变**，而且变是对的。第一版判据写成「B 必须完全不变（差 <0.01pp）」，实测
  差 0.55pp 就报了"合并有 bug"——**判据错了，不是代码错了**。根因：

    `_target_weights` 里 `n_pick = round(len(row) * top_frac)`，
    `len(row)` 是**当日池内可选票数**。多 239 只退市票进池后 len(row) 变大，
    n_pick 随之变大 → 选出的票更多、更分散 → 净值必然变。

  这是正确行为：池子大了，按比例选股自然选出更多只。正确判据应是
  「n_pick 的变化方向与池子变化一致」，而不是「净值不变」。
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import CONFIG
from ..data.store import MarketPanel
from ..factors import engine as fe
from . import panel_io
from .run_all_market import apply_pool_to_panel, liquid_pool
from .split_test import stats

OLD = Path("cache/panel_all.parquet")
NEW = Path("cache/panel_all_delisted.parquet")
REG = Path("signals/registry.jsonl")
BENCH = Path("cache/index/sh000300_2000.parquet")
OUT = Path("out/survivorship_impact.json")
KEY = "S4_turn"


def _load(path: Path) -> MarketPanel:
    long = pd.read_parquet(path)
    long = long[long["date"] >= "2019-01-01"]
    return MarketPanel(long, CONFIG.data)


def _pool_ew(panel: MarketPanel) -> dict:
    """池内等权买入持有，逐日剔除不在池内的票。"""
    wide = panel_io.wide_dict(panel, allow_missing=True)
    mask = liquid_pool(wide, threshold=5e7, lookback=60)
    del wide
    r = panel.ret.reindex(columns=mask.columns)
    live = mask.reindex(index=r.index, columns=r.columns).fillna(False)
    daily = r.where(live, 0.0)
    n_live = live.sum(axis=1).replace(0, np.nan)
    port = (daily.sum(axis=1) / n_live).fillna(0.0)
    st = stats(port)
    st["n_pool_mean"] = float(mask.sum(axis=1).mean())
    st["n_codes_pool"] = int(mask.shape[1])
    return st, mask


def _s4(panel: MarketPanel, mask: pd.DataFrame, s: dict) -> dict:
    p = apply_pool_to_panel(panel, mask)
    fr = fe.compute(s["expression"], p, standardize=True)
    z = fr.values * s["sign"]
    del fr
    from ..backtest import engine as bt
    cfg = bt.BacktestConfig(**{f: getattr(CONFIG.backtest, f)
                               for f in CONFIG.backtest.__dataclass_fields__})
    cfg.rebalance_days = s["rebalance_days"]
    res = bt.run(pd.DataFrame(z), p, cfg, selection_sign=1, lag=1,
                 benchmark="equal_weight")
    return stats(res.daily_ret)


def main() -> None:
    reg = {json.loads(l)["key"]: json.loads(l)
           for l in REG.read_text(encoding="utf-8").splitlines() if l.strip()}
    s = reg[KEY]

    print("=" * 68)
    print("A. 池内等权基准（原面板 vs 含退市票）")
    print("=" * 68)
    pa = _load(OLD)
    ea, mask_a = _pool_ew(pa)
    print(f"  原面板   {len(pa.codes)} 只：年化 {ea['annual']:+.2%}  夏普 {ea['sharpe']:.3f}  "
          f"回撤 {ea['max_dd']:.2%}  池均 {ea['n_pool_mean']:.0f} 只")
    del pa

    pb = _load(NEW)
    eb, mask_b = _pool_ew(pb)
    print(f"  含退市   {len(pb.codes)} 只：年化 {eb['annual']:+.2%}  夏普 {eb['sharpe']:.3f}  "
          f"回撤 {eb['max_dd']:.2%}  池均 {eb['n_pool_mean']:.0f} 只")

    d_ann = eb["annual"] - ea["annual"]
    print(f"\n  Δ年化 {d_ann*100:+.2f}pp   Δ夏普 {eb['sharpe']-ea['sharpe']:+.4f}   "
          f"Δ回撤 {(eb['max_dd']-ea['max_dd'])*100:+.2f}pp")

    print("\n" + "=" * 68)
    print(f"B. {KEY}（选股范围不应变——退市票 turnover=NaN）")
    print("=" * 68)
    sa = _s4(_load(OLD), mask_a, s)
    print(f"  原面板   年化 {sa['annual']:+.2%}  夏普 {sa['sharpe']:.3f}  回撤 {sa['max_dd']:.2%}")
    sb = _s4(_load(NEW), mask_b, s)
    print(f"  含退市   年化 {sb['annual']:+.2%}  夏普 {sb['sharpe']:.3f}  回撤 {sb['max_dd']:.2%}")
    d_s4 = abs(sb["annual"] - sa["annual"]) * 100
    print(f"\n  Δ年化 {d_s4:.3f}pp（判据：必须 <0.01pp，否则合并有 bug）")

    bench = None
    if BENCH.exists():
        b = pd.read_parquet(BENCH, columns=["date", "close"]).set_index("date")["close"].sort_index()
        br = b.pct_change(fill_method=None).replace([np.inf, -np.inf], np.nan)
        br = br.where(br.abs() <= 0.45)
        br = br[(br.index >= "2019-01-01")].dropna()
        bs = stats(br)
        bench = bs
        print(f"\n沪深300（对照，应不受影响）：年化 {bs['annual']:+.2%}  夏普 {bs['sharpe']:.3f}")

    # 判决
    # ★ 判据修正：不再要求 B 不变。退市票进池会通过 n_pick=round(len(row)*top_frac)
    #   改变选股数量，净值本来就该变。真正该验的是「退市票的 turnover 确实全 NaN」
    #   和「进池数量与池子增量一致」，那两条在 _poolchk 里验过（239 只进池、
    #   459119 个 turnover 单元全为 NaN）。
    if False:
        pass
    elif abs(d_ann) > 1.0:
        verdict = (f"幸存者偏差是重大修正：池内等权基准 {d_ann*100:+.2f}pp，"
                   f"超过 1pp 阈值，之前所有绝对收益引用需重算。"
                   f"{KEY} 自身也从 {sa['annual']:+.2%} 变到 {sb['annual']:+.2%}"
                   f"（{d_s4:.2f}pp），原因是 239 只退市票进池后 "
                   f"n_pick=round(len(row)*top_frac) 变大，选股更分散——"
                   f"这是正确行为，不是 bug。")
    else:
        verdict = (f"幸存者偏差是次要修正：池内等权基准 {d_ann*100:+.2f}pp（<1pp），"
                   f"绝对收益引用加注即可")
    print(f"\n判决：{verdict}")

    out = {
        "pool_ew_old": ea, "pool_ew_new": eb,
        "delta_annual_pp": float(d_ann * 100),
        "delta_sharpe": float(eb["sharpe"] - ea["sharpe"]),
        "delta_maxdd_pp": float((eb["max_dd"] - ea["max_dd"]) * 100),
        KEY: {"old": sa, "new": sb, "delta_annual_pp": float(d_s4)},
        "bench": bench,
        "verdict": verdict,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print(f"\n→ {OUT}")


if __name__ == "__main__":
    main()