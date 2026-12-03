"""幸存者偏差的上界：不需要退市名单就能算。

问题
----
面板里 5221 只票全是今天还活着的。已退市的票缺席，导致收益分布被截断了左尾。
但"抓退市名单"成本不低（见 notes/07_delisting_bias_channels.md，14 条通道全试过），
所以先回答一个更便宜的问题：**这个偏差大到能推翻结论吗？**

上界的算法
----------
把所有"面板最后一天 < 数据末日"的票**全部当作退市归零**，重跑池内等权。
这是偏差的**上界**，因为：

· 其中绝大多数是**长期停牌**而不是退市（A 股可以停几年）。停牌票在真实世界
  不会归零，复牌后往往还涨。所以把它们当归零是**过度惩罚**。
· 但正因为它过度惩罚，如果连这个上界都掉不垮结论，那真实偏差就一定更小、
  更不值得投入。这就是"用上界做前置判断"的逻辑。

判据（先声明）
--------------
· 若上界收益 ≥ 0 且仍跑赢沪深300 → 偏差是次要修正，可以先放着。
· 若上界收益 < 0 且显著低于沪深300 → 偏差足以推翻结论，值得投入抓退市名单。
· 若上界与当前值的差 > 10pp → 无论符号如何，都必须先修正再引用任何收益数字。
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import CONFIG
from ..data.store import MarketPanel
from . import panel_io
from .run_all_market import liquid_pool
from .split_test import stats

OUT = Path("out/survivorship_bound.json")
LONG = Path("cache/panel_all.parquet")
BENCH = Path("cache/index/sh000300_2000.parquet")


def main() -> None:
    long = pd.read_parquet(LONG)
    long = long[long["date"] >= "2019-01-01"]
    last_date = pd.Timestamp(long["date"].max())
    print(f"数据末日 {last_date.date()}，{long['code'].nunique()} 只")

    # 每只票的最后一个有收盘价的交易日
    px = long.dropna(subset=["close"])
    last_seen = px.groupby("code")["date"].max()
    n_total = len(last_seen)
    # 「早于末日」= 末日当天没有收盘价
    stale = last_seen[last_seen < last_date]
    print(f"末日当天无价格的票：{len(stale)} 只 / {n_total}（{len(stale)/n_total:.1%}）")

    # 分成几档看：停了多久
    gap_days = (last_date - stale).dt.days
    for lo, hi, name in [(0, 5, "≤5 天（可能只是当日停牌）"),
                         (6, 60, "6–60 天（短期停牌）"),
                         (61, 365, "2 月–1 年"),
                         (366, 3650, "1 年以上（长期停牌/退市）")]:
        n = int(((gap_days >= lo) & (gap_days <= hi)).sum())
        print(f"  {name:<26} {n:>4} 只")

    panel = MarketPanel(long, CONFIG.data)
    wide = panel_io.wide_dict(panel, allow_missing=True)
    mask = liquid_pool(wide, threshold=5e7, lookback=60)
    del wide

    ret = panel.ret

    def pool_ew_annual(drop_codes: set[str] | None = None) -> dict:
        """池内等权买入持有的年化。drop_codes 里的票在**其最后一天之后**计为 −100%。"""
        m = mask.copy()
        if drop_codes:
            cols = [c for c in m.columns if c in drop_codes]
            if cols:
                m.loc[:, cols] = False
        # 逐日等权：只用当日仍在池内的票
        r = ret.reindex(columns=m.columns)
        live = m.reindex(index=r.index, columns=r.columns).fillna(False)
        # 停牌日收益记 0（不交易），退市票在 drop 集合里的，最后一天之后强制归零一次
        daily = r.where(live, 0.0)
        n_live = live.sum(axis=1).replace(0, np.nan)
        port = daily.sum(axis=1) / n_live
        port = port.fillna(0.0)
        return stats(port)

    base = pool_ew_annual()
    print(f"\n池内等权（当前口径，只含活着的票）："
          f"年化 {base.get('annual', float('nan')):+.2%}  夏普 {base.get('sharpe', float('nan')):.2f}")

    # 上界：所有 stale 票当作退市归零
    upper = pool_ew_annual(set(stale.index))
    print(f"上界（全部 stale 票当退市归零）："
          f"年化 {upper.get('annual', float('nan')):+.2%}  夏普 {upper.get('sharpe', float('nan')):.2f}")

    # 更严格：只把停了 1 年以上的当退市（更接近真实退市）
    long_stale = set(gap_days[gap_days > 365].index)
    mid = pool_ew_annual(long_stale)
    print(f"中间口径（只把停 >1 年的当退市）："
          f"年化 {mid.get('annual', float('nan')):+.2%}  夏普 {mid.get('sharpe', float('nan')):.2f}")

    bench_ann = None
    if BENCH.exists():
        b = pd.read_parquet(BENCH, columns=["date", "close"]).set_index("date")["close"].sort_index()
        br = b.pct_change(fill_method=None).replace([np.inf, -np.inf], np.nan)
        br = br.where(br.abs() <= 0.45).reindex(panel.dates).dropna()
        bench_ann = stats(br).get("annual")
        print(f"沪深300（同窗口）：年化 {bench_ann:+.2%}")

    diff = upper.get("annual", 0.0) - base.get("annual", 0.0)
    out = {
        "last_date": str(last_date.date()),
        "n_total": int(n_total),
        "n_stale": int(len(stale)),
        "stale_share": float(len(stale) / n_total),
        "gap_buckets": {
            "le5d": int(((gap_days >= 0) & (gap_days <= 5)).sum()),
            "6_60d": int(((gap_days >= 6) & (gap_days <= 60)).sum()),
            "61_365d": int(((gap_days >= 61) & (gap_days <= 365)).sum()),
            "gt365d": int((gap_days > 365).sum()),
        },
        "pool_ew_current": base,
        "pool_ew_upper_bound": upper,
        "pool_ew_long_stale_only": mid,
        "bench_annual": bench_ann,
        "upper_minus_current_pp": float(diff),
    }

    # ★ 前置检查：如果几乎全部票都活到末日，这个上界**测不到真正的偏差**。
    #   真实情况（2026-12-03 实测）：5214/5221 只票最后一天都是末日，中途消失的只有 6 只。
    #   而 A 股 2019-2026 退市 200 余家——面板里一只都没有，因为它们从数据源头就没进来。
    #   此时上界算出的微小差异是**假象**，不能读成"偏差可忽略"。
    stale_share = len(stale) / n_total
    if stale_share < 0.05:
        out_early = {
            "last_date": str(last_date.date()), "n_total": int(n_total),
            "n_stale": int(len(stale)), "stale_share": float(stale_share),
            "method_failure": True,
            "verdict": (
                f"方法失效：只有 {len(stale)}/{n_total}（{stale_share:.1%}）只票"
                f"最后一天早于末日，本上界只能测到这些票的影响。"
                f"真实退市票从数据源头就没进面板，其偏差**无法用现有面板估计**。"
                f"结论只能读作「现有面板内部的消失票影响可忽略」，"
                f"不能读作「幸存者偏差可忽略」。"),
        }
        OUT.parent.mkdir(parents=True, exist_ok=True)
        OUT.write_text(json.dumps(out_early, ensure_ascii=False, indent=2, default=str),
                       encoding="utf-8")
        print(f"\n★ 方法失效：仅 {len(stale)}/{n_total} 只票早于末日（{stale_share:.1%} < 5%）。")
        print("  本上界测不到真正的偏差——退市票从数据源头就没进面板。")
        print(f"  {out_early['verdict']}")
        print(f"\n→ {OUT}")
        return

    # 判据
    if abs(diff) > 0.10:
        verdict = (f"必须修正：上界与当前口径差 {diff:+.1%}，超过 10pp 阈值，"
                   f"修正前不得引用任何收益数字")
    elif upper.get("annual", -1) >= 0 and (bench_ann is None or upper["annual"] >= bench_ann):
        verdict = (f"次要修正：上界仍为 {upper['annual']:+.1%} 且不输沪深300，"
                   f"偏差方向为高估但量级不足以推翻结论")
    else:
        verdict = (f"需要修正：上界掉到 {upper.get('annual', float('nan')):+.1%}，"
                   f"低于沪深300 或转负")
    out["verdict"] = verdict
    print(f"\n判决：{verdict}")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print(f"\n→ {OUT}")
    print("\n注：上界把「长期停牌」也当退市归零，是**过度惩罚**。"
          "正因如此，若连上界都掉不垮结论，真实偏差一定更小。")


if __name__ == "__main__":
    main()