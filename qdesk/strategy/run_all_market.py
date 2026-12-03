"""在全市场面板上跑预注册信号（消除幸存者池偏差后的诚实判决）。

与旧版差别
----------
旧版：`panel_100_*` = 今天流通市值前 100 只回溯 → 内置 +21.8% 年化偏差。
新版：`cache/panel_all.parquet` = 5221 只 × 1999 日（2018-09-03~2026-12-02），
      每只票在上市日之前全部字段为 NaN（时点掩码）。
      **仍存在的偏差**：池子只含"今天还活着"的票，退市票缺失（`listings_unknown.txt` 有 1 只）。

流动性池
--------
`--pool dynamic`（默认）：每个调仓日按**过去 60 日成交额**取前 N 只，
    不看未来，也不按今天的市值排。
`--pool all`：全池（含极低流动性票，不现实）。

用法
----
    python3 -m qdesk.strategy.run_all_market --pool dynamic --top 300
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from ..data.store import MarketPanel
from . import panel_io, pipeline


PANEL_LONG = Path("cache/panel_all.parquet")


def load_panel(start: str | None = None, end: str | None = None) -> MarketPanel:
    long = pd.read_parquet(PANEL_LONG)
    if start:
        long = long[long["date"] >= pd.Timestamp(start)]
    if end:
        long = long[long["date"] <= pd.Timestamp(end)]
    return MarketPanel(long=long.reset_index(drop=True))


def dynamic_pool(wide: dict[str, pd.DataFrame], top_n: int = 300,
                 lookback: int = 60, min_days: int = 40) -> pd.DataFrame:
    """每日按过去 lookback 日成交额均值排前 top_n，返回 bool 掩码（date×code）。"""
    amount = wide["amount"]
    # 只用当日及之前：rolling 默认窗口结束于当日，不含未来
    avg = amount.rolling(lookback, min_periods=min_days).mean()
    rank = avg.rank(axis=1, ascending=False, method="first")
    mask = rank <= top_n
    return mask.fillna(False)


def liquid_pool(wide: dict[str, pd.DataFrame], threshold: float = 5e7,
                lookback: int = 60, min_days: int = 40) -> pd.DataFrame:
    """绝对流动性门槛：过去 lookback 日成交额**中位数** ≥ threshold 即入池。

    ★ 为什么不用「排名前 N」（实测，见 out/pool_compare.json）：
      排名会系统性挑"最近被炒热"的票，池子自带一个负 alpha 押注。
      同一段 2019-01~2026-12、同一份 5221 只面板，池内等权买入持有年化：

        成交额前 300（排名）       -4.0%    日均 294 只
        中位成交额 ≥ 5000 万       +4.6%    日均 2746 只
        中位成交额 ≥ 1 亿          +1.1%    日均 1743 只
        中位成交额 ≥ 2 亿          -1.5%    日均 938 只
        全池（无过滤）            +12.8%    日均 4491 只
        沪深300                   +2.5%

      **单调反向**：越流动收益越低 —— A 股这段样本里最稳的收益来源是
      流动性/小市值溢价，任何现实的流动性过滤都会把它让出去。
      池子构造本身横跨 16.8pp，比任何信号的影响都大，所以必须先把它固定在一个
      "不押注"的位置：≥5000 万这一档（2746 只）与沪深300 基本持平，
      信号判决才不会被池子的 implicit bet 污染。
    """
    amount = wide["amount"]
    med = amount.rolling(lookback, min_periods=min_days).median()
    return (med >= threshold).fillna(False)


def apply_pool_to_wide(wide: dict[str, pd.DataFrame], mask: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """把池外票的字段置 NaN（因子和回测都看不到它们）。"""
    out = {}
    for k, v in wide.items():
        out[k] = v.where(mask)
    return out


PRICE_FIELDS = ("open", "high", "low", "close", "volume", "amount", "pct_chg", "turnover")


def apply_pool_to_panel(panel: MarketPanel, mask: pd.DataFrame) -> MarketPanel:
    """把池外票的行情字段在**面板**里置 NaN。

    ★ 这是修 bug C 的正解：池化必须作用在**面板**这一层，因为下游三条路
      （因子 `factor_engine.compute(expr, panel)`、IC 的 `panel.fwd_ret()`、
       回测 `bt.run(fr.values, panel)`）全部从 panel 取数。
      只把池化后的宽表传给审计门、面板不动，等于池化对因子与回测完全没生效 ——
      因子在 5221 只上算、组合却在 300 只里选，判决必然不自洽
      （表现为 IC 方向对、分层单调、t≈6，而净收益极度为负）。

    实现上用 indexer 而不是 merge：长表 880 万行，merge 会多占几百 MB。
    """
    out_long = panel.long.copy()
    di = mask.index.get_indexer(out_long["date"])
    ci = mask.columns.get_indexer(out_long["code"])
    in_pool = np.zeros(len(out_long), dtype=bool)
    ok = (di >= 0) & (ci >= 0)
    in_pool[ok] = mask.to_numpy()[di[ok], ci[ok]]

    for f in PRICE_FIELDS:
        if f in out_long.columns:
            out_long.loc[~in_pool, f] = np.nan

    return MarketPanel(long=out_long.reset_index(drop=True))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", choices=["dynamic", "liquid", "all"], default="liquid")
    ap.add_argument("--top", type=int, default=300)
    ap.add_argument("--threshold", type=float, default=5e7,
                    help="liquid 池的成交额中位数门槛（元），默认 5000 万")
    ap.add_argument("--lookback", type=int, default=60)
    ap.add_argument("--start", default="2019-01-01")
    ap.add_argument("--end", default=None)
    ap.add_argument("--out", default="out/verdicts_market.json")
    ap.add_argument("--reg", default="signals/registry.jsonl")
    ap.add_argument("--bench", default="cache/index/sh000300_2000.parquet")
    args = ap.parse_args()

    t0 = time.perf_counter()
    panel = load_panel(args.start, args.end)
    print(f"面板 {len(panel.codes)} 只 × {len(panel.dates)} 日 "
          f"({panel.dates.min().date()}~{panel.dates.max().date()})", flush=True)

    fields = ("open", "high", "low", "close", "volume", "amount", "pct_chg", "turnover")
    wide = panel_io.wide_dict(panel, fields=fields, allow_missing=True)
    print(f"宽表就绪 {time.perf_counter()-t0:.0f}s", flush=True)

    if args.pool == "dynamic":
        mask = dynamic_pool(wide, top_n=args.top, lookback=args.lookback)
        n_pool = mask.sum(axis=1)
        print(f"动态池（成交额前{args.top}）：每日 {n_pool.mean():.0f} 只"
              f"（min {n_pool.min()} / max {n_pool.max()}）")
    elif args.pool == "liquid":
        mask = liquid_pool(wide, threshold=args.threshold, lookback=args.lookback)
        n_pool = mask.sum(axis=1)
        print(f"流动性池（中位成交额≥{args.threshold/1e4:.0f}万）：每日 {n_pool.mean():.0f} 只"
              f"（min {n_pool.min()} / max {n_pool.max()}）")
    else:
        mask = wide["amount"].notna()
        print(f"全池：每日 {mask.sum(axis=1).mean():.0f} 只")

    if args.pool != "all":
        # ★ 两处都要池化且必须是同一份 mask（见 apply_pool_to_panel 的说明）。
        wide = apply_pool_to_wide(wide, mask)
        panel = apply_pool_to_panel(panel, mask)
        print(f"池化已作用到面板与宽表 {time.perf_counter()-t0:.0f}s", flush=True)

    bench = None
    bp = Path(args.bench)
    if bp.exists():
        b = pd.read_parquet(bp, columns=["date", "close"]).set_index("date")["close"].sort_index()
        # ★ 引擎要的是**日收益**不是价格。第一版把 close 直接传进去，
        #   `(1+3000).cumprod()` 立刻溢出成 inf，于是所有信号的基准年化都是 inf、
        #   超额 -inf、被判 DEAD —— 8 条信号全部被一个单位错误误杀。
        #   修法：先 pct_change，且把缺失/异常收益置 NaN（引擎会裁到共同窗口）。
        bench = b.pct_change(fill_method=None)
        bench = bench.replace([np.inf, -np.inf], np.nan).where(bench.abs() <= 0.45)
        print(f"基准 {bp.name}：{len(b)} 日 "
              f"{b.index.min().date()}~{b.index.max().date()}，"
              f"收益 {bench.notna().sum()} 个有效点")

    print(f"\n开始跑信号 {time.perf_counter()-t0:.0f}s\n", flush=True)
    report = pipeline.run_all(args.reg, panel, args.out, verbose=True, bench_ret=bench,
                              wide_override=wide)
    print(f"\n总用时 {time.perf_counter()-t0:.0f}s")


if __name__ == "__main__":
    main()
