"""把退市股票并入面板，消除幸存者偏差。

做什么
------
原面板 5221 只全是今天还在交易的票。本脚本把 `qdesk/data/delist.py` 抓到的
338 只退市 A 股的行情合并进去，得到含退市的完整面板。

为什么是「合并」不是「重建」
----------------------------
从 `cache/bars/sina/sina` 全量重建要重读 5000+ 个 parquet（十几分钟），
而现有面板已经算好了 pct_chg / amount / turnover。合并只需处理 338 只新数据，
量级小两个数量级。按「早期产物错了只重跑受影响子集」的纪律，只做增量。

三个必须处理的细节
------------------
1. **pct_chg 必须在完整日期网格上算**（本项目的 bug A，踩过）：
   按"该票的上一条可用记录"算 pct_change，会把长期停牌复牌的第一天算成单日暴涨
   —— 实测 000670 +488%、000995 +315%。退市票普遍长期停牌，这个坑必然踩到。
   做法：把退市票的 close 放进**全市场日期网格**再 pct_change。

2. **float_shares 拿不到 → turnover 必然是 NaN**。
   现有面板的 float_shares 来自今天的 `sina_all.parquet` 快照（nmc/trade 反推），
   退市票不在这个快照里，也没有第二个免费源能给出历史流通股本。
   **这条限制必须写在结论里**：合并后
     · 价格类因子（收益/动量/波动）能用退市票 ✅
     · 换手率类因子（S4_turn！）**不能用退市票** ❌
   所以 S4_turn 的选股范围不变，变的是**池内等权基准**——它现在含退市票，
   这才是"双基准"里"池子值不值得投"那一环该有的样子。

3. **上市日掩码**：退市票的 list_date 来自退市名单（沪深都用名单里的上市日期），
   比面板更早的上市日不影响（面板只从 2018-09-03 起）。
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

SRC = Path("cache/panel_all.parquet")
OUT = Path("cache/panel_all_delisted.parquet")
DL_PRICE = Path("cache/delist/price")
DL_LIST = Path("cache/delist/list.parquet")
META = Path("cache/panel_delisted_meta.json")
START = pd.Timestamp("2018-09-03")


def main() -> None:
    print("读取现有面板 ...", flush=True)
    panel = pd.read_parquet(SRC)
    n_before, c_before = len(panel), panel["code"].nunique()
    grid = pd.DatetimeIndex(sorted(panel["date"].unique()))
    print(f"  现有 {c_before} 只 × {len(grid)} 日 = {n_before:,} 行")

    lst = pd.read_parquet(DL_LIST)
    lst = lst[lst["is_a"]].copy()
    lmap = dict(zip(lst["code"], lst["list_date"]))
    print(f"退市名单 {len(lst)} 只（A 股）")

    # ---- 读退市票行情 ----
    frames = []
    skipped_early, skipped_empty = [], []
    for code in lst["code"]:
        p = DL_PRICE / f"{code}.parquet"
        if not p.exists():
            skipped_empty.append(code)
            continue
        d = pd.read_parquet(p)
        if d.empty:
            skipped_empty.append(code)
            continue
        d = d[d["date"] >= START]
        if d.empty:
            skipped_early.append(code)      # 在面板起始日之前就已退市
            continue
        keep = [c for c in ("date", "open", "high", "low", "close", "volume") if c in d.columns]
        d = d[keep].copy()
        d["code"] = code
        frames.append(d)
    print(f"  可用 {len(frames)} 只；{len(skipped_early)} 只在 {START.date()} 前已退市（不进入面板）；"
          f"{len(skipped_empty)} 只无行情")

    if not frames:
        raise RuntimeError("没有任何退市票进入面板——这不该发生，检查上游")

    dl = pd.concat(frames, ignore_index=True)

    # ---- 上市日掩码 ----
    ld = dl["code"].map(lmap)
    pre = dl["date"] < pd.to_datetime(ld)
    dl.loc[pre, ["open", "high", "low", "close", "volume"]] = np.nan
    dl = dl.dropna(subset=["close"]).reset_index(drop=True)
    print(f"  退市票有效行 {len(dl):,}（{dl['code'].nunique()} 只）")

    # ---- ★ pct_chg 在完整网格上算（bug A 的防线）----
    # 用全市场 close 拼宽表，退市票的停牌段在宽表里是 NaN，
    # pct_change(fill_method=None) 于是给出 NaN 而不是跨停牌的假涨幅。
    panel_close = panel.pivot_table(index="date", columns="code", values="close",
                                    aggfunc="first")
    dl_close = dl.pivot_table(index="date", columns="code", values="close",
                               aggfunc="first")
    full_grid = pd.DatetimeIndex(sorted(set(grid) | set(dl_close.index)))
    close_w = pd.concat([panel_close, dl_close], axis=1).reindex(full_grid)
    del panel_close, dl_close
    print(f"  合并宽表 {close_w.shape[0]} 日 × {close_w.shape[1]} 只", flush=True)

    pct_w = close_w.pct_change(fill_method=None) * 100.0
    dl_pct = (pct_w[dl["code"].unique()]
              .rename_axis(index="date", columns="code")
              .stack(dropna=False).rename("pct_chg").reset_index())
    dl = dl.merge(dl_pct, on=["date", "code"], how="left")

    # 假涨幅防线：|pct_chg| > 50% 且不是上市首日的，一律判为跨停牌垃圾
    bad = dl["pct_chg"].abs() > 50.0
    n_bad = int(bad.sum())
    if n_bad:
        print(f"  ★ 剔除 {n_bad} 条 |pct_chg|>50% 的记录（跨停牌假涨幅）")
        dl.loc[bad, "pct_chg"] = np.nan
    del close_w, pct_w

    # ---- 派生字段 ----
    dl["amount"] = dl["volume"] * dl["close"]
    dl["float_shares"] = np.nan      # ★ 拿不到，见模块 docstring 第 2 条
    dl["turnover"] = np.nan
    dl["is_first_day"] = dl.groupby("code")["date"].transform("min") == dl["date"]

    # ---- 合并 ----
    cols = list(panel.columns)
    for c in cols:
        if c not in dl.columns:
            dl[c] = np.nan
    dl = dl[cols]
    out = pd.concat([panel, dl], ignore_index=True).sort_values(
        ["date", "code"]).reset_index(drop=True)
    del panel, dl

    out.to_parquet(OUT, index=False)

    # ---- 元信息 ----
    meta = {
        "path": str(OUT),
        "n_rows": int(len(out)),
        "n_codes": int(out["code"].nunique()),
        "n_dates": int(out["date"].nunique()),
        "start": str(out["date"].min().date()),
        "end": str(out["date"].max().date()),
        "n_codes_before": int(c_before),
        "n_codes_delisted_added": int(out["code"].nunique() - c_before),
        "n_rows_delisted": int(len(out) - n_before),
        "skipped_delisted_before_start": len(skipped_early),
        "skipped_no_price": len(skipped_empty),
        "n_pct_clipped": n_bad,
        "turnover_available_for_delisted": False,
        "note": ("退市票的 float_shares 无免费源，turnover 为 NaN。"
                 "价格类因子可用，换手率类因子（S4_turn）不能用退市票。"
                 "池内等权基准现在含退市票。"),
    }
    META.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"\n合并完成：{meta['n_codes']} 只 × {meta['n_dates']} 日 = {meta['n_rows']:,} 行")
    print(f"  新增退市票 {meta['n_codes_delisted_added']} 只 / {meta['n_rows_delisted']:,} 行")
    print(f"  {meta['start']} ~ {meta['end']}")
    print(f"\n→ {OUT}")
    print(f"→ {META}")
    print("\n★ 退市票 turnover 为 NaN：S4_turn 选股范围不变；"
          "变的是池内等权基准（现在含退市票）。")


if __name__ == "__main__":
    main()