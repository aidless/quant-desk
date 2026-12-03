"""从个股 parquet 拼全市场面板（宽表），带时点掩码。

关键设计
--------
1. **时点掩码**：每只票在 `list_date` 之前的所有字段设 NaN。这样任何因子
   在 t 日只能用 t 日已上市的票，避免"用到未来才上市的股票"。

2. **pct_chg 必须在完整日期网格上算**（踩过的真缺陷）：
   按"该票的上一条可用记录"算 pct_change，会把长期停牌复牌的第一天算成
   单日暴涨 —— 实测 000670 **+488%**（中间跨了两年）、000995 **+315%**、
   000792 **+306%**。这些假涨幅会
     (a) 被 `limit_up` 判成"涨停买不到"，把真实可交易的票错误剔除；
     (b) 进回测后把净值累积到 `numpy: overflow encountered in accumulate`。
   正确做法是扩到完整交易日网格，停牌日留 NaN。

3. **仍然存在的偏差（必须写明）**：`cache/universe/sina_all.parquet` 是**今天还活着**
   的 5580 只票，已退市的票不在里面。所以本面板消除了"今天的头部 100 只"
   这个偏差，但**没有**完全消除退市偏差。要彻底消除需要退市名单。

输出
----
`cache/panel_all.parquet` 长表
`cache/panel_wide.npz`     宽表（date×code 的 float32 矩阵）
`cache/panel_meta.json`    形状与有效票数统计
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

BARS = Path("cache/bars/sina/sina")
LISTINGS = Path("cache/universe/listings.parquet")
UNIV = Path("cache/universe/sina_all.parquet")
PANEL_LONG = Path("cache/panel_all.parquet")
PANEL_WIDE = Path("cache/panel_wide.npz")
META = Path("cache/panel_meta.json")
START = pd.Timestamp("2018-09-03")

FIELDS = ["open", "high", "low", "close", "volume", "amount", "pct_chg", "turnover"]


def load_bars() -> dict[str, pd.DataFrame]:
    out: dict[str, pd.DataFrame] = {}
    files = sorted(BARS.glob("*.parquet"))
    for i, p in enumerate(files, 1):
        code = p.name.split("_")[0]
        df = pd.read_parquet(p)
        if df.empty:
            continue
        out[code] = df[["date", "open", "high", "low", "close", "volume"]]
        if i % 1000 == 0:
            print(f"  读取 {i}/{len(files)}", flush=True)
    return out


def build_long(bars: dict[str, pd.DataFrame], listings: pd.DataFrame) -> pd.DataFrame:
    """拼长表。所有跨日派生量都在**完整日期网格**上算。"""
    lmap = dict(zip(listings["code"], listings["list_date"]))
    frames = []
    for code, df in bars.items():
        ld = lmap.get(code)
        if ld is None or pd.isna(ld):
            continue
        d = df.copy()
        d["code"] = code
        # 上市日之前：所有行情字段 NaN（时点掩码）
        d.loc[d["date"] < ld, ["open", "high", "low", "close", "volume"]] = np.nan
        frames.append(d)
    long = pd.concat(frames, ignore_index=True)
    long = long[long["date"] >= START].reset_index(drop=True)

    # 成交额近似：volume(股) × close(元)。sina 日线的 volume 是股数，不是手。
    long["amount"] = long["volume"] * long["close"]

    # ---- 在完整日期网格上算 pct_chg ----
    grid = pd.DatetimeIndex(sorted(long["date"].unique()))
    close_w = (long.pivot(index="date", columns="code", values="close")
               .reindex(grid))
    pct_w = close_w.pct_change(fill_method=None) * 100.0
    pct_long = (pct_w.rename_axis(index="date", columns="code")
                .stack(dropna=False).rename("pct_chg").reset_index())
    long = long.merge(pct_long, on=["date", "code"], how="left")

    # ---- turnover：流通股本用「今天的 nmc / 今天的价」反推（静态近似）----
    uni = pd.read_parquet(UNIV)[["code", "nmc", "trade"]]
    uni["float_shares"] = (uni["nmc"] * 1e4) / uni["trade"].replace(0, np.nan)
    long = long.merge(uni[["code", "float_shares"]], on="code", how="left")
    long["turnover"] = 100.0 * long["volume"] / long["float_shares"].replace(0, np.nan)

    # 上市首日：新股首日无涨跌幅限制，pct_chg 不可信，打标便于下游剔除
    long["is_first_day"] = (long.groupby("code")["date"].transform("min")
                            == long["date"])

    return long.sort_values(["date", "code"]).reset_index(drop=True)


def to_wide(long: pd.DataFrame, field: str) -> pd.DataFrame:
    return long.pivot(index="date", columns="code", values=field).sort_index()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-meta", default=str(META))
    args = ap.parse_args()

    t0 = time.perf_counter()
    listings = pd.read_parquet(LISTINGS)
    print(f"标的 {len(listings)} 只，开始读日线", flush=True)
    bars = load_bars()
    print(f"读到 {len(bars)} 只日线，用时 {time.perf_counter()-t0:.0f}s", flush=True)

    long = build_long(bars, listings)
    print(f"长表 {len(long):,} 行，{long.date.nunique()} 个交易日，"
          f"用时 {time.perf_counter()-t0:.0f}s", flush=True)

    # pct_chg 健全性：日期网格化后不该再有跨停牌的假暴涨
    pc = long["pct_chg"].dropna()
    n_ext = int((pc.abs() > 45).sum())
    print(f"|pct_chg|>45% 的记录 {n_ext} 处"
          f"（新股首日/科创板首日属正常，其余为缺陷）", flush=True)
    print(f"上市首日共 {int(long['is_first_day'].sum())} 条", flush=True)

    long.to_parquet(PANEL_LONG, index=False)
    print(f"落盘 {PANEL_LONG}", flush=True)

    wide = {}
    for f in FIELDS:
        wide[f] = to_wide(long, f)
    idx = wide["close"].index
    n_valid = wide["close"].notna().sum(axis=1)

    np.savez_compressed(
        PANEL_WIDE,
        dates=idx.values.astype("datetime64[ns]"),
        codes=np.array(wide["close"].columns.tolist(), dtype=object),
        **{f: wide[f].to_numpy(dtype="float32") for f in FIELDS},
    )
    meta = {
        "n_days": int(wide["close"].shape[0]),
        "n_codes": int(wide["close"].shape[1]),
        "start": str(idx.min().date()),
        "end": str(idx.max().date()),
        "n_valid_first": int(n_valid.iloc[0]),
        "n_valid_last": int(n_valid.iloc[-1]),
        "n_valid_min": int(n_valid.min()),
        "n_valid_max": int(n_valid.max()),
        "n_extreme_pct": n_ext,
        "files": str(PANEL_WIDE),
        "secs": round(time.perf_counter() - t0, 1),
    }
    Path(args.out_meta).write_text(json.dumps(meta, ensure_ascii=False, indent=2))
    print(json.dumps(meta, ensure_ascii=False, indent=2))
    print(f"\n每日有效票数：首日 {meta['n_valid_first']}  末日 {meta['n_valid_last']}  "
          f"最少 {meta['n_valid_min']}  最多 {meta['n_valid_max']}")
    print(f"总用时 {time.perf_counter()-t0:.0f}s")


if __name__ == "__main__":
    main()
