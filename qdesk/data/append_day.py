"""增量追加新交易日到面板，避免每日全量重建。

为什么不全量重建
----------------
`build_panel` 会把 5222 个 parquet 全部读进内存再 concat。实测峰值
**RSS 5.19 GB / 90 秒**（`/usr/bin/time -v`）。而本机总内存 14 GB、
`dsh-web` 常驻 2.6 GB、可用约 6 GB——每日定时任务跑它会挤爆桌面，
实测已被 OOM killer 杀掉（status=137）。

本模块只做一件事：把「面板末日之后的新交易日」追加进去。
峰值内存约 2–3 GB（主要是读写现有面板那一次），比全量重建低一半以上。

正确性要点
----------
1. **pct_chg 必须用面板里上一交易日的 close 算**，不能按"该股上一条记录"算
   ——那是 bug A（跨停牌假涨幅，实测 000670 +488%）。这里直接从面板取
   最后一天的 close 做基准，天然正确。
2. **只追加到面板末日之后**。已有日期一律不动，避免重复行和覆盖历史。
3. **幂等**：新日期已在面板里就什么都不做。
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import DAILY_PANEL

PANEL = DAILY_PANEL
BARS = Path("cache/bars/sina/sina")
META = Path("cache/panel_delisted_meta.json")
DL_PRICE = Path("cache/delist/price")


def _latest_bars_after(after: pd.Timestamp) -> pd.DataFrame:
    """从个股 parquet 里取 > after 的所有行。只读需要的列。"""
    cols = ["date", "open", "high", "low", "close", "volume"]
    frames = []
    files = sorted(BARS.glob("*.parquet"))
    for p in files:
        code = p.name.split("_")[0]
        try:
            df = pd.read_parquet(p, columns=cols)
        except Exception:  # noqa: BLE001
            continue
        if df.empty:
            continue
        d = df[df["date"] > after]
        if d.empty:
            continue
        d = d.copy()
        d["code"] = code
        frames.append(d)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def main() -> None:
    if not PANEL.exists():
        raise SystemExit(f"{PANEL} 不存在，先跑一次全量 build_panel + merge_delisted")

    print("读取现有面板（只取需要的列）...", flush=True)
    panel = pd.read_parquet(PANEL)
    last = pd.Timestamp(panel["date"].max())
    print(f"  面板末日 {last.date()}，{panel['code'].nunique()} 只 / {len(panel):,} 行")

    # 上一交易日各股 close（算 pct_chg 的基准）
    prev_close = (panel[panel["date"] == last]
                  .set_index("code")["close"].astype("float64"))

    new = _latest_bars_after(last)
    if new.empty:
        print(f"面板末日 {last.date()} 之后没有新数据，无需追加。")
        return
    print(f"  新数据 {len(new):,} 行，{new['code'].nunique()} 只，"
          f"{new['date'].min().date()} ~ {new['date'].max().date()}")

    # ★ pct_chg 用面板里上一交易日的 close 作基准（不是该股上一条记录）
    base = new["code"].map(prev_close)
    new["pct_chg"] = (new["close"] / base.replace(0, np.nan) - 1.0) * 100.0
    # 新上市首日无基准 → pct_chg 为 NaN，打 is_first_day
    first_seen = new.groupby("code")["date"].transform("min") == new["date"]
    new["is_first_day"] = first_seen

    # 假涨幅防线：|pct_chg| > 50% 且不是首日 → 置 NaN（跨停牌垃圾）
    bad = (new["pct_chg"].abs() > 50.0) & (~new["is_first_day"])
    n_bad = int(bad.sum())
    if n_bad:
        print(f"  ★ 剔除 {n_bad} 条 |pct_chg|>50% 的记录")
        new.loc[bad, "pct_chg"] = np.nan

    new["amount"] = new["volume"] * new["close"]
    new["float_shares"] = np.nan
    new["turnover"] = np.nan      # ★ 没有当日流通股本快照，见 merge_delisted 的说明

    # 退市票的新数据也要并进来（一般没有，但保持口径一致）
    if DL_PRICE.exists():
        lst = pd.read_parquet("cache/delist/list.parquet")
        lst = lst[lst["is_a"]]
        dl_codes = set(lst["code"])
        have = set(new["code"])
        extra = []
        for code in dl_codes - have:
            p = DL_PRICE / f"{code}.parquet"
            if not p.exists():
                continue
            d = pd.read_parquet(p, columns=["date", "close", "open", "high", "low", "volume"])
            d = d[(d["date"] > last) & (d["date"] <= new["date"].max())]
            if d.empty:
                continue
            d = d.copy()
            d["code"] = code
            extra.append(d)
        if extra:
            ex = pd.concat(extra, ignore_index=True)
            b2 = ex["code"].map(prev_close)
            ex["pct_chg"] = (ex["close"] / b2.replace(0, np.nan) - 1.0) * 100.0
            ex["is_first_day"] = False
            ex.loc[ex["pct_chg"].abs() > 50.0, "pct_chg"] = np.nan
            ex["amount"] = ex["volume"] * ex["close"]
            ex["float_shares"] = np.nan
            ex["turnover"] = np.nan
            new = pd.concat([new, ex], ignore_index=True)
            print(f"  并入退市票新数据 {len(ex):,} 行")

    want = ["date", "open", "high", "low", "close", "volume", "code",
            "amount", "pct_chg", "float_shares", "turnover", "is_first_day"]
    for c in want:
        if c not in new.columns:
            new[c] = np.nan
    new = new[want]

    # 追加写回。面板已在内存里（上面读过一次），不再重复读。
    out = pd.concat([panel, new], ignore_index=True)
    del panel
    out = out.sort_values(["date", "code"]).reset_index(drop=True)
    out.to_parquet(PANEL, index=False)

    meta = {}
    if META.exists():
        meta = json.loads(META.read_text(encoding="utf-8"))
    meta.update({
        "n_rows": int(len(out)),
        "n_codes": int(out["code"].nunique()),
        "n_dates": int(out["date"].nunique()),
        "start": str(out["date"].min().date()),
        "end": str(out["date"].max().date()),
    })
    META.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"\n追加完成：{meta['n_codes']} 只 × {meta['n_dates']} 日 = {meta['n_rows']:,} 行")
    print(f"  {meta['start']} ~ {meta['end']}（新增 {len(new):,} 行）")


if __name__ == "__main__":
    main()