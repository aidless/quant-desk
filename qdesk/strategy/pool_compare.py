"""比不同股票池构造方式的等权收益 —— 池子选择比信号选择更重要。

动机（实测出来的）
------------------
用「过去 60 日成交额前 300」当流动性池，池内等权买入持有 **年化 -6.6%**，
而同期沪深300 **+4.2%**，池子自己就落后 10.8 个百分点。
于是任何信号在池内的净收益都被这 10.8pp 拖下水，
"信号 vs 沪深300" 判的其实不是信号，是池子。

根因猜想：按**成交额排名**取前 300，等于系统性挑"最近被炒热"的票；
A 股这类票后续均值回归，池子自带一个负 alpha 押注。
若为真，则换成"绝对流动性门槛"（够大就进，不排名）应该显著改善，
因为门槛只筛可交易性，不筛关注度。

四种池（同一段行情、同一份 5221 只面板）
----------------------------------------
A  top300_turnover : 过去 60 日成交额均值排名前 300（现用）
B  liquid_5000w    : 过去 60 日成交额中位数 ≥ 5000 万（绝对门槛，不排名）
C  liquid_1yi      : ≥ 1 亿
D  all             : 全池（含极低流动性，不现实，作上界参考）

每种都报：池内等权买入持有年化、平均池内只数、与沪深300 的差。
若 B/C 的年化接近或超过沪深300 而 A 大幅落后 → 池子构造就是主因。
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from ..data.store import MarketPanel
from .run_all_market import load_panel

OUT = Path("out/pool_compare.json")
BENCH = Path("cache/index/sh000300_2000.parquet")


def _ann_from_ret(r: pd.Series) -> float:
    r = r.dropna()
    if len(r) < 2:
        return float("nan")
    nav = (1.0 + r).cumprod()
    return float(nav.iloc[-1] ** (252.0 / len(nav)) - 1.0)


def pool_mask(amount: pd.DataFrame, kind: str, top: int = 300,
              threshold: float = 5e7, lookback: int = 60,
              min_days: int = 40) -> pd.DataFrame:
    """返回 date × code 的布尔掩码。"""
    if kind == "all":
        return amount.notna()
    if kind == "top_turnover":
        avg = amount.rolling(lookback, min_periods=min_days).mean()
        rank = avg.rank(axis=1, ascending=False, method="first")
        return (rank <= top).fillna(False)
    if kind == "liquid":
        med = amount.rolling(lookback, min_periods=min_days).median()
        return (med >= threshold).fillna(False)
    raise ValueError(kind)


def main() -> None:
    p0 = load_panel("2019-01-01", None)
    amount = p0.wide("amount")
    ret = p0.ret
    print(f"面板 {len(p0.codes)} 只 × {len(p0.dates)} 日\n", flush=True)

    variants = [
        ("A_top300_turnover", dict(kind="top_turnover", top=300)),
        ("B_liquid_5000w", dict(kind="liquid", threshold=5e7)),
        ("C_liquid_1yi", dict(kind="liquid", threshold=1e8)),
        ("D_liquid_2yi", dict(kind="liquid", threshold=2e8)),
        ("E_all", dict(kind="all")),
    ]

    out: dict = {}
    print(f"{'池':<22}{'日均只数':>9}{'等权年化':>10}{'vs300':>9}")
    print("-" * 52)
    for name, kw in variants:
        m = pool_mask(amount, **kw)
        n = m.sum(axis=1)
        r = ret.where(m).mean(axis=1)      # 池内等权（池外 NaN 自动被 mean 跳过）
        a = _ann_from_ret(r)
        out[name] = {"mean_n": float(n.mean()), "ann": a,
                     "ann_vs_300": a - out.get("_bench", a)}
        print(f"{name:<22}{n.mean():>9.0f}{a*100:>9.1f}%{a*100-4.2:>+8.1f}%", flush=True)

    if BENCH.exists():
        b = pd.read_parquet(BENCH, columns=["date", "close"]).set_index("date")["close"].sort_index()
        br = b.pct_change(fill_method=None).dropna()
        ba = _ann_from_ret(br)
        out["bench_sh000300"] = {"ann": ba}
        print(f"\n沪深300 基准年化 {ba*100:+.1f}%")
        for k, v in out.items():
            if k.startswith(("A_", "B_", "C_", "D_", "E_")):
                v["ann_vs_300"] = v["ann"] - ba

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n→ {OUT}")


if __name__ == "__main__":
    main()