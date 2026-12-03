"""跑真实面板上的重叠/安慰剂审计。单独成脚本是为了能看进度、能分段跑。

纪律（踩过的坑）：
    * 不要用 heredoc + `| tail` 跑长任务。它会把进度吞掉，30 分钟里看不到任何输出，
      而且一旦某步静默失败，你连"跑到哪一步了"都不知道。
    * 安慰剂置换次数是主要成本：每次置换都要重算一整条 IC 序列。
      8 信号 × 2 horizon × 120 次 = 1920 条序列，本机要跑半小时以上。
      降到 30 次（零分布样本量仍够看中心与尺度）成本降 4 倍。

用法：
    python3 -m qdesk.strategy.run_overlap_audit [--n-perm 30] [--horizons 1,5,20]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import pandas as pd

from qdesk.data.store import MarketPanel
from qdesk.strategy import diagnostics, signals

CACHE_PARTS = ("cache/panel_100_2023_2025.parquet", "cache/panel_100_recent.parquet")


def load_panel() -> MarketPanel:
    parts = [pd.read_parquet(p) for p in CACHE_PARTS if Path(p).exists()]
    if not parts:
        raise FileNotFoundError(f"找不到缓存面板：{CACHE_PARTS}")
    long = (
        pd.concat(parts, ignore_index=True)
        .drop_duplicates(["code", "date"])
        .sort_values(["date", "code"])
    )
    return MarketPanel(long=long)


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-perm", type=int, default=30)
    ap.add_argument("--horizons", type=str, default="1,5,20")
    ap.add_argument("--out", type=str, default="out/overlap_audit.json")
    args = ap.parse_args(argv)

    horizons = tuple(int(x) for x in args.horizons.split(",") if x.strip())
    panel = load_panel()
    print(f"面板 {panel.summary()}", flush=True)

    exprs = {s.key: s.expression for s in signals.builtin_signals()}
    out: dict[str, dict] = {}
    t0 = time.time()
    for i, (name, expr) in enumerate(exprs.items(), 1):
        entry = {"expression": expr, "by_horizon": {}}
        for h in horizons:
            a = diagnostics.overlap_audit(_factor(panel, expr), panel, h)
            fwd = panel.fwd_ret(h)
            pl = diagnostics.placebo_ic(_factor(panel, expr), fwd, n_perm=args.n_perm, horizon=h)
            entry["by_horizon"][str(h)] = {**a, "placebo": pl}
        out[name] = entry
        print(f"  [{i}/{len(exprs)}] {name} 完成（{time.time() - t0:.0f}s）", flush=True)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=2, default=float), encoding="utf-8")

    print("\n%-12s %-4s %8s %8s %8s %8s %7s %8s" % ("key", "h", "ic", "naive_t", "nw_t", "block_t", "shrink", "pbo_p"), flush=True)
    for k, v in out.items():
        for h, d in v["by_horizon"].items():
            print("%-12s %-4s %8.4f %8.2f %8.2f %8.2f %7.2f %8.4f" % (
                k, h, d["ic_mean"], d["naive_t"], d["nw_t"], d["block_t"], d["shrink"],
                d["placebo"]["p_value"]), flush=True)
    print(f"\n总耗时 {time.time() - t0:.0f}s → {args.out}", flush=True)
    return 0


_FACTOR_CACHE: dict[str, pd.DataFrame] = {}


def _factor(panel: MarketPanel, expr: str) -> pd.DataFrame:
    """按表达式缓存因子值，避免同一表达式在多个 horizon 上重复算。"""
    from qdesk.factors import engine as factor_engine

    if expr not in _FACTOR_CACHE:
        _FACTOR_CACHE[expr] = factor_engine.compute(expr, panel, standardize=True).values
    return _FACTOR_CACHE[expr]


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
