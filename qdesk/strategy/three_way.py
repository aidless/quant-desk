"""三段切分复核：单一切法下夏普的符号是切法的性质，不是因子的性质。

为什么要做这一步
----------------
两段切分（2019-2022 / 2023-2026）给 S4_turn 出的是"训练 0.61 / 检验 0.84"，
看着很稳。但**单一组切法不能判稳定性**——换一个切点结论可能完全不同。
所以按纪律再用另一种切法复核一次（三段），只对通过了两段检验的那一条做，
避免试验数膨胀。

判据（先声明，后看数）
--------------------
三段：2019-01~2020-12 / 2021-01~2022-12 / 2023-01~2026-12
若三段里**至少两段夏普 > 0 且都跑赢同期沪深300**，判"跨期成立"；
若只有一段成立，判"单一时期现象"；若两段以上为负，判"证伪"。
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
from . import fast_ic, panel_io
from .run_all_market import liquid_pool
from .split_test import stats

OUT = Path("out/three_way.json")
REG = Path("signals/registry.jsonl")
BENCH = Path("cache/index/sh000300_2000.parquet")
LONG = Path("cache/panel_all.parquet")

KEYS = ["S4_turn", "S3_lowvol"]
CUTS = [("A_2019_2020", "2019-01-01", "2021-01-01"),
        ("B_2021_2022", "2021-01-01", "2023-01-01"),
        ("C_2023_2026", "2023-01-01", "2027-01-01")]


def main() -> None:
    reg = {json.loads(l)["key"]: json.loads(l)
           for l in REG.read_text(encoding="utf-8").splitlines() if l.strip()}
    long = pd.read_parquet(LONG)
    long = long[long["date"] >= "2019-01-01"]

    p_all = MarketPanel(long, CONFIG.data)
    wide_all = panel_io.wide_dict(p_all, allow_missing=True)
    mask = liquid_pool(wide_all, threshold=5e7, lookback=60)
    codes = list(mask.columns[mask.sum(axis=0) >= 200])
    del wide_all
    print(f"共用池 {len(codes)} 只", flush=True)

    bench = None
    if BENCH.exists():
        b = pd.read_parquet(BENCH, columns=["date", "close"]).set_index("date")["close"].sort_index()
        bench = b.pct_change(fill_method=None).replace([np.inf, -np.inf], np.nan)
        bench = bench.where(bench.abs() <= 0.45)

    panels = {}
    for tag, lo, hi in CUTS:
        sub = long[(long["date"] >= lo) & (long["date"] < hi)]
        panels[tag] = MarketPanel(sub, CONFIG.data)
        d = panels[tag].dates
        print(f"{tag}: {len(d)} 日 {d[0].date()}~{d[-1].date()}", flush=True)

    out: dict = {"cuts": [c[0] for c in CUTS], "codes": len(codes),
                 "signals": {}, "bench": {}}
    for tag, lo, hi in CUTS:
        if bench is None:
            continue
        br = bench[(bench.index >= lo) & (bench.index < hi)]
        out["bench"][tag] = stats(br)
        print(f"  基准 {tag}: 年化 {out['bench'][tag].get('annual', float('nan')):+.1%}  "
              f"夏普 {out['bench'][tag].get('sharpe', float('nan')):.2f}", flush=True)

    for k in KEYS:
        s = reg[k]
        rec = {"horizon": s["horizon"], "rebalance_days": s["rebalance_days"], "segments": {}}
        for tag, panel in panels.items():
            fr = fe.compute(s["expression"], panel, standardize=True)
            fr.values = fr.values.loc[:, [c for c in fr.values.columns if c in codes]]
            z = fr.values * s["sign"]
            fwd = panel.fwd_ret(s["horizon"])
            ic = fast_ic.rank_ic_vectorized(z, fwd)
            del fr
            cfg = bt.BacktestConfig(**{f: getattr(CONFIG.backtest, f)
                                       for f in CONFIG.backtest.__dataclass_fields__})
            cfg.rebalance_days = s["rebalance_days"]
            r = bt.run(pd.DataFrame(z), panel, cfg, selection_sign=1, lag=1,
                       benchmark="external" if bench is not None else "equal_weight",
                       benchmark_ret=bench)
            st = stats(r.daily_ret)
            st["ic_mean"] = float(ic.mean()) if len(ic) else float("nan")
            st["excess"] = (st.get("annual", np.nan)
                            - out["bench"].get(tag, {}).get("annual", np.nan))
            rec["segments"][tag] = st
            print(f"\n{k} [{tag}] IC {st['ic_mean']:+.4f}  年化 {st.get('annual', float('nan')):+.1%}  "
                  f"夏普 {st.get('sharpe', float('nan')):.2f}  回撤 {st.get('max_dd', float('nan')):.1%}  "
                  f"超额 {st['excess']:+.1%}", flush=True)

        # ★ 判据必须用**年化收益**，不能用"夏普 > 0"。
        #
        #   这是被一次真实的口径变更逼出来的：把夏普从「几何年化/年化波动」
        #   改成标准的「mean/std×√252」之后，S3_lowvol 的 A 段从 -0.03 变成 +0.05，
        #   B 段从 -0.01 变成 +0.05，判决从"证伪"直接翻成"跨期成立"——
        #   而这两段的年化收益分别是 **-0.5% 和 -0.1%，一分钱没赚**。
        #
        #   根因：波动拖累让几何收益 < 算术均值，所以"算术夏普 > 0"可以在
        #   实际亏钱时成立。用夏普的符号判"成不成立"是选错了统计量。
        #   年化收益的符号不受公式选择影响，才是稳的判据。
        pos = sum(1 for v in rec["segments"].values()
                  if v.get("annual", np.nan) > 0 and v.get("excess", np.nan) > 0)
        neg = sum(1 for v in rec["segments"].values() if v.get("annual", np.nan) <= 0)
        if pos >= 2:
            rec["verdict"] = f"跨期成立（{pos}/3 段年化为正且跑赢基准）"
        elif neg >= 2:
            rec["verdict"] = f"证伪（{neg}/3 段年化为负）"
        else:
            rec["verdict"] = f"单一时期现象（仅 {pos}/3 段成立）"
        # 附上夏普符号供参考，但判决不依赖它
        rec["sharpe_signs"] = {k: (float(v.get("sharpe", np.nan))
                                   if np.isfinite(v.get("sharpe", np.nan)) else None)
                               for k, v in rec["segments"].items()}
        print(f"→ {k}: {rec['verdict']}", flush=True)
        out["signals"][k] = rec

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n→ {OUT}")


if __name__ == "__main__":
    main()