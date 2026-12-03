"""样本外验证：把 7 年切成两个互不重叠的段，同一个因子在两段分别报告。

为什么这是唯一能真正提升置信度的做法
----------------------------------
DSR 门槛 SR0≈1.25 是 93 次试验推上去的。继续加因子只会把试验数推得更高，
门槛更高，永远过不去。而**样本外检验不增加试验数**：因子、参数、方向
全部照注册原样搬过去，只看它在没被用来挑选的那一段上还剩多少。

★ 踩过的坑（必须记住）：`bt.run` 里有两行
    dates = panel.dates
    factor = factor.reindex(index=dates, columns=codes)
  ——**引擎会把因子强制 reindex 到传入 panel 的全部日期**。
  所以只切 factor 而不切 panel，两段都会跑满 1920 天（第一版就踩了这个：
  train 和 test 都报 n=1920，看数字像是"稳定"，其实是同一段数据算了两次）。
  正确做法是给每段单独构造 MarketPanel。

切分与纪律
----------
训练段 2019-01-02 ~ 2022-12-30（1051 日）
检验段 2023-01-03 ~ 2026-12-02（948 日）
两段之间不留缓冲：因子最长窗口 60 日 + horizon 20 日，切点前 80 日的
数据在训练段里，检验段第一个调仓日的因子值才完整——不构成跨段泄露。

纪律（写死，不许事后改）
------------------------
1. 两段的因子表达式、方向、horizon、调仓频率**完全相同**，一律取自注册表。
2. 两段都要报，**不许只报好的那一半**。
3. 若检验段夏普低于训练段的一半，判「不稳定」；若符号反转，判「证伪」。
4. 本轮不据此调整任何东西。要调就开新的预注册，并把试验数加上去。

输出
----
out/split_test.json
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
from . import fast_ic
from .run_all_market import liquid_pool
from . import panel_io

OUT = Path("out/split_test.json")
REG = Path("signals/registry.jsonl")
BENCH = Path("cache/index/sh000300_2000.parquet")
LONG = Path("cache/panel_all.parquet")

KEYS = ["S3_lowvol", "S4_turn", "S6_pvdiv"]
SPLIT = pd.Timestamp("2023-01-03")


def stats(r: pd.Series) -> dict:
    r = pd.Series(r).dropna()
    if len(r) < 30:
        return {"n": int(len(r))}
    nav = (1.0 + r).cumprod()
    n = len(nav)
    ann = float(nav.iloc[-1] ** (252.0 / n) - 1.0)
    vol = float(r.std(ddof=1) * np.sqrt(252))
    # ★ 夏普必须用**算术**口径，与 qdesk/backtest/metrics.py 的 sharpe() 一致：
    #       sharpe = mean(日收益) / std(日收益) × √252
    #   这里曾写成 `ann / vol`（几何年化 / 年化波动），同一段净值算出来是 0.4946，
    #   而引擎给 0.548——差 0.06，两边都"看起来正常"。
    #   几何年化在波动大时系统性低于算术均值，所以 `ann/vol` 恒小于标准夏普；
    #   净值跌得越狠差得越多。两个数放一起比会得出错误结论。
    #   保留 `geo_ann_over_vol` 字段备查，但判决一律用 `sharpe`。
    sr = float(r.mean() / r.std(ddof=1) * np.sqrt(252.0)) if r.std(ddof=1) > 0 else float("nan")
    geo_sr = ann / vol if vol > 0 else float("nan")
    dd = float((nav / nav.cummax() - 1.0).min())
    win = float((r > 0).mean())
    pos = r[r > 0].mean() if (r > 0).any() else np.nan
    neg = r[r < 0].mean() if (r < 0).any() else np.nan
    return {"n": int(n), "annual": ann, "vol": vol, "sharpe": sr,
            "geo_ann_over_vol": geo_sr,
            "max_dd": dd, "calmar": ann / abs(dd) if dd else float("nan"),
            "win_rate": win,
            "payoff": float(pos / abs(neg)) if (neg and np.isfinite(neg)) else float("nan")}


def main() -> None:
    reg = {json.loads(l)["key"]: json.loads(l)
           for l in REG.read_text(encoding="utf-8").splitlines() if l.strip()}

    long = pd.read_parquet(LONG)
    long = long[long["date"] >= "2019-01-01"]
    dates_all = pd.DatetimeIndex(sorted(long["date"].unique()))

    # 池：用全段的流动性定义，避免两段池子不同导致不可比
    p_all = MarketPanel(long, CONFIG.data)
    wide_all = panel_io.wide_dict(p_all, allow_missing=True)
    mask = liquid_pool(wide_all, threshold=5e7, lookback=60)
    # 全段入池天数够多的票（避免只在某一段出现过的票让两段池不可比）
    codes = list(mask.columns[mask.sum(axis=0) >= 200])
    del wide_all
    print(f"两段共用的池：{len(codes)} 只", flush=True)

    bench = None
    if BENCH.exists():
        b = pd.read_parquet(BENCH, columns=["date", "close"]).set_index("date")["close"].sort_index()
        bench = b.pct_change(fill_method=None).replace([np.inf, -np.inf], np.nan)
        bench = bench.where(bench.abs() <= 0.45)

    segs = {
        "train": (dates_all[0], SPLIT),
        "test": (SPLIT, pd.Timestamp(dates_all[-1]) + pd.Timedelta("1D")),
    }
    panels = {}
    for tag, (lo, hi) in segs.items():
        sub = long[(long["date"] >= lo) & (long["date"] < hi)]
        panels[tag] = MarketPanel(sub, CONFIG.data)
        n_d = len(panels[tag].dates)
        print(f"{tag}: {n_d} 日 {panels[tag].dates[0].date()} ~ "
              f"{panels[tag].dates[-1].date()}", flush=True)

    out: dict = {"split": str(SPLIT.date()), "codes": len(codes),
                 "signals": {}, "bench": {}}

    for tag in segs:
        if bench is None:
            continue
        lo, hi = segs[tag]
        br = bench[(bench.index >= lo) & (bench.index < hi)]
        out["bench"][tag] = stats(br)
        print(f"基准 {tag}: 年化 {out['bench'][tag].get('annual', float('nan')):+.1%}  "
              f"夏普 {out['bench'][tag].get('sharpe', float('nan')):.2f}  "
              f"回撤 {out['bench'][tag].get('max_dd', float('nan')):.1%}", flush=True)

    for k in KEYS:
        s = reg[k]
        res: dict = {"horizon": s["horizon"], "rebalance_days": s["rebalance_days"],
                     "expression": s["expression"], "sign": s["sign"], "segments": {}}
        for tag, panel in panels.items():
            fr = fe.compute(s["expression"], panel, standardize=True)
            # 只保留两段共用的池（否则两段的标的集不同，不可比）
            fv = fr.values.loc[:, [c for c in fr.values.columns if c in codes]]
            fr.values = fv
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
            st["ic_t_naive"] = float(ic.mean() / (ic.std(ddof=1) / np.sqrt(len(ic)))) if len(ic) > 2 else float("nan")
            st["excess"] = (st.get("annual", np.nan)
                            - out["bench"].get(tag, {}).get("annual", np.nan))
            res["segments"][tag] = st
            print(f"\n{k} [{tag}] n={st.get('n')}  IC {st['ic_mean']:+.4f}  "
                  f"年化 {st.get('annual', float('nan')):+.1%}  "
                  f"夏普 {st.get('sharpe', float('nan')):.2f}  "
                  f"回撤 {st.get('max_dd', float('nan')):.1%}  "
                  f"超额 {st['excess']:+.1%}", flush=True)

        tr = res["segments"].get("train", {})
        te = res["segments"].get("test", {})
        sr_tr, sr_te = tr.get("sharpe", np.nan), te.get("sharpe", np.nan)
        if not np.isfinite(sr_tr) or not np.isfinite(sr_te):
            res["stability"] = "无数据"
        elif sr_te < 0:
            res["stability"] = f"证伪（检验段夏普 {sr_te:.2f} < 0）"
        elif sr_te < 0.5 * sr_tr:
            res["stability"] = f"不稳定（检验段 {sr_te:.2f} < 训练段 {sr_tr:.2f} 的一半）"
        else:
            res["stability"] = f"稳定（检验段 {sr_te:.2f} / 训练段 {sr_tr:.2f}）"
        print(f"→ {k}: {res['stability']}", flush=True)
        out["signals"][k] = res

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n→ {OUT}")


if __name__ == "__main__":
    main()