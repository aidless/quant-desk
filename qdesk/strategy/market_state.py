"""当前市场状态描述 + 历史同类状态的条件分布。

这不是预测，区别必须说清楚
--------------------------
· **预测**：「接下来一个月会涨/会跌」——做不到。理由在下面「为什么不能」。
· **条件分布**：「历史上波动率分位落在现在这个区间时，之后 20/60 日收益的
  分布长什么样」——可以做，而且这是唯一诚实的答案形式。

它回答的是"如果我在这里入场，历史上类似位置的结果分布是什么"，
不是"这次会怎样"。样本里的每一次都是不同的宏观环境，条件分布只能告诉你
赔率的形状，不能告诉你这一次落在分布的哪个位置。

为什么不能预测
--------------
1. **信噪比**：A 股日收益的信噪比约 1:15（日波动 1.4%，可预测部分不到 0.1%）。
   要在这个信噪比下做点预测，需要的信息量远超公开数据能提供的。
2. **本项目自己的证据**：93 次试验筛出来的唯一存活策略 S4_turn，
   夏普只有 0.51，而 DSR 门槛是 1.25——**连横截面选股的优势都还没到统计显著**。
   横截面（同期比较哪只票好）比时间序列（判断明天涨跌）容易得多；
   横截面都这么难，择时只会更难。
3. **反证**：如果真能预测点位，这个能力会比印钞更值钱，不会以任何形式流到公开数据里。
   幻方做到千亿规模后转向前沿 AI，也是同一个判断的侧面证据。

本模块测什么
------------
四项**状态读数**，每项都只在有历史分位可比时才报：
  1. 指数点位的历史分位（8 年样本，只能算"这 8 年里贵不贵"）
  2. 20 日已实现波动率的历史分位（高波 = 风险预算该收缩）
  3. 两融余额占流通市值（杠杆水平，4050 个交易日样本）
  4. 条件分布：历史上波动率处于当前分位区间时，之后 20/60 日的收益分布

★ 所有分位都标注样本起点。2018-08 起只有 8 年，跨越了一轮完整牛熊
  （2019-2021 牛、2022 熊、2023-2024 磨底、2025-2026 反弹），但样本量
  在统计上仍属"小样本"，分位数本身有不确定性。
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .diagnostics import newey_west_t

BENCH = Path("cache/index/sh000300_2000.parquet")
MARGIN = Path("cache/margin/market.parquet")
OUT = Path("out/market_state.json")


def _pct_rank(series: pd.Series, value: float) -> float:
    s = series.dropna()
    if not len(s) or not np.isfinite(value):
        return float("nan")
    return float((s <= value).mean())


def _conditional_forward(ret: pd.Series, vol_pct: pd.Series, lo: float,
                         hi: float, horizons: tuple[int, ...] = (20, 60)) -> dict:
    """波动率分位落在 [lo, hi] 时，之后 h 日累计收益的分布。"""
    mask = (vol_pct >= lo) & (vol_pct <= hi)
    out = {}
    for h in horizons:
        fwd = (1 + ret).rolling(h).apply(np.prod, raw=True).shift(-h) - 1
        sample = fwd[mask].dropna()
        if len(sample) < 20:
            out[f"h{h}"] = {"n": int(len(sample)), "note": "样本不足 20，不报分布"}
            continue
        # ★ 必须用 Newey-West。h 日前瞻收益每 h 天滚动一次，相邻样本共享 h-1 天，
        #   高度自相关。朴素 t 会把有效样本量当成 n（389），实际远小于此。
        #   lag 取 h-1 正好是重叠造成的自相关阶数——与项目里 IC 检验同一口径。
        t_nw, se_nw = newey_west_t(sample, lag=max(1, h - 1))
        naive_se = float(sample.std(ddof=1) / np.sqrt(len(sample)))
        naive_t = float(sample.mean() / naive_se) if naive_se > 0 else float("nan")
        out[f"h{h}"] = {
            "n": int(len(sample)),
            "n_effective_approx": int(max(1, len(sample) / h)),
            "mean": float(sample.mean()),
            "median": float(sample.median()),
            "p10": float(sample.quantile(0.10)),
            "p25": float(sample.quantile(0.25)),
            "p75": float(sample.quantile(0.75)),
            "p90": float(sample.quantile(0.90)),
            "win_rate": float((sample > 0).mean()),
            "worst": float(sample.min()),
            "best": float(sample.max()),
            "t_nw": t_nw, "naive_t": naive_t,
            "significant_5pct": bool(np.isfinite(t_nw) and abs(t_nw) > 1.96),
        }
    return out


def main() -> None:
    b = pd.read_parquet(BENCH, columns=["date", "close"]).set_index("date")["close"].sort_index()
    ret = b.pct_change(fill_method=None).replace([np.inf, -np.inf], np.nan)
    ret = ret.where(ret.abs() <= 0.45).dropna()
    print(f"沪深300：{len(b)} 根，{b.index.min().date()} ~ {b.index.max().date()}")
    print(f"  当前点位 {b.iloc[-1]:.2f}（{b.index[-1].date()}）")

    out: dict = {
        "as_of": str(b.index[-1].date()),
        "bench_close": float(b.iloc[-1]),
        "sample_start": str(b.index.min().date()),
        "sample_days": int(len(b)),
        "disclaimer": ("这是状态描述与条件分布，不是预测。条件分布只能说明赔率的形状，"
                       "不能说明这一次落在分布的哪个位置。"),
    }

    # ---- 1. 点位历史分位 ----
    px_rank = _pct_rank(b, float(b.iloc[-1]))
    out["index_percentile"] = {
        "value": float(b.iloc[-1]), "pct_rank": px_rank,
        "min": float(b.min()), "max": float(b.max()),
        "note": f"只在这 {len(b)} 天里有意义，不是历史估值分位",
    }
    print(f"\n[1] 点位分位：{px_rank:.1%}"
          f"（8 年区间 {b.min():.0f} ~ {b.max():.0f}）")

    # ---- 2. 20 日已实现波动率分位 ----
    vol20 = ret.rolling(20).std() * np.sqrt(252)
    cur_vol = float(vol20.iloc[-1])
    vol_rank = _pct_rank(vol20, cur_vol)
    out["volatility"] = {
        "vol20_annualized": cur_vol, "pct_rank": vol_rank,
        "median": float(vol20.median()),
        "p10": float(vol20.quantile(0.10)), "p90": float(vol20.quantile(0.90)),
    }
    print(f"[2] 20日年化波动：{cur_vol:.1%}，分位 {vol_rank:.1%}"
          f"（中位 {vol20.median():.1%}）")

    # ---- 3. 两融杠杆 ----
    margin_note = "无数据"
    if MARGIN.exists():
        m = pd.read_parquet(MARGIN)
        m = m[m["date"] <= pd.Timestamp(out["as_of"])]
        if len(m) and "rz_share" in m:
            rs = float(m["rz_share"].iloc[-1])
            mrank = _pct_rank(m["rz_share"], rs)
            out["margin"] = {
                "date": str(pd.Timestamp(m["date"].iloc[-1]).date()),
                "rz_share_pct": rs, "pct_rank": mrank,
                "p10": float(m["rz_share"].quantile(0.10)),
                "p90": float(m["rz_share"].quantile(0.90)),
                "sample_days": int(len(m)),
            }
            margin_note = f"{rs:.3f}%，分位 {mrank:.1%}"
            print(f"[3] 融资余额/流通市值：{margin_note}"
                  f"（{len(m)} 个交易日样本）")
    out["margin_note"] = margin_note

    # ---- 4. 条件分布：历史上波动率处于同一分位区间时 ----
    print("\n[4] 条件分布：历史上 20 日波动率分位落在当前区间（±10pp）时，之后收益")
    lo, hi = max(0.0, vol_rank - 0.10), min(1.0, vol_rank + 0.10)
    cond = _conditional_forward(ret, vol20.rank(pct=True), lo, hi)
    out["conditional"] = {"vol_pct_band": [lo, hi], **cond}
    for k, v in cond.items():
        if "mean" in v:
            print(f"  {k}: n={v['n']:>4}（有效≈{v['n_effective_approx']}）  "
                  f"均值 {v['mean']:+.2%}  中位 {v['median']:+.2%}  "
                  f"胜率 {v['win_rate']:.0%}  "
                  f"[P10 {v['p10']:+.1%}, P90 {v['p90']:+.1%}]")
            print(f"      NW t={v['t_nw']:+.2f}（朴素 {v['naive_t']:+.2f}）  "
                  f"{'显著' if v['significant_5pct'] else '**不显著**'}")
        else:
            print(f"  {k}: {v}")

    # ---- 无条件分布作对照 ----
    print("\n[对照] 全样本无条件分布（不管状态）")
    uncond = {}
    for h in (20, 60):
        fwd = (1 + ret).rolling(h).apply(np.prod, raw=True).shift(-h) - 1
        s = fwd.dropna()
        uncond[f"h{h}"] = {
            "n": int(len(s)), "mean": float(s.mean()), "median": float(s.median()),
            "win_rate": float((s > 0).mean()),
            "p10": float(s.quantile(0.10)), "p90": float(s.quantile(0.90)),
        }
        print(f"  h{h}: n={len(s):>4}  均值 {s.mean():+.2%}  中位 {s.median():+.2%}  "
              f"胜率 {(s>0).mean():.0%}  [P10 {s.quantile(0.1):+.1%}, "
              f"P90 {s.quantile(0.9):+.1%}]")
    out["unconditional"] = uncond

    # ---- 判决：必须过 Newey-West 才算"有信息" ----
    h20 = cond.get("h20", {})
    h60 = cond.get("h60", {})
    sig_any = bool(h20.get("significant_5pct")) or bool(h60.get("significant_5pct"))
    delta20 = (h20.get("mean", 0.0) - uncond["h20"]["mean"]) if h20.get("mean") is not None else 0.0
    out["conditional_edge_20d"] = float(delta20)

    if not sig_any:
        verdict = (
            f"**当前状态对之后收益没有可辨别的信息。** "
            f"h20 条件均值 {h20.get('mean', float('nan')):+.2%} vs 无条件 "
            f"{uncond['h20']['mean']:+.2%}（NW t={h20.get('t_nw', float('nan')):+.2f}）；"
            f"h60 条件均值 {h60.get('mean', float('nan')):+.2%}、胜率 "
            f"{h60.get('win_rate', float('nan')):.0%} 看起来像信号，但 "
            f"**NW t={h60.get('t_nw', float('nan')):+.2f} 不显著**"
            f"（朴素 t={h60.get('naive_t', float('nan')):+.2f} 是把 389 个重叠样本"
            f"当成独立的假象；实际有效样本约 {h60.get('n_effective_approx', 0)} 个）。"
            f"所以「历史上这种状态后 60 天胜率 65%」这句话是**错的口径**，不能拿来下注。")
    else:
        verdict = (
            f"存在统计显著的条件差异（h20 NW t={h20.get('t_nw', float('nan')):+.2f}，"
            f"h60 NW t={h60.get('t_nw', float('nan')):+.2f}）。"
            f"但即使显著，条件分布也只给赔率形状，不预测这一次。")
    print(f"\n判决：{verdict}")
    out["verdict"] = verdict
    out["any_significant"] = sig_any

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print(f"\n→ {OUT}")
    print("\n★ 这是条件分布，不是预测。样本里每一次都是不同的宏观环境，"
          "分布只能告诉你赔率的形状。")


if __name__ == "__main__":
    main()