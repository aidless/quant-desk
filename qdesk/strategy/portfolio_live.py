"""组合层接真实面板：逐个量化「风险平价 / 波动率目标 / 回撤刹车」各贡献多少。

为什么必须逐项拆
----------------
`portfolio.py` 有 7/7 自检，但那些自检用的是合成数据，只能证明"部件会动"，
不能证明"部件有用"。组合层的三个部件都可能**净损害**：

  · 风险平价：把资金从高夏普信号挪给低夏普信号。若成分的相关性高（实测
    S3/S4 的 IC 相关 0.85），它只是把最好的稀释掉。
  · 波动率目标：用过去 20 日波动外推未来。若波动不聚集（无 GARCH 效应），
    它只是增加换手而不降低风险。
  · 回撤刹车：在回撤后减仓 = 在低位卖出。若策略是均值回归型（S4_turn 正是
    反转族），刹车会在最该加仓时砍仓。

所以判据只能是实测五档的阶梯对比：

  A  S4 原样                     基线
  B  S4 + 波动率目标             只加杠杆管理
  C  S4 + 波动率目标 + 刹车      再加回撤管理
  D  S3/S4/S6 风险平价            只加分散
  E  D + 波动率目标 + 刹车        全套

★ 判据先声明：**只有当某一档的 Calmar（年化/|最大回撤|）同时高于基线，
  且夏普不下降超过 0.05，才算该部件有净贡献。** 只看年化会被杠杆骗
  （加杠杆必然抬年化，也必然抬回撤）。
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
from . import panel_io, portfolio
from .run_all_market import apply_pool_to_panel, liquid_pool
from .split_test import stats

OUT = Path("out/portfolio_live.json")
REG = Path("signals/registry.jsonl")
BENCH = Path("cache/index/sh000300_2000.parquet")
LONG = Path("cache/panel_all.parquet")

KEYS = ["S3_lowvol", "S4_turn", "S6_pvdiv"]
BASE = "S4_turn"


def _ret_of(key: str, reg: dict, panel: MarketPanel, bench) -> pd.Series:
    s = reg[key]
    fr = fe.compute(s["expression"], panel, standardize=True)
    z = fr.values * s["sign"]
    cfg = bt.BacktestConfig(**{f: getattr(CONFIG.backtest, f)
                               for f in CONFIG.backtest.__dataclass_fields__})
    cfg.rebalance_days = s["rebalance_days"]
    res = bt.run(pd.DataFrame(z), panel, cfg, selection_sign=1, lag=1,
                 benchmark="external" if bench is not None else "equal_weight",
                 benchmark_ret=bench)
    return res.daily_ret.rename(key)


def main() -> None:
    reg = {json.loads(l)["key"]: json.loads(l)
           for l in REG.read_text(encoding="utf-8").splitlines() if l.strip()}
    long = pd.read_parquet(LONG)
    long = long[long["date"] >= "2019-01-01"]
    panel = MarketPanel(long, CONFIG.data)
    wide = panel_io.wide_dict(panel, allow_missing=True)
    mask = liquid_pool(wide, threshold=5e7, lookback=60)
    del wide

    # ★ 池必须是**逐日池**，与 run_all_market 完全一致。
    #
    #   这里踩过一次口径不一致：第一版用 `mask.sum(axis=0) >= 200` 固定成 4839 只
    #   （"至少 200 天在池内"的票），结果同一因子同一年份算出：
    #       run_all_market（逐日池，均值 2746 只）：年化 +6.87%  夏普 0.548
    #       portfolio_live（固定 4839 只）：        年化 +10.84% 夏普 0.753
    #   差 4 个百分点，两个数字都"看起来很正常"——这正是最危险的一类错误：
    #   不是代码报错，是两份产物各自自洽但对不上，谁也不知道哪个该信。
    #
    #   判据：**用逐日池**。理由不是"哪个数好看"，而是逐日池更接近实盘——
    #   今天成交额够的票明天未必够，固定池等于假设"2019 年就已知它以后一直能买"，
    #   那是未来函数。所有策略对比都必须用同一份逐日掩码。
    panel = apply_pool_to_panel(panel, mask)
    n_pool = mask.sum(axis=1)
    print(f"逐日流动性池：每日均值 {n_pool.mean():.0f} 只"
          f"（min {n_pool.min()} / max {n_pool.max()}），"
          f"曾入池 {mask.shape[1]} 只 × {len(panel.dates)} 日", flush=True)

    bench = None
    if BENCH.exists():
        b = pd.read_parquet(BENCH, columns=["date", "close"]).set_index("date")["close"].sort_index()
        bench = b.pct_change(fill_method=None).replace([np.inf, -np.inf], np.nan)
        bench = bench.where(bench.abs() <= 0.45)

    rets = {}
    for k in KEYS:
        r = _ret_of(k, reg, panel, bench)
        rets[k] = r
        print(f"  {k}: n={r.notna().sum()} 年化 {stats(r).get('annual', float('nan')):+.1%}",
              flush=True)
    R = pd.DataFrame(rets)

    out: dict = {"baseline": BASE, "components": KEYS, "variants": {}}

    def record(tag: str, r: pd.Series, note: str, extra: dict | None = None) -> None:
        st = stats(r)
        rec = {"annual": st.get("annual"), "vol": st.get("vol"),
               "sharpe": st.get("sharpe"), "max_dd": st.get("max_dd"),
               "calmar": st.get("calmar"), "note": note}
        if extra:
            rec.update(extra)
        out["variants"][tag] = rec
        print(f"{tag:<28} 年化 {st.get('annual', float('nan')):+7.1%}  "
              f"波动 {st.get('vol', float('nan')):6.1%}  "
              f"夏普 {st.get('sharpe', float('nan')):5.2f}  "
              f"回撤 {st.get('max_dd', float('nan')):7.1%}  "
              f"Calmar {st.get('calmar', float('nan')):5.2f}", flush=True)

    print(f"\n{'档':<28}{'年化':>10}{'波动':>8}{'夏普':>7}{'回撤':>9}{'Calmar':>8}")
    print("-" * 74)

    # A 基线
    record("A_S4_raw", R[BASE], "单信号原样")

    # B 只加波动率目标
    rB = R[BASE]
    k = portfolio.vol_target_scalar(rB, target_vol=0.15, lookback=20,
                                    min_leverage=0.2, max_leverage=2.0)
    rB_lev = rB * k
    record("B_S4_voltarget", rB_lev, "波动率目标 15%",
           {"avg_leverage": float(k.mean())})

    # C 再加回撤刹车
    nav_pre = (1 + rB_lev).cumprod()
    brake = portfolio.drawdown_brake(nav_pre, soft_dd=0.10, hard_dd=0.20).shift(1).fillna(1.0)
    record("C_S4_vt_brake", rB_lev * brake, "波目标+刹车",
           {"avg_brake": float(brake.mean()), "days_in_brake": int((brake < 0.99).sum())})

    # D 风险平价（三信号，不加杠杆/刹车）
    # 关掉杠杆与刹车：target_vol 设得极大 → k 恒为 max_leverage=1；
    # soft_dd 设得极大（hard_dd 必须严格大于 soft_dd）→ 刹车永不触发。
    pf = portfolio.build_portfolio(R, target_vol=1e6, min_leverage=1.0,
                                   max_leverage=1.0, soft_dd=0.99, hard_dd=1.5,
                                   rebalance_every=20)
    record("D_riskparity3", pf["base_return"], "三信号风险平价（无杠杆/刹车）",
           {"avg_weight": {c: float(pf["weights"][c].mean()) for c in R.columns}})

    # E 全套
    pf2 = portfolio.build_portfolio(R, target_vol=0.15, vol_lookback=20,
                                    rp_lookback=60, min_leverage=0.2,
                                    max_leverage=2.0, soft_dd=0.10,
                                    hard_dd=0.20, rebalance_every=20)
    record("E_rp3_vt_brake", pf2["net_return"], "风险平价+波目标+刹车",
           {"avg_leverage": pf2["stats"]["avg_leverage"],
            "avg_turnover": pf2["stats"]["avg_turnover"],
            "days_in_brake": pf2["stats"]["days_in_brake"]})

    # ---------- 机制诊断：为什么波动率目标反而抬高波动 ----------
    #
    # 猜想：k 在低波期升到上限 2x、高波期砍到 0.2x。对**反转族**策略，
    # 高波之后正是反弹最强的时候，砍仓位等于系统性错过反弹。
    # 判据：corr(k_t, r_{t+1}) 显著为负 → 机制成立（杠杆与未来收益反向）。
    kk = k.reindex(R.index)
    fwd1 = R[BASE].shift(-1)
    both = pd.concat([kk.rename("k"), fwd1.rename("fwd")], axis=1).dropna()
    c = float(both.corr().iloc[0, 1]) if len(both) > 30 else float("nan")
    hi_vol = both[both["k"] < both["k"].median()]
    print(f"\n机制诊断：k 均值 {kk.mean():.3f}（>1 表示净加杠杆），"
          f"k∈[{kk.min():.2f},{kk.max():.2f}]，"
          f"corr(k_t, r_(t+1)) = {c:+.3f}")
    print(f"  低杠杆日（k 低于中位）次日平均收益 {hi_vol['fwd'].mean():+.5f}"
          f"  vs 全样本 {both['fwd'].mean():+.5f}")
    out["voltarget_mechanism"] = {
        "k_mean": float(kk.mean()), "k_min": float(kk.min()), "k_max": float(kk.max()),
        "corr_k_next_ret": c,
        "next_ret_when_low_k": float(hi_vol["fwd"].mean()),
        "next_ret_all": float(both["fwd"].mean()),
    }

    # ---------- 口径自检：夏普必须与引擎一致 ----------
    # ★ 这条是被真实数据逼出来的：split_test.stats 曾用 `几何年化/年化波动`，
    #   与引擎的 `mean/std*√252` 差 0.06（0.4946 vs 0.548）。同一条净值两个夏普，
    #   两边都"看起来正常"，只能靠交叉核对发现。
    from ..backtest.metrics import sharpe as engine_sharpe
    a_ret = R[BASE]
    mine = stats(a_ret).get("sharpe", float("nan"))
    theirs = engine_sharpe(a_ret)
    assert abs(mine - theirs) < 0.01, (
        f"口径不一致：本模块夏普 {mine:.4f} vs 引擎 {theirs:.4f}（差 "
        f"{abs(mine-theirs):.4f}）。stats() 必须用算术口径 mean/std*√252。")
    print(f"\n口径自检：本模块夏普 {mine:.4f} = 引擎夏普 {theirs:.4f}  PASS")
    out["sharpe_consistency"] = {"stats": mine, "engine": theirs,
                                 "abs_diff": abs(mine - theirs)}

    # 判据：逐档对比基线
    base = out["variants"]["A_S4_raw"]
    print("\n判据（Calmar 高于基线 且 夏普下降 ≤0.05 才算有净贡献）：")
    verdicts = {}
    for tag, v in out["variants"].items():
        if tag == "A_S4_raw":
            continue
        d_calmar = v["calmar"] - base["calmar"]
        d_sharpe = v["sharpe"] - base["sharpe"]
        ok = (d_calmar > 0) and (d_sharpe >= -0.05)
        verdicts[tag] = {"d_calmar": d_calmar, "d_sharpe": d_sharpe,
                         "contributes": bool(ok)}
        print(f"  {tag:<28} ΔCalmar {d_calmar:+.2f}  Δ夏普 {d_sharpe:+.2f}  "
              f"→ {'有净贡献' if ok else '无净贡献'}")
    out["verdicts"] = verdicts

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n→ {OUT}")


if __name__ == "__main__":
    main()