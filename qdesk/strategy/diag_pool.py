"""拆解"全池化后所有信号都是 -30%"这件事：池子 / 选股 / 成本，各占多少。

为什么要做这个
--------------
池化修好后 11 条信号净收益全部落在 -30% ~ -35%，整齐得反常。
「整齐」不是证据，是信号——它可能是
  (a) 池子本身在这段时间就是负收益（那就与信号无关）；
  (b) 选股真的差（IC 为负或接近零，选出来的都是输家）；
  (c) 成本吃掉一切（换手极高 × 20bp 单边）；
  (d) 引擎在池化后算错了收益。
四条必须分开量，否则会像前面三次一样把仪器 bug 当成结论。

四组对照（同一段行情、同一份池化掩码、同一套成本口径）
-----------------------------------------------------
A  池内等权，买入持有（不调仓）        → 只测"池子本身"
B  池内等权，每 5 日回到等权（无选股）    → A + 调仓成本
C  随机选 60 只，每 5 日换一遍           → 选股随机时的净收益基线
D  S1_rev5 选股，零成本                  → 选股能力（不含成本）
E  S1_rev5 选股，含成本                  → D + 成本（应当等于引擎报的 -34.7%）

判读
----
- 若 A 显著为负 → 结论是"这段行情的流动性池本身不好"，信号判决不受影响但也不能归因于信号；
- 若 A 正常而 D 很负 → 选股反向，信号真的差（与 IC 负号一致）；
- 若 D 正常而 E 很负 → 成本主导，换手必须降，或调仓周期必须拉长；
- 若 B 与 A 差得离谱 → 成本模型或调仓逻辑有问题。
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import CONFIG
from ..data.store import MarketPanel
from . import panel_io
from .run_all_market import apply_pool_to_panel, apply_pool_to_wide, dynamic_pool, load_panel

BENCH = Path("cache/index/sh000300_2000.parquet")
OUT = Path("out/diag_pool.json")


def _ann(nav: pd.Series) -> float:
    if len(nav) < 2 or not np.isfinite(nav.iloc[-1]) or nav.iloc[-1] <= 0:
        return float("nan")
    return float(nav.iloc[-1] ** (252.0 / (len(nav) - 1)) - 1.0)


def _nav_from_ret(r: pd.Series) -> pd.Series:
    return (1.0 + r.fillna(0.0)).cumprod()


def run_weighted(panel: MarketPanel, weights: pd.DataFrame, cost_bp: float,
                 lag: int = 1) -> dict:
    """给定目标权重（只在调仓日有值），跑一遍净值。cost_bp 是单边换手成本。"""
    ret = panel.ret
    dates = ret.index
    codes = ret.columns
    w = weights.reindex(index=dates, columns=codes)
    # 只在调仓日换仓：其余日子沿用上一期权重（买入持有到下一调仓日）
    live = w.ffill()
    live = live.shift(lag)                      # T 日权重 T+1 才吃收益
    live = live.fillna(0.0)
    gross = (live * ret.fillna(0.0)).sum(axis=1)

    # 成本 = 权重变动绝对值 × 单边成本
    dw = live.diff().abs().sum(axis=1).fillna(live.abs().sum(axis=1))
    cost = dw * (cost_bp / 1e4)
    net = gross - cost
    return {
        "gross_ret": gross, "net_ret": net, "cost": cost, "turnover": dw,
        "ann_gross": _ann(_nav_from_ret(gross)),
        "ann_net": _ann(_nav_from_ret(net)),
        "ann_cost": _ann(_nav_from_ret(gross)) - _ann(_nav_from_ret(net)),
        "avg_turnover": float(dw.mean()),
        "n_days": int(len(net)),
    }


def main() -> None:
    cfg = CONFIG.backtest
    cost_bp = cfg.commission_bp * 2 + cfg.slippage_bp * 2 + (cfg.stamp_bp * 0.5)
    # 双边口径：买 佣金+滑点，卖 佣金+滑点+印花；平均单边 ≈ 上述
    print(f"成本参数：commission {cfg.commission_bp}bp ×2 + slippage {cfg.slippage_bp}bp ×2 "
          f"+ stamp {cfg.stamp_bp}bp(仅卖,折半) → 单边约 {cost_bp:.2f}bp", flush=True)

    panel0 = load_panel("2019-01-01", None)
    wide0 = panel_io.wide_dict(panel0, allow_missing=True)
    mask = dynamic_pool(wide0, top_n=300, lookback=60)
    wide = apply_pool_to_wide(wide0, mask)
    panel = apply_pool_to_panel(panel0, mask)
    print(f"面板 {len(panel.codes)} 只（池内）× {len(panel.dates)} 日", flush=True)

    # 池内日收益（等权）
    pool_ret = panel.ret.mean(axis=1)

    out: dict = {"cost_bp_one_way": cost_bp}

    # ---- A: 池内等权买入持有（权重视为常数，不调仓）----
    navA = _nav_from_ret(pool_ret)
    out["A_pool_equal_buyhold"] = {"ann": _ann(navA), "n_days": int(len(navA))}
    print(f"A 池内等权买入持有      年化 {_ann(navA):+.1%}", flush=True)

    # ---- A2: 池内等权、每日回到等权（不看未来，仅作成本上限参考）----
    w_daily = panel.close.notna().astype(float)
    w_daily = w_daily.div(w_daily.sum(axis=1).replace(0, np.nan), axis=0)
    a2 = run_weighted(panel, w_daily, cost_bp)
    out["A2_pool_equal_daily"] = {"ann_gross": a2["ann_gross"], "ann_net": a2["ann_net"],
                                  "ann_cost": a2["ann_cost"],
                                  "avg_turnover": a2["avg_turnover"]}
    print(f"A2 池内等权每日回平     毛 {a2['ann_gross']:+.1%}  净 {a2['ann_net']:+.1%}  "
          f"(成本 {a2['ann_gross']-a2['ann_net']:.1%}, 日均换手 {a2['avg_turnover']:.2f})", flush=True)

    # ---- B: 池内等权，每 5 日回平 ----
    dates = panel.dates
    rb = dates[::5]
    w5 = pd.DataFrame(np.nan, index=dates, columns=panel.codes)
    presence = panel.close.notna()
    for d in rb:
        row = presence.loc[d]
        n = int(row.sum())
        if n:
            w5.loc[d, :] = 0.0                # ★ 整行清零，防止 ffill 累加
            w5.loc[d, row[row].index] = 1.0 / n
    b = run_weighted(panel, w5, cost_bp)
    out["B_pool_equal_5d"] = {"ann_gross": b["ann_gross"], "ann_net": b["ann_net"],
                              "ann_cost": b["ann_gross"] - b["ann_net"],
                              "avg_turnover": b["avg_turnover"]}
    print(f"B  池内等权每5日回平     毛 {b['ann_gross']:+.1%}  净 {b['ann_net']:+.1%}  "
          f"(成本 {b['ann_gross']-b['ann_net']:.1%}, 日均换手 {b['avg_turnover']:.2f})", flush=True)

    # ---- C: 随机选股，每 5 日换一遍（20 个种子）----
    #
    # ★ 必须先整行清零再赋值：`w` 初值全 NaN、只在调仓日给被选中的票赋值，
    #   ffill 会把**上一期未被选中的票的权重**原样带过来，于是每期权重继续累加。
    #   第一次跑 C 得到 −61.3%、D 得到 −66.2%，而 A（池内等权买入持有）只有 −6.6%：
    #   那不是策略差，是权重和从 1.0 涨到了几十。
    #   回测引擎 `_target_weights` 里有一行 `target.loc[rb_dates] = fillna(0.0)`
    #   就是干这个的，本诊断脚本漏了。
    rng = np.random.default_rng(20261205)
    rnd = []
    for s in range(20):
        w = pd.DataFrame(np.nan, index=dates, columns=panel.codes)
        for d in rb:
            row = presence.loc[d]
            cand = row[row].index
            if len(cand) < 60:
                continue
            pick = rng.choice(cand, size=60, replace=False)
            w.loc[d, :] = 0.0                 # ★ 整行清零，防止 ffill 累加
            w.loc[d, pick] = 1.0 / 60.0
        c = run_weighted(panel, w, cost_bp)
        rnd.append({"ann_gross": c["ann_gross"], "ann_net": c["ann_net"],
                    "avg_turnover": c["avg_turnover"]})
    gross_arr = np.array([r["ann_gross"] for r in rnd])
    net_arr = np.array([r["ann_net"] for r in rnd])
    out["C_random60_5d"] = {
        "ann_gross_mean": float(gross_arr.mean()), "ann_gross_sd": float(gross_arr.std()),
        "ann_net_mean": float(net_arr.mean()), "ann_net_sd": float(net_arr.std()),
        "avg_turnover_mean": float(np.mean([r["avg_turnover"] for r in rnd])),
        "n_seeds": len(rnd),
    }
    print(f"C  随机60只每5日换        毛 {gross_arr.mean():+.1%}±{gross_arr.std():.1%}  "
          f"净 {net_arr.mean():+.1%}±{net_arr.std():.1%}", flush=True)

    # ---- D/E: S1_rev5 选股（-5 日收益），零成本 / 含成本 ----
    from ..factors import engine as fe

    fr = fe.compute("-(close / delay(close, 5) - 1)", panel, standardize=True)
    ranked = fr.values.rank(axis=1, pct=True)
    w_sig = pd.DataFrame(np.nan, index=dates, columns=panel.codes)
    trad = panel.tradable(cfg.min_amount)
    for d in rb:
        r = ranked.loc[d].dropna()
        if len(r) == 0:
            continue
        t = trad.loc[d].reindex(r.index).fillna(False).astype(bool)
        r = r[t]
        if len(r) < cfg.min_holdings:
            continue
        n_pick = int(np.clip(round(len(r) * cfg.top_frac), cfg.min_holdings, cfg.max_holdings))
        pick = r.nlargest(min(n_pick, len(r))).index
        w_sig.loc[d, :] = 0.0                 # ★ 整行清零，防止 ffill 累加
        w_sig.loc[d, pick] = 1.0 / len(pick)

    d0 = run_weighted(panel, w_sig, 0.0)
    e0 = run_weighted(panel, w_sig, cost_bp)
    out["D_S1_zero_cost"] = {"ann_gross": d0["ann_gross"], "avg_turnover": d0["avg_turnover"]}
    out["E_S1_with_cost"] = {"ann_gross": e0["ann_gross"], "ann_net": e0["ann_net"],
                             "ann_cost": e0["ann_gross"] - e0["ann_net"],
                             "avg_turnover": e0["avg_turnover"]}
    print(f"D  S1_rev5 零成本         年化 {d0['ann_gross']:+.1%}  (日均换手 {d0['avg_turnover']:.2f})", flush=True)
    print(f"E  S1_rev5 含成本         毛 {e0['ann_gross']:+.1%}  净 {e0['ann_net']:+.1%}  "
          f"(成本 {e0['ann_gross']-e0['ann_net']:.1%})", flush=True)

    # ---- 基准 ----
    if BENCH.exists():
        b = pd.read_parquet(BENCH, columns=["date", "close"]).set_index("date")["close"].sort_index()
        r = b.pct_change(fill_method=None).dropna()
        out["bench_sh000300"] = {"ann": _ann(_nav_from_ret(r))}
        print(f"基准 沪深300             年化 {out['bench_sh000300']['ann']:+.1%}", flush=True)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n→ {OUT}")


if __name__ == "__main__":
    main()
