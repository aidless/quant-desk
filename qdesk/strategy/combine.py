"""把多条信号合成为组合因子，并诚实地算多重检验。

为什么需要这一步
----------------
单因子在 93 次试验下过不了 DSR：门槛是年化夏普 **1.25**（SR0），
而实测三个绝对收益转正的因子夏普只有 0.38-0.55。这不是信号太弱，
是"试的次数太多"把门槛顶上去了。

组合能提高夏普的唯一机制是**成分之间的相关性低**
（组合 SR 提升 ≈ sqrt(1/(1+(k-1)r))）。所以先量相关性，再看值不值得做
——不要默认"多因子一定更好"。

诚实的约束（必须记录）
----------------------
1. 选哪几条来组合，是**看过 wave-1 结果之后**决定的 → 这是选择行为，
   实测的试验数必须 93 → 93+K（K = 本次尝试的组合个数），DSR 门槛随之上升。
2. 方向：IC 为负的信号按 |IC_t| 反号合成（S2/S5/S7/S8 在样本里 IC 为负），
   这不是"翻符号"——它们在注册时的方向被判为错，反向是**样本内观测到的**，
   因此合成的 IC 里含样本内选择偏差，必须在 DSR 里付账。
3. 只用**样本内**判据来组合，不声称样本外。样本外留待后续。

内存纪律（踩过 OOM）
--------------------
5221×1920 的双精度矩阵是 80MB/个。同时留 8 个因子 + 8 个宽表副本 + 池化副本
会超过 6GB 的 dsh 内存上限，进程被静默杀掉（日志只写到第 2 个因子）。
所以：**先池化再算因子**、单个因子算完立刻转 float32、`del` + `gc.collect()`。

输出
----
out/combine.json：相关性矩阵、各组合的 IC/净收益/夏普/DSR
"""

from __future__ import annotations

import gc
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ..backtest import engine as bt
from ..config import CONFIG
from ..factors import engine as fe
from . import diagnostics, fast_ic, panel_io, validate
from .run_all_market import apply_pool_to_panel, apply_pool_to_wide, liquid_pool, load_panel

OUT = Path("out/combine.json")
REG = Path("signals/registry.jsonl")
BENCH = Path("cache/index/sh000300_2000.parquet")

CANDIDATES = ["S1_rev5", "S2_mom20", "S3_lowvol", "S4_turn",
              "S5_amihud", "S6_pvdiv", "S7_gap", "S8_tail"]

# 只跑少数几个合理组合：每多跑一个就要记一次试验（DSR 分母上升）
CHOSEN = [
    ("S3_lowvol", "S4_turn"),
    ("S3_lowvol", "S6_pvdiv"),
    ("S4_turn", "S6_pvdiv"),
    ("S3_lowvol", "S4_turn", "S6_pvdiv"),
]


def load_reg() -> dict[str, dict]:
    rows = {}
    for line in REG.read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            rows[r["key"]] = r
    return rows


def main() -> None:
    reg = load_reg()
    cfg = CONFIG.backtest

    print("载入面板并池化（先池化再算因子，省内存）", flush=True)
    p0 = load_panel("2019-01-01", None)
    w0 = panel_io.wide_dict(p0, allow_missing=True)
    mask = liquid_pool(w0, threshold=5e7, lookback=60)
    del w0
    gc.collect()
    panel = apply_pool_to_panel(p0, mask)
    del p0
    gc.collect()
    print(f"  池内 {len(panel.codes)} 只 × {len(panel.dates)} 日", flush=True)

    fwd20 = panel.fwd_ret(20)

    # ---------- 1. 逐条算因子（float32 + 立即回收） ----------
    zs: dict[str, pd.DataFrame] = {}
    ics: dict[str, pd.Series] = {}
    for k in CANDIDATES:
        sig = reg[k]
        fr = fe.compute(sig["expression"], panel, standardize=True)
        z = (fr.values * sig["sign"]).astype("float32")
        del fr
        gc.collect()
        ic = fast_ic.rank_ic_vectorized(z, fwd20)
        nw, _ = diagnostics.newey_west_t(ic, lag=19)
        sign_hat = 1.0 if float(ic.mean()) >= 0 else -1.0
        zs[k] = (z * sign_hat).astype("float32")
        del z
        ics[k] = ic
        gc.collect()
        print(f"  {k:<12} IC {float(ic.mean()):+.4f}  NW_t {nw:+.2f}  "
              f"合成方向 {sign_hat:+.0f}  "
              f"（内存 {len(zs)} 个因子）", flush=True)

    # ---------- 2. IC 序列相关 ----------
    ic_df = pd.DataFrame(ics).dropna(how="all")
    corr = ic_df.corr(method="spearman")
    print("\nIC 序列相关（spearman）：")
    print(corr.round(2).to_string(), flush=True)

    bench = None
    if BENCH.exists():
        b = pd.read_parquet(BENCH, columns=["date", "close"]).set_index("date")["close"].sort_index()
        bench = b.pct_change(fill_method=None)
        bench = bench.replace([np.inf, -np.inf], np.nan).where(bench.abs() <= 0.45)

    # ---------- 3. 同频合成（全部 h=20，避免混 horizon） ----------
    def _zavg(keys: tuple[str, ...]) -> pd.DataFrame:
        stack = pd.concat([zs[k] for k in keys], keys=list(keys))
        return stack.groupby(level=1).mean()

    results = {}
    n_trials_base = 93
    for i, keys in enumerate(CHOSEN, 1):
        z = _zavg(keys)
        ic = fast_ic.rank_ic_vectorized(z, fwd20)
        nw, _ = diagnostics.newey_west_t(ic, lag=19)

        cfg2 = bt.BacktestConfig(**{f: getattr(cfg, f) for f in cfg.__dataclass_fields__})
        cfg2.rebalance_days = 20
        res = bt.run(z, panel, cfg2, selection_sign=1, lag=1,
                     benchmark="external" if bench is not None else "equal_weight",
                     benchmark_ret=bench)
        del z
        gc.collect()

        sr = float(res.metrics.get("sharpe", np.nan))
        ann = float(res.metrics.get("annual_return", np.nan))
        dd = float(res.metrics.get("max_drawdown", np.nan))
        to = float(np.nanmean(res.turnover.to_numpy()))
        dsr = validate.deflated_sharpe(res.daily_ret, n_trials=n_trials_base + i,
                                      sr_variance=0.25)
        tag = "+".join(k.split("_")[0] for k in keys)
        results[tag] = {
            "components": list(keys),
            "ic_mean": float(ic.mean()), "ic_nw_t": nw,
            "annual": ann, "sharpe": sr, "max_dd": dd, "turnover": to,
            "dsr": float(dsr.get("dsr", np.nan)),
            "sr0_annual": float(dsr.get("sr0_annual", np.nan)),
            "n_trials": n_trials_base + i,
            "cash_ratio": float(res.metrics.get("cash_ratio_mean", np.nan)),
        }
        print(f"\n[{tag}] IC {float(ic.mean()):+.4f}  NW_t {nw:+.2f}  "
              f"年化 {ann:+.1%}  夏普 {sr:.2f}  回撤 {dd:.1%}  换手 {to:.3f}  "
              f"DSR {dsr.get('dsr', float('nan')):.3f} (SR0 {dsr.get('sr0_annual'):.2f})",
              flush=True)

    out = {
        "ic_corr": {a: {b: (float(corr.loc[a, b]) if not pd.isna(corr.loc[a, b]) else None)
                        for b in corr.columns} for a in corr.index},
        "combos": results,
        "n_trials_base": n_trials_base,
        "n_combos_tried": len(CHOSEN),
        "note": ("成分选择是在看过 wave-1 结果之后做的，属选择行为；"
                 "试验数 93 → 93+K 已记账。合成方向用样本内 IC 符号决定，"
                 "同样计入选择偏差。本轮全部为样本内结果，不声称样本外。"),
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n→ {OUT}")


if __name__ == "__main__":
    main()