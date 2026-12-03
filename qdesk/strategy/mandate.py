"""回答两个不同的问题，别让一个门槛替两个问题作答。

问题 A（研究）：扣掉 93 次试验的选择偏差后，这些因子还算不算真？
              → DSR（Bailey-López de Prado），门槛 SR0≈1.25
问题 B（投资）：拿它换掉沪深300，风险调整后有没有更好？
              → 直接比夏普/回撤/Calmar

问题 A 没过不等于问题 B 没过：多重检验门槛问的是"在试了 93 次之后还能不能相信
这个夏普不是挑出来的"，而投资决策问的是"这个组合跟我现在能买到的东西比谁强"。
两者必须分开报，不能用 A 的结论冒充 B，也不能用 B 的结论冒充 A。

同时算 long-short 价差（Q5−Q1）：A 股个股做空不可行，但价差能量出
"IC 到底能不能变现"——价差扣成本后若仍显著，说明信号是真的，
长腿被稀释只是实现方式问题；价差本身也站不住则说明信号本身就是弱的。
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from ..backtest import engine as bt
from ..config import CONFIG
from . import fast_ic, panel_io
from .run_all_market import apply_pool_to_panel, apply_pool_to_wide, liquid_pool, load_panel

OUT = Path("out/mandate.json")
BENCH = Path("cache/index/sh000300_2000.parquet")
REG = Path("signals/registry.jsonl")
KEYS = ["S3_lowvol", "S4_turn", "S6_pvdiv"]


def stats(r: pd.Series) -> dict:
    r = r.dropna()
    if len(r) < 30:
        return {}
    nav = (1.0 + r).cumprod()
    n = len(nav)
    ann = float(nav.iloc[-1] ** (252.0 / n) - 1.0)
    vol = float(r.std(ddof=1) * np.sqrt(252))
    # 夏普用算术口径，与 qdesk/backtest/metrics.sharpe 一致（见 split_test.stats 的说明）
    sr = float(r.mean() / r.std(ddof=1) * np.sqrt(252.0)) if r.std(ddof=1) > 0 else float("nan")
    dd = float((nav / nav.cummax() - 1.0).min())
    return {"annual": ann, "vol": vol, "sharpe": sr, "max_dd": dd,
            "calmar": ann / abs(dd) if dd else float("nan")}


def long_short(z: pd.DataFrame, panel, horizon: int, q: float = 0.2,
               cost_bp_per_leg: float = 20.0) -> pd.Series:
    """每 horizon 日调仓的 Q 高分−Q 低分等权价差，扣双边成本。"""
    dates = z.index
    rb = dates[::horizon]
    rows = {}
    for d in rb:
        if d not in z.index:
            continue
        s = z.loc[d].dropna()
        if len(s) < 20:
            continue
        n = int(len(s) * q)
        hi = s.nlargest(n).index
        lo = s.nsmallest(n).index
        rows[d] = (hi, lo)
    ret = panel.ret.reindex(columns=z.columns)
    out = []
    idx = []
    prev = None
    for d, (hi, lo) in rows.items():
        nxt = [x for x in rb if x > d]
        end = nxt[0] if nxt else dates[-1]
        seg = ret.loc[(ret.index > d) & (ret.index <= end)]
        if len(seg) < 1:
            continue
        hi_r = seg[hi].mean(axis=1)
        lo_r = seg[lo].mean(axis=1)
        spread = hi_r - lo_r
        # 调仓成本：双边换手 × 单边成本
        turn = 1.0
        if prev is not None:
            prev_hi, prev_lo = prev
            turn = (len(set(hi) ^ set(prev_hi)) / max(1, len(hi)) +
                    len(set(lo) ^ set(prev_lo)) / max(1, len(lo))) / 2.0
        spread.iloc[0] = spread.iloc[0] - turn * cost_bp_per_leg * 2 / 1e4
        prev = (hi, lo)
        out.append(spread)
        idx.extend(spread.index.tolist())
    if not out:
        return pd.Series(dtype=float)
    s = pd.concat(out)
    s.index = pd.DatetimeIndex(idx)
    return s[~s.index.duplicated(keep="first")].sort_index()


def main() -> None:
    reg = {json.loads(l)["key"]: json.loads(l)
           for l in REG.read_text(encoding="utf-8").splitlines() if l.strip()}

    p0 = load_panel("2019-01-01", None)
    w0 = panel_io.wide_dict(p0, allow_missing=True)
    mask = liquid_pool(w0, threshold=5e7, lookback=60)
    del w0
    panel = apply_pool_to_panel(p0, mask)

    out: dict = {"signals": {}, "bench": {}, "combos": {}}

    # ---- 基准：沪深300 在**同一窗口**的风险调整表现 ----
    if BENCH.exists():
        b = pd.read_parquet(BENCH, columns=["date", "close"]).set_index("date")["close"].sort_index()
        br = b.pct_change(fill_method=None).replace([np.inf, -np.inf], np.nan)
        br = br.where(br.abs() <= 0.45).reindex(panel.dates).dropna()
        out["bench"]["sh000300"] = stats(br)
        print("沪深300（同窗口）：", {k: round(v, 4) for k, v in out["bench"]["sh000300"].items()}, flush=True)
        # 池内等权（买入持有）作第二个参照
        pool_r = panel.ret.mean(axis=1)
        out["bench"]["pool_equal_weight"] = stats(pool_r)
        print("池内等权（同窗口）：", {k: round(v, 4) for k, v in out["bench"]["pool_equal_weight"].items()}, flush=True)

    # ---- 单因子：多头（已有）+ 多空价差 ----
    for k in KEYS:
        s = reg[k]
        from ..factors import engine as fe
        fr = fe.compute(s["expression"], panel, standardize=True)
        z = (fr.values * s["sign"]).astype("float32")
        fwd = panel.fwd_ret(s["horizon"])
        ic = fast_ic.rank_ic_vectorized(z, fwd)
        ls = long_short(pd.DataFrame(z), panel, s["horizon"])
        st = stats(ls)
        out["signals"][k] = {
            "ic_mean": float(ic.mean()),
            "long_short": st,
            "ls_turnover_is_high": True,
        }
        print(f"\n{k} IC {float(ic.mean()):+.4f}")
        print(f"  多空价差：年化 {st.get('annual', float('nan')):+.1%}  "
              f"夏普 {st.get('sharpe', float('nan')):.2f}  "
              f"回撤 {st.get('max_dd', float('nan')):.1%}", flush=True)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n→ {OUT}")
    print("\n注：多空价差含个股做空，A 股不可直接实现（融券券源有限）。")
    print("    它的用途是量「IC 能否变现」，不是可交易组合。")


if __name__ == "__main__":
    main()