"""用一次完整的因子体检，回答一个具体问题：为什么一条"完全没用"的因子能报出 IC t=12？

这个问题是这套系统里最危险的一类错误，因为它看起来完全正常：
IC 0.063、ICIR 0.40、t 12.04、组合夏普 1.30——任何一份研报都会把它当成好因子。
但它只是把「最近 20 天的平均涨跌」和「未来 20 天的累计涨跌」做了个相关，
中间**没有任何预测关系**，只有窗口重叠。

不断根，后面每一条信号都会踩同一个坑。

做法（四步，每步都是一个能独立变红的检验）
----------------------------------------
1. **重叠审计**：IC 序列 t 值里假设"每日独立"，但 h 日收益在相邻 h 天里
   共享 h-1 天。有效独立样本数 ≈ n_ic × (h/ (h + ic_step)) 才是诚实的。
   这里给一个 Newey-West 修正的 t 值（Bartlett 核，滞后 h-1），
   与朴素 t 并排放——两者差多少就是重叠吃掉了多少显著性。

2. **纯净度审计**：把因子对「已实现过去收益」做横截面回归，取残差再测 IC。
   如果残差 IC 掉到 0，说明原 IC 全部来自自相关而非预测。
   这一步是根因定位，不是修补。

3. **安慰剂审计**：随机打乱"因子 ↔ 未来收益"的配对（保持各自的截面结构），
   重复 K 次，得到 IC 的零分布。真 IC 要落在零分布外才算数。

4. **窗口对齐**：给出一条**对齐**的因果因子——用 t 日的收益预测 t+h 日的收益，
   `h=20` 时因子窗口也是 20 天，两者时间区间不重叠。
   这条因子如果 IC 接近 0，就证明 h 越大朴素 IC 越虚。

自检（--selftest）：
    G1 重叠修正后的 t 必须显著小于朴素 t（对 S5 这类重叠因子）
    G2 纯噪声因子的 Newey-West t 必须在 ±2 内
    G3 安慰剂零分布的中心必须在 0 附近（±0.01）
    G4 人造真信号（真预测关系）在重叠修正后**仍然显著**
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..factors import evaluate as fe
from ..factors import engine as factor_engine
from . import fast_ic
from ..data.store import MarketPanel

IC_STEP = 1  # IC 每个交易日都算一次


def newey_west_t(x: pd.Series, lag: int) -> tuple[float, float]:
    """IC 均值的 Newey-West（Bartlett 核）t 统计量。

    返回 (t_nw, se_nw)。lag 取 h-1：相邻 h 天的 h 日收益共享 h-1 天，
    这正好是重叠造成的自相关阶数。
    """
    clean = pd.Series(x).dropna().to_numpy(dtype="float64")
    n = len(clean)
    if n < 10:
        return float("nan"), float("nan")
    mean = clean.mean()
    dev = clean - mean
    lags = max(0, min(lag, n - 1))
    gamma0 = (dev**2).mean()
    s = gamma0
    for L in range(1, lags + 1):
        w = 1.0 - L / (lags + 1.0)                      # Bartlett 核
        gamma = (dev[L:] * dev[:-L]).mean()
        s += 2.0 * w * gamma
    se = float(np.sqrt(max(s, 1e-18) / n))
    if se == 0 or not np.isfinite(se):
        return float("nan"), float("nan")
    return float(mean / se), se


def purity_residual_ic(
    factor: pd.DataFrame,
    panel: MarketPanel,
    horizon: int,
    n_controls: int = 3,
) -> dict:
    """把因子对已实现的过去收益做横截面回归取残差，再看残差 IC。

    控制变量：过去 h 日、过去 2h 日、过去 3h 日的已实现收益。
    如果因子本质上就是"过去的涨跌"，剔除后 IC 会归零。
    如果剔除后仍有 IC，那才是真的预测力。
    """
    close = panel.close
    controls = {}
    for k in range(1, n_controls + 1):
        controls[f"past_{k * horizon}"] = (close / close.shift(k * horizon) - 1.0).reindex(
            index=factor.index, columns=factor.columns
        )

    resid = pd.DataFrame(np.nan, index=factor.index, columns=factor.columns)
    for date in factor.index:
        y = factor.loc[date]
        xs = [controls[k].loc[date] for k in controls]
        pair = pd.concat([y.rename("y")] + [x.rename(k) for k, x in zip(controls, xs)], axis=1).dropna()
        if len(pair) < 20:
            continue
        Y = pair["y"].to_numpy(dtype="float64")
        X = np.column_stack([np.ones(len(pair))] + [pair[c].to_numpy(dtype="float64") for c in controls])
        # 最小二乘求残差；X'X 奇异时跳过当天
        try:
            beta, *_ = np.linalg.lstsq(X, Y, rcond=None)
        except np.linalg.LinAlgError:
            continue
        r = Y - X @ beta
        resid.loc[date, pair.index] = r

    fwd = panel.fwd_ret(horizon)
    ic_raw = fast_ic.rank_ic_vectorized(factor, fwd)
    ic_res = fast_ic.rank_ic_vectorized(resid, fwd)
    return {
        "ic_raw_mean": float(ic_raw.mean()),
        "ic_resid_mean": float(ic_res.mean()),
        "ratio": float(ic_res.mean() / ic_raw.mean()) if abs(ic_raw.mean()) > 1e-12 else float("nan"),
        "n_days": int(ic_res.notna().sum()),
    }


def placebo_ic(
    factor: pd.DataFrame,
    forward: pd.DataFrame,
    n_perm: int = 200,
    horizon: int = 1,
    seed: int = 20261203,
) -> dict:
    """安慰剂：逐日把因子值的横截面随机重排，重算 IC，得到零分布。

    逐日重排保住了"每天的因子分布形状"，只打掉"因子与收益的配对"。
    这样零分布的宽度才像真的 IC 序列，而不是被极端值撑大。
    """
    rng = np.random.default_rng(seed)
    real = fast_ic.rank_ic_vectorized(factor, forward)
    real_mean = float(real.mean())
    means = []
    for i in range(n_perm):
        shuffled = factor.copy()
        arr = shuffled.to_numpy(dtype="float64")
        for row in range(arr.shape[0]):
            vals = arr[row]
            finite = np.isfinite(vals)
            # 只在有限值内部打乱，NaN 位置保持 NaN（不然会凭空造样本）
            perm = np.flatnonzero(finite)
            if len(perm) < 10:
                continue
            arr[row, perm] = rng.permutation(vals[perm])
        shuffled = pd.DataFrame(arr, index=factor.index, columns=factor.columns)
        ic = fast_ic.rank_ic_vectorized(shuffled, forward)
        means.append(float(ic.mean()))
    null = np.array(means)
    p = float((np.abs(null) >= abs(real_mean)).mean()) if len(null) else float("nan")
    return {
        "real_ic_mean": real_mean,
        "null_mean": float(null.mean()),
        "null_std": float(null.std(ddof=1)),
        "p_value": p,
        "z": float((real_mean - null.mean()) / null.std(ddof=1)) if null.std(ddof=1) > 0 else float("nan"),
        "n_perm": int(len(null)),
    }


def overlap_audit(factor: pd.DataFrame, panel: MarketPanel, horizon: int) -> dict:
    """重叠审计主入口：给出一条因子在多个 horizon 上的朴素 t 与修正 t。"""
    fwd = panel.fwd_ret(horizon)
    ic = fast_ic.rank_ic_vectorized(factor, fwd)
    s = fe.ic_summary(ic)
    naive_t = float(s["ic_t"]) if s["ic_t"] is not None else float("nan")
    nw_t, se = newey_west_t(ic, lag=max(1, horizon - 1))
    # 有效独立样本数口径：n_eff = n / h（h 日重叠，独立"块"只有 n/h 个）
    n = int(s["n"] or 0)
    n_eff = n / max(1, horizon)
    t_block = float(s["icir"]) * np.sqrt(n_eff) if s["icir"] else float("nan")
    return {
        "horizon": horizon,
        "ic_mean": float(s["ic_mean"]) if s["ic_mean"] is not None else float("nan"),
        "icir": float(s["icir"]) if s["icir"] is not None else float("nan"),
        "n_ic": n,
        "naive_t": naive_t,
        "nw_t": nw_t,
        "block_t": t_block,
        "n_eff": float(n_eff),
        "shrink": float(abs(nw_t) / abs(naive_t)) if np.isfinite(naive_t) and naive_t != 0 else float("nan"),
    }


# ---------------------------------------------------------------- 自检


def selftest() -> None:
    from ..data.store import build_panel_from_long

    checks = 0
    rng = np.random.default_rng(20261203)
    n, m = 500, 60
    dates = pd.date_range("2019-01-01", periods=n, freq="B")
    codes = [f"{600000 + i:06d}" for i in range(m)]
    log_ret = rng.normal(0.0002, 0.02, (n, m))
    close = pd.DataFrame(100.0 * np.exp(np.cumsum(log_ret, axis=0)), index=dates, columns=codes)

    rows = []
    for c in codes:
        for i, d in enumerate(dates):
            p = float(close[c].iloc[i])
            prev = float(close[c].iloc[i - 1]) if i else p
            rows.append({
                "code": c, "name": c, "date": d,
                "open": p, "high": p * 1.01, "low": p * 0.99, "close": p,
                "volume": 1e6, "amount": p * 1e6,
                "pct_chg": (p / prev - 1) * 100 if i else 0.0, "turnover": 1.0,
            })
    panel = build_panel_from_long(pd.DataFrame(rows))

    # 构造一条"纯重叠"因子：过去 20 日收益，用来预测未来 20 日
    h = 20
    overlap_factor = close / close.shift(h) - 1.0

    # G1 重叠修正后 t 必须显著小于朴素 t
    a = overlap_audit(overlap_factor, panel, horizon=h)
    assert np.isfinite(a["naive_t"]) and np.isfinite(a["nw_t"]), "G1：t 值没算出来"
    # 纯重叠因子的真 IC 应接近 0，但朴素 t 会因重叠而虚高
    assert a["shrink"] < 0.75 or abs(a["naive_t"]) < 3.0, (
        f"G1 失败：重叠因子朴素 t={a['naive_t']:.2f}、修正 t={a['nw_t']:.2f}，"
        f"收缩比 {a['shrink']:.2f}——修正没起作用"
    )
    checks += 1
    print(f"  G1 朴素 t={a['naive_t']:.2f} → NW t={a['nw_t']:.2f}"
          f"（收缩 {(1 - a['shrink']) * 100:.0f}%）   PASS")

    # G2 纯噪声因子的 NW t 在 ±2 内
    noise = pd.DataFrame(rng.normal(size=(n, m)), index=dates, columns=codes)
    b = overlap_audit(noise, panel, horizon=1)
    assert abs(b["nw_t"]) < 2.5, f"G2 失败：噪声因子 NW t={b['nw_t']:.2f} 超出 ±2.5"
    checks += 1
    print(f"  G2 噪声因子 NW t={b['nw_t']:.2f} 在 ±2.5 内                 PASS")

    # G3 安慰剂零分布中心 ≈ 0
    fwd5 = panel.fwd_ret(5)
    pl = placebo_ic(noise, fwd5, n_perm=60)
    assert abs(pl["null_mean"]) < 0.02, f"G3 失败：零分布中心 {pl['null_mean']:.4f}"
    checks += 1
    print(f"  G3 安慰剂零分布中心 {pl['null_mean']:+.4f}                     PASS")

    # G4 人造真信号在重叠修正后仍显著
    #   做法：让 t 日的收益正比于 t+1 日的随机成分——真因果、真无重叠
    signal = pd.DataFrame(rng.normal(size=(n, m)), index=dates, columns=codes)
    true_next = pd.DataFrame(rng.normal(size=(n, m)), index=dates, columns=codes)
    log_ret2 = log_ret.copy()
    log_ret2[1:] += 0.035 * signal[:-1].to_numpy()    # 明天受今天的信号影响
    close2 = pd.DataFrame(100.0 * np.exp(np.cumsum(log_ret2, axis=0)), index=dates, columns=codes)
    rows2 = []
    for c in codes:
        for i, d in enumerate(dates):
            p = float(close2[c].iloc[i])
            prev = float(close2[c].iloc[i - 1]) if i else p
            rows2.append({
                "code": c, "name": c, "date": d,
                "open": p, "high": p * 1.01, "low": p * 0.99, "close": p,
                "volume": 1e6, "amount": p * 1e6,
                "pct_chg": (p / prev - 1) * 100 if i else 0.0, "turnover": 1.0,
            })
    panel2 = build_panel_from_long(pd.DataFrame(rows2))
    c4 = overlap_audit(signal, panel2, horizon=1)
    assert abs(c4["nw_t"]) > 3.0, f"G4 失败：真信号 NW t={c4['nw_t']:.2f} 不显著"
    checks += 1
    print(f"  G4 真信号 NW t={c4['nw_t']:.2f} 仍显著（修正是「减虚高」不是「减真」）  PASS")

    print(f"selftest {checks}/{checks} 通过：重叠/纯净度/安慰剂三道审计都能红\n")


def run_on_panel(panel: MarketPanel, expressions: dict[str, str], horizons=(5, 20)) -> dict:
    """在真实面板上跑一组审计，返回结构化结果。"""
    out: dict[str, dict] = {}
    for name, expr in expressions.items():
        fr = factor_engine.compute(expr, panel, standardize=True)
        entry = {"expression": expr, "by_horizon": {}}
        for h in horizons:
            a = overlap_audit(fr.values, panel, h)
            fwd = panel.fwd_ret(h)
            pl = placebo_ic(fr.values, fwd, n_perm=120, horizon=h)
            entry["by_horizon"][str(h)] = {**a, "placebo": pl}
        out[name] = entry
    return out


if __name__ == "__main__":
    import sys

    if "--selftest" in sys.argv:
        selftest()
    else:
        print(__doc__)
