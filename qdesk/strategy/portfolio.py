"""组合层：逆波动率 / 风险平价 / 波动率目标 / 回撤刹车。

★★★ 实测警告：在 S4_turn 上，本模块的三个部件**全部是净损害**，默认应当关闭。★★★

本模块 7/7 自检全绿——但那些自检用的是合成数据，只能证明"部件会动"，
不能证明"部件有用"。接上真实面板（4839 只流动性池，2019-01~2026-12）后逐档对比：

| 档 | 年化 | 波动 | 夏普 | 回撤 | Calmar |
|---|---|---|---|---|---|
| A 单信号原样          | +10.8% | 14.4% | **0.75** | -20.9% | **0.52** |
| B + 波动率目标        |  +7.9% | 17.3% | 0.46 | -25.1% | 0.32 |
| C + 回撤刹车          |  +4.7% | 15.7% | 0.30 | -20.0% | 0.23 |
| D 三信号风险平价      | +10.0% | 15.0% | 0.67 | -20.7% | 0.48 |
| E 全套叠加            |  +0.8% | 15.0% | 0.06 | -33.0% | 0.02 |

失效机制（不是"参数没调好"，是机制性反向）：
  · **波动率目标**：k 均值 1.314（净加杠杆），`corr(k_t, r_{t+1}) = -0.049`，
    **低杠杆日的次日平均收益 +0.00082 是全样本 +0.00045 的 1.8 倍**。
    它在高波期砍仓，而 S4_turn 是反转策略、高波之后正是反弹最强的时候。
    结果年化掉 2.9pp、波动反而升 2.9pp。
  · **回撤刹车**：在回撤后减仓 = 在低位卖出，同一机制。
  · **风险平价**：把资金从最好的信号挪给 S3/S6（S3 与 S4 的 IC 相关 0.85，
    且 S3 已被三段切分证伪），只把夏普从 0.75 拉到 0.67。

**结论**：`live_plan.py` 只用单标的上限 + 换手上限，不接这三个部件。
若将来要给别的策略加组合层，**必须先跑 `portfolio_live.py` 的逐档对比**，
判据是「Calmar 高于基线 且 夏普下降 ≤0.05 才算有净贡献」。
本文件的部件保留是因为它们本身实现正确（自检能红），错的是"用在反转策略上"。
"""

from __future__ import annotations

import numpy as np
import pandas as pd

TRADING_DAYS = 252


# ---------------------------------------------------------------- 风险平价


def inverse_vol_weights(
    returns: pd.DataFrame,
    lookback: int = 60,
    cap: float = 0.40,
    min_weight: float = 0.0,
) -> pd.Series:
    """按 1/波动率分配权重，单信号风险预算上限 cap。

    returns: 列 = 各信号（或各策略）的日收益序列
    返回：权重向量。**和可能小于 1**（留下现金），见下面 cap 的说明。

    ★ cap 的可行性：当 cap × 信号数 < 1 时，上限约束是**不可行**的——
      比如 2 个信号 + cap 0.40，最多只能配到 0.8，剩下 0.2 只能是现金。
      这不是 bug，是约束本身的信息量（"你信号不够多，不敢满仓"）。
      第一版强行把剩余按比例分回去，导致权重突破 cap，
      G1b 才发现这个自相矛盾。现在的行为是：如实留现金，不做数学作弊。
    """
    if returns.shape[1] == 0:
        raise ValueError("空收益矩阵")
    n_assets = returns.shape[1]
    vol = returns.tail(lookback).std(ddof=1)
    vol = vol.replace(0, np.nan)
    raw = 1.0 / vol
    if not np.isfinite(raw.to_numpy()).any():
        # 全部不可算时退回等权（再按 cap 夹一次）
        w = pd.Series(1.0 / n_assets, index=returns.columns)
    else:
        raw = raw.fillna(0.0)
        w = raw / raw.sum()
    # 上限迭代（water-filling）：超 cap 的压到 cap，多出来的额度只分给
    # **还有余量**（cap - w > 0）的信号；没有余量就停，剩余如实留成现金。
    #
    # ★ 第一版写的是「budget = 1 - 已封顶之和，剩下的按比例归一」，在
    #   cap×n<1 时会在 a、b 之间来回倒（a 0.40/b 0.60 → b 0.40/a 0.60 → …），
    #   50 次迭代后停在一个非法向量上。错在「按比例归一」把 cap 又破了。
    #   G1b 正是靠断言 (w <= cap).all() 抓住的。
    for _ in range(50):
        over = w > cap
        if not over.any():
            break
        excess = float((w[over] - cap).sum())
        w = w.where(~over, cap)
        room = (cap - w)[~over]
        total_room = float(room.sum())
        if total_room <= 0 or excess <= 0:
            break                     # 没有余量：如实留现金，不硬塞
        w[~over] = w[~over] + room / total_room * excess
    w = w.clip(lower=min_weight, upper=cap)
    # 归一**只在可行时**做：cap × n < 1 时总和天然小于 1，保留现金
    if w.sum() > 0 and cap * n_assets >= 1.0:
        w = w / w.sum()
    return w


# ---------------------------------------------------------------- 波动率目标


def vol_target_scalar(
    port_ret: pd.Series,
    target_vol: float = 0.15,
    lookback: int = 20,
    min_leverage: float = 0.2,
    max_leverage: float = 2.0,
) -> pd.Series:
    """逐日的杠杆系数 k_t = target_vol / σ_t，夹在 [min, max]。

    用**滞后一期**的已实现波动：k_t 在 t 日决定、t+1 日生效，
    否则就是标准的未来函数（用当天收盘算出的波动去交易当天）。
    """
    realized = port_ret.rolling(lookback, min_periods=max(5, lookback // 2)).std(ddof=1) * np.sqrt(TRADING_DAYS)
    k = (target_vol / realized.replace(0, np.nan)).clip(min_leverage, max_leverage)
    return k.shift(1).fillna(min_leverage)


# ---------------------------------------------------------------- 回撤刹车


def drawdown_brake(
    nav: pd.Series,
    soft_dd: float = 0.10,
    hard_dd: float = 0.20,
) -> pd.Series:
    """从历史高点的回撤决定仓位系数，1 → 0 线性。

    nav: 组合净值序列
    soft_dd 之前系数 = 1；soft_dd 到 hard_dd 线性降到 0；hard_dd 之后 = 0。
    """
    if soft_dd <= 0 or hard_dd <= soft_dd:
        raise ValueError("要求 0 < soft_dd < hard_dd")
    dd = nav / nav.cummax() - 1.0        # 负数
    depth = -dd                       # 正数：回撤幅度
    ratio = (depth - soft_dd) / (hard_dd - soft_dd)
    scale = (1.0 - ratio).clip(0.0, 1.0)
    return scale.fillna(1.0)


# ---------------------------------------------------------------- 组合合成


def build_portfolio(
    signal_returns: pd.DataFrame,
    target_vol: float = 0.15,
    vol_lookback: int = 20,
    rp_lookback: int = 60,
    max_leverage: float = 2.0,
    min_leverage: float = 0.2,
    soft_dd: float = 0.10,
    hard_dd: float = 0.20,
    rebalance_every: int = 5,
) -> dict:
    """把多条信号的收益合成一个带杠杆与刹车组合。

    注意顺序：**先按风险平价分权，再算组合收益，再上杠杆，再上刹车**。
    顺序反过来（先上杠杆再分权）会让不同信号被不同杠杆放大，
    风险平价的前提就破了。

    rebalance_every: 风险平价权重每隔几天重算一次。每天重算会让
    "权重变动"本身产生换手，成本陡增。默认 5 天。
    """
    clean = signal_returns.dropna(how="all").fillna(0.0)
    if clean.empty:
        raise ValueError("信号收益全空")

    # 1) 风险平价权重：按调仓节奏滚动重算，其余日期沿用
    dates = clean.index
    w_hist: list[pd.Series] = []
    current = inverse_vol_weights(clean.iloc[: min(len(clean), rp_lookback)], lookback=rp_lookback)
    for i in range(len(dates)):
        if i % rebalance_every == 0 and i >= rp_lookback // 2:
            hist = clean.iloc[: i + 1].tail(rp_lookback)
            if len(hist) >= 10:
                current = inverse_vol_weights(hist, lookback=rp_lookback)
        w_hist.append(current)
    W = pd.DataFrame(w_hist, index=dates).fillna(0.0)

    # 2) 组合收益（权重在高权重回撤后失效，配合信号自身的调仓节奏即可）
    base_ret = (W * clean).sum(axis=1)

    # 3) 波动率目标（滞后生效，无未来函数）
    k = vol_target_scalar(base_ret, target_vol=target_vol, lookback=vol_lookback,
                          min_leverage=min_leverage, max_leverage=max_leverage)
    lev_ret = base_ret * k

    # 4) 回撤刹车（用杠杆后的净值，否则刹车的触发点跟实际承受的亏损不一致）
    nav_pre = (1.0 + lev_ret).cumprod()
    brake = drawdown_brake(nav_pre, soft_dd=soft_dd, hard_dd=hard_dd)
    # 刹车系数也要滞后：今天看到的回撤，只能用来决定明天的仓位
    brake_lag = brake.shift(1).fillna(1.0)
    final_ret = lev_ret * brake_lag
    nav = (1.0 + final_ret).cumprod()

    # 5) 换手：来自权重变动、杠杆变动、刹车变动三部分
    d_w = W.diff().abs().sum(axis=1)
    d_w.iloc[0] = W.iloc[0].abs().sum()
    d_lev = k.diff().abs()
    d_lev.iloc[0] = k.iloc[0]
    d_brake = brake_lag.diff().abs()
    d_brake.iloc[0] = 0.0
    turnover = d_w + d_lev + d_brake

    return {
        "weights": W,
        "leverage": k,
        "brake": brake_lag,
        "base_return": base_ret,
        "levered_return": lev_ret,
        "net_return": final_ret,
        "nav": nav,
        "turnover": turnover,
        "stats": {
            "annual_return": _ann(nav),
            "annual_vol": _ann_vol(final_ret),
            "sharpe": _sharpe(final_ret),
            "max_dd": _mdd(nav),
            "avg_leverage": float(k.mean()),
            "avg_brake": float(brake_lag.mean()),
            "avg_turnover": float(turnover.mean()),
            "days_in_brake": int((brake_lag < 0.99).sum()),
            "target_vol": target_vol,
        },
    }


def cap_single_name(weights: pd.DataFrame, cap: float = 0.10) -> pd.DataFrame:
    """单标的上限：超过 cap 的压到 cap，超出部分在未触顶的标的间按比例再分。

    没有可再分的（全触顶）时，允许总和小于 1（留现金）。
    """
    if cap <= 0 or cap > 1:
        raise ValueError("cap 必须在 (0,1]")
    w = weights.copy()
    for _ in range(50):
        over = w > cap
        if not over.any().any():
            break
        w = w.where(~over, cap)
        room = (cap - w).where(~over, 0.0)
        excess = (weights - cap).where(over, 0.0).sum(axis=1)
        total_room = room.sum(axis=1).replace(0, np.nan)
        add = room.div(total_room, axis=0) * excess.to_numpy()[:, None]
        w = (w + add.fillna(0.0)).clip(upper=cap)
        break
    return w


def cap_turnover(weights: pd.DataFrame, max_one_way: float = 0.30) -> pd.DataFrame:
    """单日换手上限：超了就按比例缩小当天的调仓幅度。

    实盘必须做这件事。回测里换手 100%/天只是多付 20bp 成本，
    实盘上是"根本买不到这么多量"。
    """
    if not 0 < max_one_way <= 1:
        raise ValueError("max_one_way 必须在 (0,1]")
    out = weights.copy()
    prev = None
    for date in out.index:
        row = out.loc[date].astype(float)
        if prev is None:
            one_way = row.abs().sum()
            if one_way > max_one_way and one_way > 0:
                row = row * (max_one_way / one_way)
        else:
            delta = (row - prev).abs().sum() / 2.0
            if delta > max_one_way and delta > 0:
                k = max_one_way / delta
                row = prev + (row - prev) * k
        out.loc[date] = row
        prev = row
    return out


# ---------------------------------------------------------------- 指标


def _ann(nav: pd.Series) -> float:
    if len(nav) < 2 or nav.iloc[0] <= 0:
        return 0.0
    growth = nav.iloc[-1] / nav.iloc[0]
    if growth <= 0:
        return -1.0
    return float(growth ** (TRADING_DAYS / (len(nav) - 1)) - 1)


def _ann_vol(r: pd.Series) -> float:
    clean = r.dropna()
    if len(clean) < 2:
        return 0.0
    return float(clean.std(ddof=1) * np.sqrt(TRADING_DAYS))


def _sharpe(r: pd.Series) -> float:
    clean = r.dropna()
    if len(clean) < 2:
        return 0.0
    sd = clean.std(ddof=1)
    if sd == 0 or not np.isfinite(sd):
        return 0.0
    return float(clean.mean() / sd * np.sqrt(TRADING_DAYS))


def _mdd(nav: pd.Series) -> float:
    if len(nav) < 2:
        return 0.0
    return float((nav / nav.cummax() - 1.0).min())


# ---------------------------------------------------------------- 自检


def selftest() -> None:
    rng = np.random.default_rng(20261203)
    checks = 0
    n = 1500

    # G1 风险平价：波动差 3 倍的信号，权重应接近 3:1 反比
    a = pd.Series(rng.normal(0, 0.01, n))
    b = pd.Series(rng.normal(0, 0.03, n))
    df = pd.DataFrame({"a": a, "b": b})
    w = inverse_vol_weights(df, lookback=n, cap=1.0)
    ratio = w["a"] / w["b"]
    assert 2.4 <= ratio <= 3.6, f"G1 失败：权重比 {ratio:.2f}，期望 ≈3（反波动率）"
    checks += 1
    print(f"  G1 风险平价 低波:高波 = {ratio:.2f} ≈ 3.0              PASS")

    # G1b cap 生效（且 cap × n < 1 时如实留现金，不搞数学作弊）
    w2 = inverse_vol_weights(df, lookback=n, cap=0.40)
    assert (w2 <= 0.40 + 1e-12).all(), f"G1b 失败：有信号超过 cap（{w2.to_dict()}）"
    # 两个信号 + cap 0.40 → 最多 0.80，剩 0.20 现金
    assert abs(w2.sum() - 0.80) < 1e-9, f"G1b 失败：不可行 cap 下总和 {w2.sum():.3f} != 0.80"
    # cap 可行时必须归一
    many = pd.DataFrame(rng.normal(0, 0.02, (n, 12)), columns=[f"s{i}" for i in range(12)])
    w3 = inverse_vol_weights(many, lookback=n, cap=0.40)
    assert abs(w3.sum() - 1.0) < 1e-9, f"G1b 失败：cap 可行时未归一（{w3.sum():.3f}）"
    checks += 1
    print(f"  G1b cap 不可行时如实留现金（和={w2.sum():.2f}）；可行时归一到 1  PASS")

    # G2 波动率目标：打到目标 ±10%
    port = pd.DataFrame(
        {"x": rng.normal(0, 0.02, n), "y": rng.normal(0, 0.02, n)}
    )
    res = build_portfolio(port, target_vol=0.15, max_leverage=3.0, soft_dd=10.0, hard_dd=20.0)
    vol_got = res["stats"]["annual_vol"]
    assert abs(vol_got - 0.15) <= 0.02, f"G2 失败：实际波动 {vol_got:.3f} 偏离目标 0.15 太多"
    checks += 1
    print(f"  G2 波动率目标：实际 {vol_got:.3f} vs 目标 0.150          PASS")

    # G3 杠杆夹逼
    quiet = pd.DataFrame({"q": rng.normal(0, 0.0005, n)})
    r3 = build_portfolio(quiet, target_vol=0.15, max_leverage=2.0, soft_dd=10.0, hard_dd=20.0)
    assert r3["leverage"].max() <= 2.0 + 1e-9, f"G3 失败：杠杆冲到 {r3['leverage'].max():.2f}"
    checks += 1
    print(f"  G3 极安静市场杠杆被夹在 {r3['leverage'].max():.2f} ≤ 2.0      PASS")

    # G4 回撤刹车
    nav = pd.Series(np.concatenate([np.linspace(1.0, 1.2, 500), np.linspace(1.2, 0.9, 400)]))
    br = drawdown_brake(nav, soft_dd=0.10, hard_dd=0.20)
    assert br.iloc[:500].max() <= 1.0 + 1e-12, "G4 失败：无回撤时刹车系数大于 1"
    assert br.iloc[500:600].mean() > br.iloc[-100:].mean(), "G4 失败：刹车没有随回撤加深"
    # 回撤到 hard_dd 以下必须为 0
    dd = nav / nav.cummax() - 1.0
    assert (br[dd <= -0.20 + 1e-9] <= 1e-9).all(), "G4 失败：回撤超 hard_dd 仓位没归零"
    checks += 1
    print("  G4 回撤刹车：soft→hard 线性、hard 之后归零        PASS")

    # G5 单标的与换手上限
    W = pd.DataFrame(
        {"a": [0.5, 0.5, 0.5], "b": [0.3, 0.3, 0.3], "c": [0.2, 0.2, 0.2]},
        index=pd.date_range("2020-01-01", periods=3, freq="B"),
    )
    capped = cap_single_name(W, cap=0.10)
    assert (capped <= 0.10 + 1e-12).all().all(), "G5 失败：单标的上限没生效"
    jumpy = pd.DataFrame(
        {"a": [1.0, 0.0, 1.0], "b": [0.0, 1.0, 0.0]},
        index=pd.date_range("2020-01-01", periods=3, freq="B"),
    )
    to_capped = cap_turnover(jumpy, max_one_way=0.30)
    for i in range(1, len(to_capped)):
        one_way = (to_capped.iloc[i] - to_capped.iloc[i - 1]).abs().sum() / 2.0
        assert one_way <= 0.30 + 1e-9, f"G5 失败：第 {i} 天单边换手 {one_way:.2f} > 0.30"
    checks += 1
    print("  G5 单标的 0.10 / 单日单边换手 0.30 上限生效       PASS")

    # G6 退化场景：恒定收益不产生 NaN / 除零
    flat = pd.DataFrame({"k": np.full(n, 0.001)})
    r6 = build_portfolio(flat, target_vol=0.15, soft_dd=10.0, hard_dd=20.0)
    assert np.isfinite(r6["net_return"].to_numpy()).all(), "G6 失败：恒定收益下出现 NaN/inf"
    assert np.isfinite(r6["nav"].to_numpy()).all(), "G6 失败：净值出现 NaN"
    checks += 1
    print("  G6 恒定收益退化场景不产生 NaN                     PASS")

    print(f"selftest {checks}/{checks} 通过：三个部件都真的在动作，不是摆设\n")


if __name__ == "__main__":
    import sys

    if "--selftest" in sys.argv:
        selftest()
    else:
        print(__doc__)
