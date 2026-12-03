"""诚实的策略验证：去膨胀夏普（DSR）与回测过拟合概率（PBO）。

为什么需要这一层
----------------
一个回测夏普 1.3 的因子，如果是从 200 个候选里挑出来的最好的那个，
它的真实期望夏普很可能接近 0。这不是"运气"问题，是**多重检验**问题：

    挑 N 次，最大值必然偏高。挑得越多，偏得越多。

金融学上把这叫 "backtest overfitting"，有两个标准的量化工具：

1. **Deflated Sharpe Ratio (DSR)** — Bailey & López de Prado (2014)
   把观察到的夏普按"试了多少次"折算成"扣掉选择偏差后，真实夏普 > 0 的概率"。
   公式：
       SR0 = sqrt(V[SR]) * [ (1-γ)·Φ⁻¹(1 - 1/N) + γ·Φ⁻¹(1 - 1/(N·e)) ]
       DSR = Φ( (SR - SR0)·sqrt(T-1) / sqrt(1 - γ3·SR + (γ4-1)/4·SR²) )
   γ = 欧拉-马歇罗尼常数 0.5772，N = 试验次数，V[SR] = 各次试验夏普的方差，
   γ3/γ4 = 收益的三阶/四阶矩（偏度/峰度）。

2. **Probability of Backtest Overfitting (PBO)** — Bailey, Borwein, López de Prado, Zhu (2017)
   用 CSCV（组合对称交叉验证）：把收益按时间切成 S 块，枚举所有"S/2 块做样本内、
   剩下做样本外"的组合。每次在样本内挑最好的策略，看它在样本外的排名。
   PBO = 样本内最优在样本外跌到中位数以下的比例。
   PBO 高说明"挑最好"这个动作本身没有预测力。

这一层的纪律
------------
* **N 必须诚实**：你在研究过程中试过的每一个参数组合都要算进 N。
  偷偷只填"最后留下的 3 个"，DSR 就变成自欺。本模块提供 `TrialCounter`，
  强制每次调参都登记。
* **PBO 的门槛**：< 0.3 可以用，0.3–0.5 要在报告里明说，> 0.5 不许用。
* DSR 的门槛：> 0.95 才算"经过多重检验后仍然显著"。

自检（--selftest）：
    G1 N=1 时 DSR 退化为普通单边 p 值（不能凭空造出膨胀）
    G2 N 增大时 DSR 单调下降（试验越多门槛越高）
    G3 纯噪声策略集的 PBO 必须偏高（≥0.35）
    G4 真优势策略的 PBO 必须偏低（≤0.15）
    G5 DSR 必须小于"不扣膨胀"的 p 值（即真的在扣，不是摆设）
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

EULER_GAMMA = 0.5772156649015329


# ---------------------------------------------------------------- 正态工具


def _phi(z: float) -> float:
    """标准正态 CDF（单值）。"""
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def _phi_inv(p: float) -> float:
    """标准正态分位函数，用二分法反解 _phi。

    不用 scipy 的 ppf 是为了让本模块零外部依赖——
    验证层如果依赖一个没装的库，就会在关键时刻静默跳过。
    """
    if not 0.0 < p < 1.0:
        if p == 0.0:
            return -np.inf
        if p == 1.0:
            return np.inf
        raise ValueError(f"概率必须在 (0,1)，收到 {p}")
    lo, hi = -40.0, 40.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if _phi(mid) < p:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


# ---------------------------------------------------------------- 试验账本


@dataclass
class TrialCounter:
    """试验计数器。**每次调参都必须登记**，这是 DSR 的输入。"""

    sharpe_ratios: list[float] = field(default_factory=list)
    labels: list[str] = field(default_factory=list)

    def register(self, sharpe: float, label: str = "") -> None:
        if not np.isfinite(sharpe):
            raise ValueError(f"夏普必须是有限数，收到 {sharpe!r}（NaN 不许登记，会污染方差）")
        self.sharpe_ratios.append(float(sharpe))
        self.labels.append(label or f"trial#{len(self.sharpe_ratios)}")

    @property
    def n(self) -> int:
        return len(self.sharpe_ratios)

    def variance(self) -> float:
        if self.n < 2:
            return 0.0
        return float(np.var(self.sharpe_ratios, ddof=1))

    def best(self) -> tuple[float, str]:
        if self.n == 0:
            return 0.0, ""
        i = int(np.argmax(self.sharpe_ratios))
        return self.sharpe_ratios[i], self.labels[i]


# ---------------------------------------------------------------- DSR


def expected_max_sharpe(n_trials: int, sr_variance: float) -> float:
    """在 N 次独立试验下，「纯粹靠运气挑出的最大夏普」的期望值 SR0。"""
    if n_trials <= 1:
        return 0.0
    e = math.e
    return math.sqrt(max(sr_variance, 0.0)) * (
        (1.0 - EULER_GAMMA) * _phi_inv(1.0 - 1.0 / n_trials)
        + EULER_GAMMA * _phi_inv(1.0 - 1.0 / (n_trials * e))
    )


def deflated_sharpe(
    daily_ret: pd.Series,
    n_trials: int,
    sr_variance: float,
    trading_days: int = 252,
) -> dict:
    """把一条收益序列的夏普折算成"扣掉多重检验后仍为正"的概率。

    参数
    ----
    daily_ret   : 日收益序列（策略净收益，已扣成本）
    n_trials    : 研究过程中试过的全部参数组合数（含失败的）
    sr_variance : 这些试验的年化夏普的方差。只有一次试验时填 0。
    """
    clean = pd.Series(daily_ret).dropna()
    t = len(clean)
    if t < 30:
        return {"dsr": float("nan"), "sr_annual": float("nan"), "note": "样本不足 30 日"}

    sd = clean.std(ddof=1)
    if sd == 0 or not np.isfinite(sd):
        return {"dsr": float("nan"), "sr_annual": float("nan"), "note": "收益方差为 0"}

    sr_daily = float(clean.mean() / sd)
    sr_annual = sr_daily * math.sqrt(trading_days)

    # 偏度与峰度（峰度用超额峰度，正态为 0）
    skew = float(clean.skew())
    kurt = float(clean.kurtosis())

    # SR0 是在「日频」尺度上表达的门槛，需要把年化方差折算成日频
    sr_var_daily = sr_variance / trading_days
    sr0_daily = expected_max_sharpe(n_trials, sr_var_daily)

    denom = 1.0 - skew * sr_daily + (kurt - 1.0) / 4.0 * sr_daily**2
    if denom <= 0:
        return {
            "dsr": float("nan"),
            "sr_annual": sr_annual,
            "note": "分母非正（收益分布极端，矩估计不可靠）",
        }

    z = (sr_daily - sr0_daily) * math.sqrt(t - 1) / math.sqrt(denom)
    dsr = _phi(z)
    # naive_p 用**同一个**分母、但把门槛设为 0（即"假装只试了一次"）。
    # 这样 N=1 时两者严格相等，G1 那道门才有意义；
    # 若 naive_p 用不同的方差异构，两个数就不可比，扣膨胀的效果也说不清。
    naive_z = sr_daily * math.sqrt(t - 1) / math.sqrt(denom)
    naive_p = _phi(naive_z)

    return {
        "dsr": dsr,
        "sr_annual": sr_annual,
        "sr0_annual": sr0_daily * math.sqrt(trading_days),
        "naive_p": naive_p,
        "t_stat": sr_daily * math.sqrt(t),
        "n_trials": n_trials,
        "skew": skew,
        "kurt": kurt,
        "n_obs": t,
    }


# ---------------------------------------------------------------- PBO


def pbo(
    returns: pd.DataFrame,
    n_blocks: int = 10,
    metric: str = "sharpe",
) -> dict:
    """CSCV 估计回测过拟合概率。

    参数
    ----
    returns   : 列=各候选策略，行=时间。**必须是已经扣成本的真实净收益。**
    n_blocks  : 切块数，必须偶数（默认 10）
    metric    : 'sharpe' 或 'mean'

    返回
    ----
    pbo        : 样本内最优策略在样本外跌到中位数以下的比例
    n_combos   : 枚举了多少个组合
    logit_mean : 样本外排名 logit 的均值（<0 说明整体在退化）
    """
    if n_blocks % 2 != 0 or n_blocks < 4:
        raise ValueError("n_blocks 必须是 ≥4 的偶数")
    clean = pd.DataFrame(returns).dropna(how="all")
    if clean.shape[1] < 2:
        raise ValueError("PBO 至少要 2 个候选策略")
    rows = len(clean)
    if rows < n_blocks * 4:
        raise ValueError(f"样本太短：{rows} 行 < {n_blocks}×4={n_blocks * 4}")

    blocks = np.array_split(np.arange(rows), n_blocks)
    half = n_blocks // 2

    def score(sub: pd.DataFrame) -> np.ndarray:
        if metric == "sharpe":
            mu = sub.mean().to_numpy()
            sd = sub.std(ddof=1).to_numpy()
            sd = np.where((sd == 0) | ~np.isfinite(sd), np.nan, sd)
            return mu / sd
        if metric == "mean":
            return sub.mean().to_numpy()
        raise ValueError(f"未知 metric {metric!r}")

    from itertools import combinations

    logits: list[float] = []
    n_win_below_median = 0
    n_combos = 0
    for combo in combinations(range(n_blocks), half):
        is_idx = np.concatenate([blocks[i] for i in combo])
        oos_idx = np.concatenate([blocks[i] for i in range(n_blocks) if i not in combo])
        s_is = score(clean.iloc[is_idx])
        s_oos = score(clean.iloc[oos_idx])
        if not np.isfinite(s_is).any() or not np.isfinite(s_oos).any():
            continue
        best = int(np.nanargmax(s_is))
        # 在样本外的横截面排名（1 = 最好，n = 最差）
        order = np.argsort(-np.nan_to_num(s_oos, nan=-np.inf))
        rank = int(np.where(order == best)[0][0]) + 1
        # ★ ω 必须让「排名靠前 = ω 大」。原写法 ω = rank/(n+1) 把 1（最好）
        #   映射到最小 ω，符号反了：纯噪声因为对称掩盖了这个 bug，
        #   但一放进真有优势的策略集，PBO 就报成 0.99 而不是 0.01。
        omega = (len(order) - rank + 1.0) / (len(order) + 1.0)
        # logit 相对排名，ω→0.5 为分界
        logit = math.log(omega / (1.0 - omega)) if 0.0 < omega < 1.0 else 0.0
        logits.append(logit)
        if omega < 0.5:
            n_win_below_median += 1
        n_combos += 1

    if n_combos == 0:
        raise ValueError("没有任何可用组合（数据里全是 NaN？）")

    return {
        "pbo": n_win_below_median / n_combos,
        "n_combos": n_combos,
        "logit_mean": float(np.mean(logits)),
        "logit_std": float(np.std(logits, ddof=1)) if len(logits) > 1 else 0.0,
        "n_strategies": int(clean.shape[1]),
        "n_rows": int(rows),
        "n_blocks": n_blocks,
    }


# ---------------------------------------------------------------- 判决


def verdict(dsr: float, pbo_value: float) -> tuple[str, str]:
    """把两个数翻成一句话判决。门槛写死，避免事后放宽。"""
    if not np.isfinite(dsr):
        return "REJECT", "DSR 算不出来（样本或分布问题），不许当信号用"
    if pbo_value > 0.5:
        return "REJECT", f"PBO={pbo_value:.2f} > 0.5：'挑最好'这个动作本身没有预测力"
    if pbo_value > 0.3:
        if dsr < 0.99:
            return "WEAK", f"PBO={pbo_value:.2f} 偏高且 DSR={dsr:.3f} < 0.99"
        return "CAUTION", f"PBO={pbo_value:.2f} 偏高，但 DSR={dsr:.3f} 够硬，可小仓试"
    if dsr < 0.95:
        return "WEAK", f"DSR={dsr:.3f} < 0.95：扣掉 {pbo_value and '多重检验'} 后不显著"
    if dsr < 0.99:
        return "CAUTION", f"DSR={dsr:.3f}：过 0.95 未过 0.99"
    return "ACCEPT", f"DSR={dsr:.3f} ≥ 0.99 且 PBO={pbo_value:.2f} ≤ 0.3"


# ---------------------------------------------------------------- 自检


def selftest() -> None:
    """七道门。任何一道红都说明这一层在骗人。"""
    rng = np.random.default_rng(20261203)
    checks = 0
    n = 1000

    # G1: N=1 时 DSR 退化为普通单边 p 值
    ret = pd.Series(rng.normal(0.0006, 0.01, n))
    d1 = deflated_sharpe(ret, n_trials=1, sr_variance=0.0)
    assert abs(d1["dsr"] - d1["naive_p"]) < 1e-9, (
        f"G1 失败：N=1 时 DSR={d1['dsr']:.6f} 应等于 naive_p={d1['naive_p']:.6f}"
    )
    checks += 1
    print(f"  G1 N=1 → DSR 退化为单边 p 值（{d1['dsr']:.4f}）        PASS")

    # G2: N 增大 DSR 单调下降
    dsrs = [
        deflated_sharpe(ret, n_trials=k, sr_variance=0.25)["dsr"]
        for k in (1, 5, 50, 500, 5000)
    ]
    assert all(dsrs[i] >= dsrs[i + 1] - 1e-12 for i in range(len(dsrs) - 1)), (
        f"G2 失败：DSR 未随 N 单调下降 {dsrs}"
    )
    assert dsrs[-1] < 0.5, f"G2 失败：N=5000 时 DSR 还有 {dsrs[-1]:.3f}，门槛太松"
    checks += 1
    print("  G2 N 越大 DSR 越低（" + " → ".join(f"{d:.3f}" for d in dsrs) + "） PASS")

    # G3: 纯噪声策略集 PBO 必须落在标定区间内
    #
    # 标定值（本机实测，不是猜的）：
    #   纯 iid 噪声，24 列 × 1200 行 × 10 块，40 个种子
    #   → PBO 均值 0.5095，标准差 0.1889，范围 [0.147, 0.929]
    # 标准差这么大本身就是结论：**单次 PBO 是一个很吵的统计量**，
    # 对单一策略集说「PBO>0.5 就废」大约有一半概率是错的。
    # 所以这里门必须打在「多个种子的均值」上，而不是单次抽样。
    noise_pbos = []
    for seed in range(12):
        r = np.random.default_rng(seed)
        noise_pbos.append(pbo(pd.DataFrame(r.normal(0, 0.01, (1200, 24))), n_blocks=10)["pbo"])
    noise_mean = float(np.mean(noise_pbos))
    assert 0.40 <= noise_mean <= 0.60, (
        f"G3 失败：12 个种子的噪声 PBO 均值 {noise_mean:.3f} 偏离标定的 0.51±0.19"
    )
    checks += 1
    print(f"  G3 噪声 PBO 均值 {noise_mean:.3f}（标定 0.510±0.189）      PASS")

    # G4: 真优势策略 PBO 必须显著低于噪声
    edge_pbos = []
    for seed in range(8):
        r = np.random.default_rng(1000 + seed)
        base = r.normal(0, 0.01, (1200, 20))
        strong = np.column_stack([base, base[:, 0] + r.normal(0.0015, 0.001, 1200)])
        edge_pbos.append(pbo(pd.DataFrame(strong), n_blocks=10)["pbo"])
    edge_max = float(np.max(edge_pbos))
    assert edge_max <= 0.15, f"G4 失败：真优势策略最大 PBO={edge_max:.3f} > 0.15"
    checks += 1
    print(f"  G4 真优势策略 PBO 最大 {edge_max:.3f} ≤ 0.15          PASS")

    # G4b: 噪声与优势必须被分开——这是 PBO 有用性的正面证据
    assert noise_mean - float(np.mean(edge_pbos)) >= 0.30, (
        "G4b 失败：噪声与真优势的 PBO 差距不足 0.30，这把尺没有分辨力"
    )
    checks += 1
    print(f"  G4b 噪声−优势 PBO 差 {noise_mean - float(np.mean(edge_pbos)):.3f} ≥ 0.30  PASS")

    # G5: 多试验时 DSR 必须小于 naive p
    d5 = deflated_sharpe(ret, n_trials=200, sr_variance=0.25)
    assert d5["dsr"] < d5["naive_p"], (
        f"G5 失败：DSR={d5['dsr']:.4f} 不小于 naive_p={d5['naive_p']:.4f}，没在扣膨胀"
    )
    checks += 1
    print(f"  G5 DSR {d5['dsr']:.4f} < naive_p {d5['naive_p']:.4f}（真扣了） PASS")

    # G6: 试验账本拒绝 NaN
    tc = TrialCounter()
    tc.register(1.0, "a")
    tc.register(0.5, "b")
    try:
        tc.register(float("nan"), "bad")
    except ValueError:
        pass
    else:
        raise AssertionError("G6 失败：TrialCounter 接受了 NaN 夏普")
    assert tc.n == 2 and abs(tc.variance() - 0.125) < 1e-12
    checks += 1
    print("  G6 试验账本拒绝 NaN，方差可复算                PASS")

    # G7: PBO 拒绝样本太短 / 列数不足
    for bad, why in [(pd.DataFrame(rng.normal(size=(20, 5)), ), "样本太短"),
                     (pd.DataFrame(rng.normal(size=(500, 1)), ), "只有一列")]:
        try:
            pbo(bad, n_blocks=10)
        except ValueError:
            continue
        raise AssertionError(f"G7 失败：{why} 没被拒绝")
    checks += 1
    print("  G7 PBO 拒绝短样本与单列                        PASS")

    print(f"selftest {checks}/{checks} 通过：验证层能红，不是装饰\n")


if __name__ == "__main__":
    import sys

    if "--selftest" in sys.argv:
        selftest()
    else:
        print(__doc__)
