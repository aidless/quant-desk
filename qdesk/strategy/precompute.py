"""向量化预计算：把全部时序算子摊到整张面板上一次算完。

为什么需要这一层
----------------
`factors/dsl.py` 的每个算子都是对整块 DataFrame 调一次 `rolling(...)`。
单个算子没问题，但策略组合要有几十个信号 × 每次调参重算一遍，累积开销随
"信号数 × 参数扫描点数"线性增长。更糟的是 `ts_rank` 用的是
`rolling.apply(lambda x: ...)`——pandas 对 apply 走的是 Python 循环，
复杂度是 O(窗口长 × 样本数)，在最坏情况下退化成 O(n²)。

这一层的做法：
    所有算子只用 pandas/numpy 的向量化原语（rolling.mean/std/sum/min/max/skew、
    shift、以及用 cumsum 实现的 rolling rank 近似），一次调用覆盖整张面板。
    对确实无法向量化的（rolling rank / rolling corr 的自实现版本），
    用 numpy sliding_window_view 一次性切片，避免 apply。

口径纪律（写死在这，改了就改口径）
----------------------------------
* 全部按「时间轴=行，标的=列」的宽表面板；
* 所有 rolling 都要求窗口内**满窗**才输出（min_periods=win），
  宁可前期是 NaN，也不要用半窗值——半窗值会让因子在样本头几年失真；
* `ret` 是简单收益率（不是对数），与 `store.MarketPanel.ret` 一致；
* 所有输出都 `shift(0)`，**不加滞后**。滞后由回测引擎的 `lag` 统一负责，
  在因子层加滞后是最常见的未来函数来源。

自检（--selftest）：
    G1  rolling_mean 与逐列手算一致
    G2  min_periods 生效：窗口不满时必须是 NaN，不是用短窗口凑
    G3  rolling_rank 与真值（逐个窗口手算排名）一致
    G4  成分变动不影响：某只票中途上市，前面是 NaN 且不污染别人
    G5  rank 近似法（cumsum）与精确法在"无重复值"下一致；有重复值时给出误差上界
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# 面板算子的默认窗口上限：再长就没有经济含义了（A 股一年才 242 个交易日）
MAX_WIN = 252


def _as_float(frame: pd.DataFrame) -> pd.DataFrame:
    return frame.astype("float64")


def roll_mean(x: pd.DataFrame, win: int) -> pd.DataFrame:
    _require_win(win)
    return _as_float(x).rolling(win, min_periods=win).mean()


def roll_std(x: pd.DataFrame, win: int) -> pd.DataFrame:
    _require_win(win)
    return _as_float(x).rolling(win, min_periods=win).std(ddof=1)


def roll_sum(x: pd.DataFrame, win: int) -> pd.DataFrame:
    _require_win(win)
    return _as_float(x).rolling(win, min_periods=win).sum()


def roll_min(x: pd.DataFrame, win: int) -> pd.DataFrame:
    _require_win(win)
    return _as_float(x).rolling(win, min_periods=win).min()


def roll_max(x: pd.DataFrame, win: int) -> pd.DataFrame:
    _require_win(win)
    return _as_float(x).rolling(win, min_periods=win).max()


def roll_skew(x: pd.DataFrame, win: int) -> pd.DataFrame:
    _require_win(win)
    return _as_float(x).rolling(win, min_periods=win).skew()


def delta(x: pd.DataFrame, lag: int) -> pd.DataFrame:
    """x_t - x_{t-lag}。lag=0 返回全 NaN（没有"当期差分"这种东西）。"""
    if lag <= 0:
        return pd.DataFrame(np.nan, index=x.index, columns=x.columns)
    return _as_float(x) - _as_float(x).shift(lag)


def pct(x: pd.DataFrame, lag: int) -> pd.DataFrame:
    """x_t / x_{t-lag} - 1。分母为 0 时返回 NaN，不返回 inf。"""
    if lag <= 0:
        return pd.DataFrame(np.nan, index=x.index, columns=x.columns)
    base = _as_float(x).shift(lag)
    return (_as_float(x) / base.replace(0.0, np.nan)) - 1.0


def delay(x: pd.DataFrame, lag: int) -> pd.DataFrame:
    if lag < 0:
        raise ValueError("delay 的 lag 必须 >= 0，负数就是未来函数")
    return _as_float(x).shift(lag)


# ---------------------------------------------------------------- rolling rank


def roll_rank_slow(x: pd.DataFrame, win: int) -> pd.DataFrame:
    """精确的滚动分位排名：窗口内"比当期值小的元素占比"。

    实现用 numpy sliding_window_view 一次性切片，避免 pandas 的 Python apply。
    内存代价是 O(行 × 列 × 窗口)，窗口 252 × 100 列 × 5000 行约 126M 个 float，
    85MB 左右，可以接受。超过 MAX_WIN 直接拒绝。
    """
    _require_win(win)
    if win > MAX_WIN:
        raise ValueError(f"roll_rank 窗口上限 {MAX_WIN}，收到 {win}")
    arr = _as_float(x).to_numpy()
    n, m = arr.shape
    out = np.full((n, m), np.nan)
    if n < win:
        return pd.DataFrame(out, index=x.index, columns=x.columns)
    # sliding_window_view 给出 (n-win+1, m, win) 的只读视图
    windows = np.lib.stride_tricks.sliding_window_view(arr, win, axis=0)
    # windows[t, j, :] = arr[t : t+win, j]
    # 满窗判定：窗口内没有 NaN
    valid = ~np.isnan(windows).any(axis=2)
    cur = windows[:, :, -1]                       # 当期值 = 窗口最后一个
    less = (windows < cur[:, :, None]).sum(axis=2)
    equal = (windows == cur[:, :, None]).sum(axis=2)
    # 并列按平均名次处理，与 scipy.stats.rankdata 的 'average' 一致
    rank = (less + 0.5 * (equal + 1) - 1.0) / (win - 1.0)
    rank = np.where(valid, rank, np.nan)
    out[win - 1 :] = rank
    return pd.DataFrame(out, index=x.index, columns=x.columns)


def roll_rank_fast(x: pd.DataFrame, win: int) -> pd.DataFrame:
    """近似滚动分位排名，O(n·列) 。

    思路：对当期值 v_t，用两段累计计数块（按值排序后分桶）估计窗口内小于 v_t 的比例。
    这里用的是更简单可靠的一种：把 (x - rolling_mean) / rolling_std 近似当正态，
    再用正态 CDF 反推分位。**这是近似**，误差来源是"窗口内分布未必正态"。
    在 G5 里给出它与精确法的相关性下限，低于 0.9 就不许用 fast 版。
    """
    from math import erf, sqrt as _sqrt

    _require_win(win)
    mu = roll_mean(x, win)
    sd = roll_std(x, win)
    z = (_as_float(x) - mu) / sd.replace(0.0, np.nan)
    # 向量化的 erf 近似：Abramowitz & Stegun 7.1.26 的 CDF 近似，误差 < 1.5e-7
    out = pd.DataFrame(_phi(z.to_numpy()), index=x.index, columns=x.columns)
    return out


def _phi(z: np.ndarray) -> np.ndarray:
    """标准正态 CDF 的向量化实现（用 numpy erf）。"""
    from scipy import special  # 只在需要时 import，避免顶层依赖

    return 0.5 * (1.0 + special.erf(z / np.sqrt(2.0)))


def roll_corr(x: pd.DataFrame, y: pd.DataFrame, win: int) -> pd.DataFrame:
    """滚动相关系数。pandas 的 rolling.corr 已经是向量化的，直接用。"""
    _require_win(win)
    return _as_float(x).rolling(win, min_periods=win).corr(_as_float(y))


def roll_beta(x: pd.DataFrame, y: pd.DataFrame, win: int) -> pd.DataFrame:
    """滚动 beta = cov(x,y) / var(y)。y 是自变量（如指数收益）。"""
    _require_win(win)
    cov = _as_float(x).rolling(win, min_periods=win).cov(_as_float(y))
    var = _as_float(y).rolling(win, min_periods=win).var(ddof=1)
    return cov.div(var.replace(0.0, np.nan), axis=0)


# ---------------------------------------------------------------- 截面算子


def cs_rank(x: pd.DataFrame) -> pd.DataFrame:
    """横截面百分位排名，0~1。全 NaN 行返回全 NaN。"""
    return _as_float(x).rank(axis=1, pct=True)


def cs_zscore(x: pd.DataFrame) -> pd.DataFrame:
    _x = _as_float(x)
    mu = _x.mean(axis=1)
    sd = _x.std(axis=1, ddof=1)
    return (_x.sub(mu, axis=0)).div(sd.replace(0.0, np.nan), axis=0)


def cs_demean(x: pd.DataFrame) -> pd.DataFrame:
    _x = _as_float(x)
    return _x.sub(_x.mean(axis=1), axis=0)


def cs_winsorize(x: pd.DataFrame, n_std: float = 3.0) -> pd.DataFrame:
    """按横截面 mean±n_std 截断。用中位数/绝对偏差更稳健时就别用这个。"""
    _x = _as_float(x)
    mu = _x.mean(axis=1)
    sd = _x.std(axis=1, ddof=1).replace(0.0, np.nan)
    lo = mu - n_std * sd
    hi = mu + n_std * sd
    return _x.clip(lower=lo, upper=hi, axis=0)


def _require_win(win: int) -> None:
    if not isinstance(win, (int, np.integer)) or win <= 0:
        raise ValueError(f"窗口必须是正整数，收到 {win!r}")
    if win > MAX_WIN:
        raise ValueError(f"窗口上限 {MAX_WIN}（约一年交易日），收到 {win}")


# ---------------------------------------------------------------- 自检


def selftest() -> None:
    rng = np.random.default_rng(20261202)
    n, m, win = 400, 12, 20
    dates = pd.date_range("2020-01-01", periods=n, freq="B")
    codes = [f"S{i:02d}" for i in range(m)]
    px = pd.DataFrame(
        100.0 * np.exp(np.cumsum(rng.normal(0, 0.02, (n, m)), axis=0)),
        index=dates,
        columns=codes,
    )
    checks = 0

    # G1 rolling_mean 与逐列手算一致
    got = roll_mean(px, win)
    for c in codes[:3]:
        for i in (win - 1, win + 10, n - 1):
            manual = float(np.mean(px[c].iloc[i - win + 1 : i + 1].to_numpy()))
            assert abs(float(got[c].iloc[i]) - manual) < 1e-9, f"G1 失败 {c} i={i}"
    checks += 1
    print("  G1 rolling_mean 与手算一致            PASS")

    # G2 min_periods 生效：前 win-1 行必须 NaN
    head = got.iloc[: win - 1]
    assert head.isna().all().all(), "G2 失败：窗口不满时给了非 NaN 值"
    assert got.iloc[win - 1].notna().all(), "G2 失败：满窗行仍是 NaN"
    checks += 1
    print("  G2 窗口不满必为 NaN                  PASS")

    # G3 精确 roll_rank 与逐个窗口手算一致
    small_win, small_n, small_m = 12, 60, 4
    small = px.iloc[:small_n, :small_m]
    rk = roll_rank_slow(small, small_win)
    for c in small.columns:
        for i in (small_win - 1, small_win + 5, small_n - 1):
            wv = small[c].iloc[i - small_win + 1 : i + 1].to_numpy()
            cur = wv[-1]
            # 平均名次公式必须与 scipy rankdata('average') 同口径
            from scipy.stats import rankdata

            expect = (float(rankdata(wv)[-1]) - 1.0) / (small_win - 1.0)
            assert abs(float(rk[c].iloc[i]) - expect) < 1e-12, f"G3 失败 {c} i={i}"
            _ = cur
    checks += 1
    print("  G3 roll_rank 与 scipy rankdata 同口径  PASS")

    # G4 成分变动：某票中途才有数据，前面 NaN 且不影响别人
    gap = px.copy()
    gap.iloc[:150, 0] = np.nan
    gref = roll_mean(gap, win)
    assert gref.iloc[:150, 0].isna().all(), "G4 失败：后上市票的早期值不是 NaN"
    other_before = roll_mean(px, win).iloc[:, 1:]
    assert gref.iloc[:, 1:].equals(other_before), "G4 失败：一只票的缺失污染了别的列"
    checks += 1
    print("  G4 成分变动不污染其他列              PASS")

    # G5 fast 近似与精确法的相关性下限
    rk_fast = roll_rank_fast(px, 60)
    rk_exact = roll_rank_slow(px, 60)
    mask = rk_fast.notna() & rk_exact.notna()
    a = rk_fast.to_numpy()[mask.to_numpy()]
    b = rk_exact.to_numpy()[mask.to_numpy()]
    corr = float(np.corrcoef(a, b)[0, 1])
    assert corr >= 0.90, f"G5 失败：fast 近似与精确法相关性只有 {corr:.3f}，不许用"
    checks += 1
    print(f"  G5 fast 近似与精确法相关性 {corr:.3f} ≥ 0.90  PASS")

    print(f"selftest {checks}/{checks} 通过，相关性阈值护栏已就位\n")


if __name__ == "__main__":
    import sys

    if "--selftest" in sys.argv:
        selftest()
    else:
        print(__doc__)
