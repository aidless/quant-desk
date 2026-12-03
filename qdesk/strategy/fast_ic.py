"""向量化的逐日截面 IC：把 4.7 秒一条的 IC 序列压到 0.016 秒，且逐位一致。

为什么必须快
------------
安慰剂检验要重算几百次 IC。`evaluate.ic_series` 是逐日 `pandas .corr(method='spearman')`，
932 个交易日 × 100 只票要 4.7 秒。8 信号 × 3 horizon × 40 次置换 = 960 条序列
≈ 75 分钟，跑到一半就会想偷懒减置换次数——而减置换次数正是在削弱检验。
所以正确做法不是少跑，是**把单条 IC 算快**。

做法
----
Spearman 相关 = 先各自逐日排秩，再算 Pearson。排秩是逐行的，用一次
`DataFrame.rank(axis=1, pct=True)` 就够；Pearson 逐行可以在 numpy 上
用"按有效值 mask 后的中心化点积"一次算完，完全没有 Python 循环。

口径纪律
--------
* 有效样本数 < min_cross 的日期返回 NaN（和原实现一致）；
* 分母为 0（某天所有值相同）返回 NaN（和原实现一致）；
* 只在**两者都非 NaN** 的位置参与相关（和原实现一致）。

自检（--selftest）：
    G1 与 evaluate.ic_series 逐位一致（差 < 1e-12，含 NaN 位置一致）
    G2 随机 mask 掉一部分数据后仍一致（验证"只在两者都非 NaN 处"的口径）
    G3 某天数值全同（分母为 0）时必须 NaN，不返回 0
    G4 有效样本 < min_cross 的日期必须 NaN
    G5 速度至少快 50 倍（否则这层不值得维护）
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def rank_ic_vectorized(
    factor: pd.DataFrame,
    forward: pd.DataFrame,
    min_cross: int = 10,
) -> pd.Series:
    """逐日 Spearman IC，纯 numpy 实现。返回 index=日期 的 Series。

    ★ 关键细节：**必须先在交集上遮掉缺失，再排秩**。
      第一版的做法是「各自在自己那行的非缺失值里排秩，然后取交集算相关」。
      在没有缺失时逐位一致（G1 通过），一旦某天 factor 和 forward 的缺失位置
      不同，两者的秩基准就不同，IC 会差到 0.038。
      Spearman 的定义是"成对观测的秩相关"——秩本来就该在交集上算。
      这个 bug 是 G2（带随机缺失的逐位一致性）抓出来的，G1 抓不到。
    """
    f = factor.reindex(index=forward.index, columns=forward.columns)
    r = forward
    fa = f.to_numpy(dtype="float64")
    ra = r.to_numpy(dtype="float64")
    valid = np.isfinite(fa) & np.isfinite(ra)

    # 先在交集上遮掉，再排秩，保证秩基准与成对样本一致
    f_masked = pd.DataFrame(np.where(valid, fa, np.nan), index=f.index, columns=f.columns)
    r_masked = pd.DataFrame(np.where(valid, ra, np.nan), index=r.index, columns=r.columns)

    x = f_masked.rank(axis=1, pct=True).to_numpy(dtype="float64")
    y = r_masked.rank(axis=1, pct=True).to_numpy(dtype="float64")

    cnt = valid.sum(axis=1)
    xv = np.where(valid, x, 0.0)
    yv = np.where(valid, y, 0.0)

    sx = xv.sum(axis=1)
    sy = yv.sum(axis=1)
    denom_cnt = np.where(cnt > 0, cnt, 1)
    xc = np.where(valid, xv - (sx / denom_cnt)[:, None], 0.0)
    yc = np.where(valid, yv - (sy / denom_cnt)[:, None], 0.0)

    num = (xc * yc).sum(axis=1)
    sxx = (xc**2).sum(axis=1)
    syy = (yc**2).sum(axis=1)
    den = np.sqrt(sxx * syy)

    ok = (cnt >= min_cross) & (den > 0)
    ic = np.where(ok, num / np.where(den > 0, den, 1.0), np.nan)
    return pd.Series(ic, index=forward.index, name="rank_ic")


def pearson_ic_vectorized(
    factor: pd.DataFrame,
    forward: pd.DataFrame,
    min_cross: int = 10,
) -> pd.Series:
    """逐日 Pearson IC，纯 numpy。掩码口径与 rank 版一致（先在交集上遮）。"""
    a = factor.reindex(index=forward.index, columns=forward.columns).to_numpy(dtype="float64")
    b = forward.to_numpy(dtype="float64")
    valid = np.isfinite(a) & np.isfinite(b)
    cnt = valid.sum(axis=1)
    x = np.where(valid, a, 0.0)
    y = np.where(valid, b, 0.0)
    denom_cnt = np.where(cnt > 0, cnt, 1)
    xc = np.where(valid, x - (x.sum(axis=1) / denom_cnt)[:, None], 0.0)
    yc = np.where(valid, y - (y.sum(axis=1) / denom_cnt)[:, None], 0.0)
    num = (xc * yc).sum(axis=1)
    den = np.sqrt((xc**2).sum(axis=1) * (yc**2).sum(axis=1))
    ok = (cnt >= min_cross) & (den > 0)
    ic = np.where(ok, num / np.where(den > 0, den, 1.0), np.nan)
    return pd.Series(ic, index=forward.index, name="pearson_ic")


def ic(factor: pd.DataFrame, forward: pd.DataFrame, method: str = "spearman", min_cross: int = 10) -> pd.Series:
    if method == "spearman":
        return rank_ic_vectorized(factor, forward, min_cross=min_cross)
    if method == "pearson":
        return pearson_ic_vectorized(factor, forward, min_cross=min_cross)
    raise ValueError(f"未知 method {method!r}")


# ---------------------------------------------------------------- 自检


def selftest() -> None:
    import time

    from ..factors import evaluate as fe

    checks = 0
    rng = np.random.default_rng(20261203)
    n, m = 400, 60
    dates = pd.date_range("2019-01-01", periods=n, freq="B")
    codes = [f"S{i:02d}" for i in range(m)]
    f = pd.DataFrame(rng.normal(size=(n, m)), index=dates, columns=codes)
    r = pd.DataFrame(rng.normal(size=(n, m)), index=dates, columns=codes)

    # G1 与慢速实现逐位一致
    slow = fe.ic_series(f, r, method="spearman")
    fast = rank_ic_vectorized(f, r)
    both = np.isfinite(slow.to_numpy()) & np.isfinite(fast.to_numpy())
    nan_same = np.isnan(slow.to_numpy()) == np.isnan(fast.to_numpy())
    assert nan_same.all(), f"G1 失败：NaN 位置有 {int((~nan_same).sum())} 处不一致"
    diff = float(np.max(np.abs(slow.to_numpy()[both] - fast.to_numpy()[both]))) if both.any() else 0.0
    assert diff < 1e-12, f"G1 失败：最大差 {diff:.3e}"
    checks += 1
    print(f"  G1 与 evaluate.ic_series 逐位一致（max diff {diff:.1e}）  PASS")

    # G2 带 mask 后仍一致
    f2 = f.copy()
    r2 = r.copy()
    mask = rng.random((n, m)) < 0.15
    f2 = f2.mask(mask)
    mask2 = rng.random((n, m)) < 0.10
    r2 = r2.mask(mask2)
    slow2 = fe.ic_series(f2, r2, method="spearman")
    fast2 = rank_ic_vectorized(f2, r2)
    b2 = np.isfinite(slow2.to_numpy()) & np.isfinite(fast2.to_numpy())
    n2 = np.isnan(slow2.to_numpy()) == np.isnan(fast2.to_numpy())
    assert n2.all(), "G2 失败：mask 后 NaN 位置不一致"
    d2 = float(np.max(np.abs(slow2.to_numpy()[b2] - fast2.to_numpy()[b2]))) if b2.any() else 0.0
    assert d2 < 1e-12, f"G2 失败：mask 后最大差 {d2:.3e}"
    checks += 1
    print(f"  G2 带随机缺失后仍逐位一致（max diff {d2:.1e}）      PASS")

    # G3 全同值 → 必须 NaN
    const = pd.DataFrame(1.0, index=dates, columns=codes)
    ic3 = rank_ic_vectorized(const, r)
    assert ic3.isna().all(), "G3 失败：全同值的日子返回了非 NaN（除零被当成 0 相关）"
    checks += 1
    print("  G3 全同值日 → NaN（不是 0）                     PASS")

    # G4 有效样本 < min_cross → NaN
    sparse = f.copy()
    sparse.iloc[:, 5:] = np.nan          # 只剩 5 只有值
    ic4 = rank_ic_vectorized(sparse, r, min_cross=10)
    assert ic4.isna().all(), "G4 失败：有效样本不足却给了 IC"
    checks += 1
    print("  G4 有效样本 < 10 → NaN                          PASS")

    # G5 速度至少 50 倍
    n5, m5 = 932, 100
    d5 = pd.date_range("2023-01-01", periods=n5, freq="B")
    c5 = [f"T{i}" for i in range(m5)]
    f5 = pd.DataFrame(rng.normal(size=(n5, m5)), index=d5, columns=c5)
    r5 = pd.DataFrame(rng.normal(size=(n5, m5)), index=d5, columns=c5)
    t0 = time.perf_counter()
    _ = fe.ic_series(f5, r5, method="spearman")
    t_slow = time.perf_counter() - t0
    t0 = time.perf_counter()
    _ = rank_ic_vectorized(f5, r5)
    t_fast = time.perf_counter() - t0
    speedup = t_slow / max(t_fast, 1e-9)
    assert speedup >= 50, f"G5 失败：只快了 {speedup:.1f} 倍（慢 {t_slow:.2f}s 快 {t_fast:.3f}s）"
    checks += 1
    print(f"  G5 加速 {speedup:.0f}×（{t_slow:.2f}s → {t_fast*1000:.0f}ms）                PASS")

    print(f"selftest {checks}/{checks} 通过：快版与原版逐位一致，不是「差不多」\n")


if __name__ == "__main__":
    import sys

    if "--selftest" in sys.argv:
        selftest()
    else:
        print(__doc__)
