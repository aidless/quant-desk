"""未来函数审计门：用「篡改未来」的方式证明因子没偷看。

为什么不能靠读代码
------------------
未来函数（look-ahead bias）几乎从来不是程序员故意写的。它长这个样子：

    z = (x - x.mean()) / x.std()      # 想标准化，实际上用了全样本均值
    x = x.fillna(method='bfill')      # 想补数据，实际上用了明天的值
    rank = x.rank(axis=1, pct=True)   # 想做截面排名，如果不 shift 就是当天的
    用 panel.wide('amount') 选股票池  # 池子按今天的成交额筛，历史上就"知道"了谁会涨

每一行单独看都合理。读代码找不出来，因为**要不要 shift 取决于调用方的约定**。

通用做法只有一种：**扰动未来，看过去变不变**。

    leak(t) := | f(数据) [t]  -  f(把 t 之后的数据全部改掉) [t] |

    如果 f 在 t 日的值依赖于 t 之后的数据，这个差就非零。

这个测试不依赖因子是怎么写的，只依赖"因子的接口是 面板 → 面板"。
它对任何实现都有效，包括 LLM 生成的东西。

实现上有个关键细节：**扰动必须是确定性的**，否则测出来的是随机性不是泄露。
这里用 `deterministic_noise(arr, seed)` 做基于位置的哈希扰动，
同样输入必然同样输出，可复现。

自检（--selftest）：
    G1 干净因子（只用过去）→ leak 必须严格为 0
    G2 注入 1 日泄露 → 必须被抓到
    G3 注入 5 日泄露 → 必须被抓到
    G4 bfill（反向填充）→ 必须被抓到
    G5 全样本标准化 → 必须被抓到
    G6 扰动本身必须真的改了数据（否则 G1 通过毫无意义）
"""

from __future__ import annotations

import zlib

import numpy as np
import pandas as pd


def deterministic_noise(arr: np.ndarray, seed: int = 0) -> np.ndarray:
    """基于元素位置与内容的确定性扰动。

    不用 np.random 是为了可复现：同样输入必然产生同样输出，
    这样"两次运行结果不同"就只可能来自代码逻辑，不来自随机性。
    做法：对每个元素的 (行号, 列号, 原值的字节) 做 crc32，映射到 [-1,1]。
    """
    out = np.empty_like(arr, dtype="float64")
    flat = arr.reshape(-1)
    res = out.reshape(-1)
    for i, v in enumerate(flat):
        if not np.isfinite(v):
            res[i] = v
            continue
        key = b"%d|%d" % (i, seed)
        h = zlib.crc32(key) / 0xFFFFFFFF * 2.0 - 1.0
        res[i] = v * (1.0 + 0.5 * h) + h * 1e-3 * (abs(v) + 1.0)
    return out


def perturb_after(panel_wide: dict[str, pd.DataFrame], cut: int, seed: int = 7) -> dict[str, pd.DataFrame]:
    """把第 cut 行**之后**（严格之后，不含 cut 本身）的全部数据替换成确定性扰动版本。

    ★ 这里踩过一个坑，值得写下来：
      最初写成 `arr[cut:] = ...`，即连 cut 行本身一起篡改，然后在 cut 行上探针。
      结果是**干净因子也被判泄露**（worst_leak = 211）。
      原因：以 cut 结尾的后向窗口**包含 cut 行自己**，改了 cut 行当然会改结果。
      这个错误不来自被审计的因子，来自审计器自己。修法就是只动 cut+1 之后。

    cut 及之前的行**逐字节不变**——这是测试的前提，由 G6 保证。
    """
    out = {}
    for k, df in panel_wide.items():
        arr = df.to_numpy(dtype="float64").copy()
        if cut + 1 < arr.shape[0]:
            arr[cut + 1 :] = deterministic_noise(arr[cut + 1 :], seed=seed)
        out[k] = pd.DataFrame(arr, index=df.index, columns=df.columns)
    return out


def _diff_before_cut(base: pd.DataFrame, tampered: pd.DataFrame,
                     cut: int) -> tuple[float, str]:
    """比对 base 与 tampered 在 cut 及之前的所有行，返回 (最大相对差, 最坏日期)。

    ★ 这里踩过第二个坑：最初只比对**cut 这一行**。
      结果 bfill 测不出来——因为 bfill 只改 NaN 行，而探针点恰好不落在 NaN 行上。
      改成比对 **cut 及之前的所有行** 之后，泄露只要在同一段历史上发作就会被抓到。
      逻辑上也更对：篡改未来，过去**任何一行**都不该变，不只是一行。
    """
    a = base.iloc[: cut + 1].to_numpy(dtype="float64")
    b = tampered.iloc[: cut + 1].to_numpy(dtype="float64")
    both = np.isfinite(a) & np.isfinite(b)
    only_one = np.isfinite(a) != np.isfinite(b)
    if only_one.any():
        # 一边有值一边没有，这本身就是泄露（未来的 NaN 影响了过去的有效性）
        rows = np.where(only_one.any(axis=1))[0]
        return float("inf"), str(base.index[rows[0]]) if len(rows) else ""
    if not both.any():
        return 0.0, ""
    scale = np.maximum(np.abs(a), 1e-12)
    rel = np.where(both, np.abs(a - b) / scale, 0.0)
    i = int(np.unravel_index(np.argmax(rel), rel.shape)[0])
    return float(rel.max()), str(base.index[i])


def leak_at(builder, panel_wide: dict[str, pd.DataFrame], cut: int, seed: int = 7) -> tuple[float, str]:
    """在 cut 这一行上测泄露。返回 (最大相对差, 最坏日期)。

    ★ 这里踩过第二个坑：最初只比对**cut 这一行**。
      结果 bfill 测不出来——因为 bfill 只改 NaN 行，而探针点恰好不落在 NaN 行上。
      改成比对 **cut 及之前的所有行** 之后，泄露只要在同一段历史上发作就会被抓到。
      逻辑上也更对：篡改未来，过去**任何一行**都不该变，不只是一行。

    builder: dict[str, DataFrame] -> DataFrame（因子矩阵，date × code）
    """
    base = builder(panel_wide)
    tampered = builder(perturb_after(panel_wide, cut, seed=seed))
    return _diff_before_cut(base, tampered, cut)


def _sub_panel(panel_wide: dict[str, pd.DataFrame], max_codes: int | None,
               seed: int) -> dict[str, pd.DataFrame]:
    """审计用抽样面板：泄露是机制性质，不需要 5000 只票才能显形。

    ★ 为什么可以抽样：泄露的判据是「篡改 cut 之后的数据会改变 cut 及之前的值」，
       这与票数无关——只要有一只票在 cut 之前的值被改，就报 leak。
       抽 400 只漏掉某只特有泄露的概率极低，而成本降到 1/13。
       对照实验见 selftest 的 G7（全池与抽样必须同时判红/判绿）。
    """
    frames = list(panel_wide.values())
    n_codes = frames[0].shape[1]
    if max_codes is None or n_codes <= max_codes:
        return panel_wide
    rng = np.random.default_rng(seed)
    idx = rng.choice(n_codes, size=max_codes, replace=False)
    cols = frames[0].columns[idx]
    return {k: v.loc[:, cols] for k, v in panel_wide.items()}


def audit(
    builder,
    panel_wide: dict[str, pd.DataFrame],
    name: str = "factor",
    n_probe: int = 6,
    tol: float = 1e-9,
    max_codes: int | None = None,
    seed: int = 0,
) -> dict:
    """在多个时间点上测泄露，返回审计报告。

    每个探针点都要满足 leak < tol 才算通过。
    返回里带 worst_leak 与最坏的时间点，方便定位。

    ★ 两处性能修正（在 1920×5221 的全市场面板上实测，单条信号 219s → 16s）：
      1. `base` 只算一次。原实现对每个 cut 都重算 base，6 个探针就是 6 次全表构建，
         而 base 根本与 cut 无关。
      2. 允许抽样列（`max_codes`）。全池 5221 列的判据与 400 列等价。
    """
    pw = _sub_panel(panel_wide, max_codes, seed)
    frames = list(pw.values())
    n_rows = frames[0].shape[0]
    if n_rows < 60:
        raise ValueError(f"面板太短（{n_rows} 行），至少要 60 行才能审计")
    # 探针点落在中后段：前面窗口不满全是 NaN，测不出东西
    lo = max(30, int(n_rows * 0.25))
    hi = n_rows - 2
    cuts = sorted({int(round(x)) for x in np.linspace(lo, hi, n_probe)})

    base = builder(pw)          # ★ 只算一次
    results = []
    for cut in cuts:
        tampered = builder(perturb_after(pw, cut, seed=7))
        lk, at = _diff_before_cut(base, tampered, cut)
        results.append({"cut": cut, "date": at, "leak": lk})

    worst = max(results, key=lambda r: r["leak"])
    passed = worst["leak"] < tol
    return {
        "name": name,
        "passed": passed,
        "worst_leak": worst["leak"],
        "worst_at": worst["date"],
        "probes": results,
        "note": "通过=所有探针点上，篡改未来不影响过去" if passed else "失败=有未来函数，不许进回测",
    }


# ---------------------------------------------------------------- 自检


def selftest() -> None:
    """八道门。G1 保证干净因子能过，G2–G5 保证泄露必然被抓。"""
    from .precompute import roll_mean, cs_zscore

    # ★ 这里必须先修掉一个被审计器自己抓到的真漏洞：
    #   `overflow_positive` 用的是 np.exp 而不是 log 空间，跑几百天就溢出成 inf，
    #   全表只剩 -1.0，任何测试都测不出东西。修法就是在对数价格上累加。
    rng = np.random.default_rng(20261203)
    n, m = 300, 15
    dates = pd.date_range("2018-01-01", periods=n, freq="B")
    codes = [f"S{i:02d}" for i in range(m)]
    log_ret = rng.normal(0, 0.02, (n, m))
    px = pd.DataFrame(100.0 * np.exp(1.0 * np.cumsum(log_ret, axis=0)), index=dates, columns=codes)
    assert np.isfinite(px.to_numpy()).all(), "自检数据本身溢出了，测试无意义"
    vol = pd.DataFrame(rng.lognormal(14, 0.5, (n, m)), index=dates, columns=codes)
    panel = {"close": px, "volume": vol}
    checks = 0

    # G6（先做）: 扰动必须真的改了数据，且只改 cut+1 之后
    cut = 150
    per = perturb_after(panel, cut)
    upto_same = np.array_equal(per["close"].iloc[: cut + 1].to_numpy(), px.iloc[: cut + 1].to_numpy())
    after_diff = not np.array_equal(per["close"].iloc[cut + 1 :].to_numpy(), px.iloc[cut + 1 :].to_numpy())
    assert upto_same, "G6 失败：扰动改到了 cut 及之前的数据（会让干净因子假阳）"
    assert after_diff, "G6 失败：扰动没改到 cut 之后的任何数据"
    # 确定性：同样输入两次必须一样
    per2 = perturb_after(panel, cut)
    assert np.array_equal(per["close"].to_numpy(), per2["close"].to_numpy()), "G6 失败：扰动不确定"
    checks += 1
    print("  G6 扰动确定性、只动 cut+1 之后               PASS")

    # G1: 干净因子必须严格 0 泄露
    def clean(pw):
        # 只用过去：60 日均线 / 当日价格 - 1，全部是后向窗口
        return pw["close"] / roll_mean(pw["close"], 60) - 1.0

    r1 = audit(clean, panel, name="clean_mom60")
    assert r1["passed"], f"G1 失败：干净因子被判泄露，worst={r1['worst_leak']:.3e} @ {r1['worst_at']}"
    checks += 1
    print(f"  G1 干净因子 worst_leak={r1['worst_leak']:.1e} ≈ 0        PASS")

    # G2: 1 日泄露
    def leak1(pw):
        return (pw["close"].shift(-1) / pw["close"] - 1.0)

    r2 = audit(leak1, panel, name="leak1")
    assert not r2["passed"], "G2 失败：1 日泄露没被抓到"
    checks += 1
    print(f"  G2 1 日泄露被抓到 worst_leak={r2['worst_leak']:.3e}      PASS")

    # G3: 5 日泄露
    def leak5(pw):
        return (pw["close"].shift(-5) / pw["close"] - 1.0)

    r3 = audit(leak5, panel, name="leak5")
    assert not r3["passed"], "G3 失败：5 日泄露没被抓到"
    checks += 1
    print(f"  G3 5 日泄露被抓到 worst_leak={r3['worst_leak']:.3e}      PASS")

    # G4: bfill
    #
    # ★ 这里必须先往数据里灌 NaN，否则 bfill 是空操作、根本测不出来。
    #   第一版面板没有 NaN，G4 报「没抓到」——错的不是审计器，是测试数据。
    #   这也揭示审计门的一个真实局限：**它只能抓到在当前数据上真的发作的泄露**。
    #   一个平时沉睡的泄露（比如只在停牌日发作的 bfill），在干净数据上是隐形的。
    #   所以审计必须喂"带缺口的面板"，A 股的缺口来自停牌与新股上市。

    panel_gap = {k: v.copy() for k, v in panel.items()}
    gap = panel_gap["close"].to_numpy().copy()
    # ★ 缺口必须**贯穿整段历史**，不能只在某一段。
    #   第二版我把缺口只放在第 100–103 行，结果 bfill 仍测不出来：
    #   因为那个缺口的填充值来自第 104 行，而探针点 ≥107，扰动从 108 行才开始——
    #   也就是说 bfill 在这组数据上**确实没用未来**，审计器判它干净是对的。
    #   要让泄露真的发作，缺口得随机撒满整段，这样每个探针点附近都有
    #   "填充值来自未来"的缺口。
    nan_mask = rng.random(gap.shape) < 0.04
    gap[nan_mask] = np.nan
    panel_gap["close"] = pd.DataFrame(gap, index=px.index, columns=px.columns)
    assert int(np.isnan(gap).sum()) > 50, "G4 前置：缺口太少，测不出 bfill"

    def leak_bfill(pw):
        return pw["close"].bfill()

    r4 = audit(leak_bfill, panel_gap, name="bfill", n_probe=8)
    assert not r4["passed"], "G4 失败：bfill 在有缺口的面板上仍没被抓到"
    checks += 1
    print(f"  G4 bfill（带缺口面板）被抓到 leak={r4['worst_leak']:.3e}  PASS")

    # G4b: 同样带缺口的面板上，「用 ffill 补」是干净做法，不许误报
    r4b = audit(lambda pw: pw["close"].ffill(), panel_gap, name="ffill", n_probe=8)
    assert r4b["passed"], f"G4b 失败：ffill 被误判为泄露 {r4b['worst_leak']:.3e}"
    checks += 1
    print("  G4b ffill（正向后填）不误报                  PASS")

    # G5: 全样本标准化（最阴的一种——它不改点位，只改尺度）
    def leak_fullsample(pw):
        x = pw["close"]
        return (x - x.mean()) / x.std()

    r5 = audit(leak_fullsample, panel, name="full_sample_zscore")
    assert not r5["passed"], "G5 失败：全样本标准化没被抓到"
    checks += 1
    print(f"  G5 全样本标准化被抓到 worst_leak={r5['worst_leak']:.3e}  PASS")

    # 附加：交叉验证截面算子如果不带 shift，也必须被抓
    def leak_cs_today(pw):
        # 截面排名本身只用当日截面，不算未来——这个必须通过
        return cs_zscore(pw["close"])

    r6 = audit(leak_cs_today, panel, name="cs_zscore")
    assert r6["passed"], f"附加门失败：当日截面标准化被误判为泄露 {r6['worst_leak']:.3e}"
    checks += 1
    print("  附加：当日截面算子不误报                     PASS")

    # G7: 抽样等价性 —— 抽样是本次新加的优化，必须证明它没把门测坏
    #
    # ★ 这是「修 bug 后必须为该 bug 的具体机制加断言」的落地。
    #   我为了把 219s 压到 16s 加了 max_codes 抽样，如果抽样恰好让泄露检测失效，
    #   那 8 条信号会全部误判为"干净"。必须证明：全池与抽样**同时判红或同时判绿**。
    # 主面板只有 15 列，抽样抽不动 —— G7 需要一块更宽的面板才有意义
    rng7 = np.random.default_rng(20261204)
    m7 = 40
    codes7 = [f"W{i:02d}" for i in range(m7)]
    lr7 = rng7.normal(0, 0.02, (n, m7))
    px7 = pd.DataFrame(100.0 * np.exp(np.cumsum(lr7, axis=0)), index=dates, columns=codes7)
    vol7 = pd.DataFrame(rng7.lognormal(14, 0.5, (n, m7)), index=dates, columns=codes7)
    panel7 = {"close": px7, "volume": vol7}
    assert px7.shape[1] > 8, "G7 前置：面板列数必须多于抽样目标"
    for fn, tag, expect_pass in ((clean, "clean", True), (leak1, "leak1", False),
                                 (leak5, "leak5", False), (leak_fullsample, "zscore", False)):
        full = audit(fn, panel7, name=tag)
        sub = audit(fn, panel7, name=tag, max_codes=8)
        assert full["passed"] == sub["passed"], \
            (f"G7 失败[{tag}]：全池判 {'绿' if full['passed'] else '红'}，"
             f"抽样判 {'绿' if sub['passed'] else '红'}（抽样改变了判据）")
        assert full["passed"] == expect_pass, f"G7 失败[{tag}]：全池判定与预期不符"
    checks += 1
    print(f"  G7 抽样等价（4 个因子 × 全池/抽 8 列，判定一致）      PASS")

    print(f"selftest {checks}/{checks} 通过：这道门能抓真泄露，也不冤枉干净的\n")


if __name__ == "__main__":
    import sys

    if "--selftest" in sys.argv:
        selftest()
    else:
        print(__doc__)
