"""⑥ 救活路径 1 的可执行版本：险企新增资金流向哪。

为什么不能照原规格做
--------------------
原规格要 `Δ(股票+基金) / Δ(资金运用余额)`。实测 akshare 的
`macro_china_insurance()` 后（全国月度，327 期，1999-01~2026-10）：

| 字段 | 非空区间 | 覆盖到 2025 政策吗 |
|---|---|---|
| 原保险保费收入 | 1999-01 ~ 2026-10 | **是**（100%） |
| 资产总额 | 1999-03 ~ 2026-10 | **是**（100%） |
| 银行存款 | 1999-01 ~ **2023-12** | 否 |
| 投资 | 1999-01 ~ **2020-07** | **否，差 5 年** |

「股票+基金」这个分项在**任何**免费源里都没有；「投资」总额也只到 2020-07，
而金规〔2025〕12 号是 2025 年的政策。**分子在政策窗口内根本不存在。**

所以改检验对象：不看"配了多少权益"，看「**新增资金有没有离开存款**」。
这在机制上仍是同一件事——政策放松权益上限，若真起作用，新增资金应当从
银行存款转向投资类资产。存款是唯一一直更新到 2023 的分项，且它是
投资的对立面（资金运用 ≈ 银行存款 + 投资 + 其它）。

    deposit_share_t   = 银行存款_t / 资产总额_t          存款占资产比
    flow_to_deposit_t = Δ银行存款_t / Δ资产总额_t        新增资金里存款占多少

★ 两个判据必须先声明：
  1. `Δ资产总额 ≤ 0` 的期**剔除**——分母为负会把"资产缩水"算成"资金流出存款"，
     符号直接反掉。这是这类比率最常见的错。
  2. 政策在 2025 年，而存款分项只到 2023-12。**政策后的样本根本不存在**，
     所以本模块只能给出"政策前的基准水平与趋势"，不能给出因果结论。
     它回答的是「这个指标在政策前是否稳定到足以当被解释变量」，
     而不是「政策有没有效果」。

能得出什么、不能得出什么
------------------------
能：存款占比的历史区间、季节性、以及"新增资金流向"这个指标的信噪比。
    若这个指标在政策前就剧烈波动（比如季度间 ±20pp），那它当被解释变量
    也没用——MDE 会大到任何政策效应都检不出。这是**有用的负面结论**。
不能：任何关于 12 号文效果的因果表述。
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path("out/insurer_flow.json")


def load_national() -> pd.DataFrame:
    """akshare 全国月度保险业数据 → 规整表（单位统一为亿元）。"""
    import akshare as ak

    df = ak.macro_china_insurance()
    cn = df[df["省市地区"] == "全国"].copy()
    cn["ym"] = pd.to_datetime(
        cn["统计时间"].astype(str).str.replace(".", "-", regex=False),
        format="%Y-%m", errors="coerce")
    cn = cn.dropna(subset=["ym"]).sort_values("ym").reset_index(drop=True)
    # 原始单位是万元
    for src, dst in [("原保险保费收入", "premium"), ("银行存款", "deposit"),
                     ("投资", "invest"), ("资产总额", "assets")]:
        cn[dst] = pd.to_numeric(cn[src], errors="coerce") / 1e4
    return cn[["ym", "premium", "deposit", "invest", "assets"]]


def flow_ratios(m: pd.DataFrame) -> pd.DataFrame:
    """算存款占比与新增资金流向。

    ★ `Δ资产总额 ≤ 0` 的期必须剔除（置 NaN），不能取绝对值也不能跳过分母直接算。
      这类比率的符号错是最隐蔽的：分母为负时"资产缩水 + 存款也缩水"会被算成
      "新增资金大举流向存款"，方向完全反。
    """
    out = m.copy()
    out["deposit_share"] = np.where(out["assets"] > 0,
                                    out["deposit"] / out["assets"], np.nan)
    out["invest_share"] = np.where(out["assets"] > 0,
                                   out["invest"] / out["assets"], np.nan)
    d_assets = out["assets"].diff()
    d_deposit = out["deposit"].diff()
    ok = d_assets > 0
    out["d_assets"] = d_assets.where(ok)
    out["d_deposit"] = d_deposit.where(ok)
    out["flow_to_deposit"] = np.where(ok, d_deposit / d_assets, np.nan)
    out["n_dropped_nonpositive"] = int((~ok & d_assets.notna()).sum())
    return out


def main() -> None:
    m = load_national()
    print(f"全国月度数据：{len(m)} 期 {m['ym'].min().date()} ~ {m['ym'].max().date()}")

    f = flow_ratios(m)
    n_drop = int((~((f["assets"].diff() > 0)) & f["assets"].diff().notna()).sum())
    print(f"剔除 Δ资产≤0 的期：{n_drop} 期")

    out: dict = {
        "n_periods": int(len(m)),
        "start": str(m["ym"].min().date()),
        "end": str(m["ym"].max().date()),
        "n_dropped_nonpositive_assets": n_drop,
        "coverage": {},
        "deposit_share_stats": {},
        "flow_to_deposit_stats": {},
        "verdict": "",
    }

    for col in ("premium", "deposit", "invest", "assets"):
        s = f[col].dropna()
        out["coverage"][col] = {
            "n": int(len(s)),
            "start": str(f.loc[s.index[0], "ym"].date()) if len(s) else None,
            "end": str(f.loc[s.index[-1], "ym"].date()) if len(s) else None,
        }
    print("\n字段覆盖：")
    for k, v in out["coverage"].items():
        print(f"  {k:<8} n={v['n']:>3}  {v['start']} ~ {v['end']}")

    # 存款占比：政策前（<=2023-12）的分布
    pre = f[f["ym"] <= "2023-12-01"]["deposit_share"].dropna()
    if len(pre) > 12:
        out["deposit_share_stats"] = {
            "n": int(len(pre)), "mean": float(pre.mean()),
            "std": float(pre.std(ddof=1)), "min": float(pre.min()),
            "max": float(pre.max()), "p10": float(pre.quantile(0.10)),
            "p90": float(pre.quantile(0.90)),
        }
        print(f"\n存款/资产（政策前 {len(pre)} 期）："
              f"均值 {pre.mean():.2%}  标准差 {pre.std(ddof=1):.2%}  "
              f"区间 [{pre.min():.1%}, {pre.max():.1%}]")

    # 新增资金流向：政策前的分布 + 信噪比
    fl = f["flow_to_deposit"].dropna()
    if len(fl) > 12:
        out["flow_to_deposit_stats"] = {
            "n": int(len(fl)), "mean": float(fl.mean()),
            "std": float(fl.std(ddof=1)), "min": float(fl.min()),
            "max": float(fl.max()),
            "share_abs_gt_0.5": float((fl.abs() > 0.5).mean()),
        }
        print(f"新增资金流向存款（{len(fl)} 期）：均值 {fl.mean():+.2%}  "
              f"标准差 {fl.std(ddof=1):.2%}  区间 [{fl.min():+.1%}, {fl.max():+.1%}]")
        print(f"  |flow| > 50% 的期占比：{(fl.abs() > 0.5).mean():.1%}"
              f"（越高说明这个指标越吵，越不适合当被解释变量）")

    # 判决：指标能不能当被解释变量
    reasons = []
    if out["coverage"]["deposit"]["end"] < "2025-01-01":
        reasons.append(
            f"存款分项只到 {out['coverage']['deposit']['end']}，政策（2025）之后无样本")
    if out["coverage"]["invest"]["end"] < "2021-01-01":
        reasons.append(
            f"投资分项只到 {out['coverage']['invest']['end']}，缺政策窗口 5 年")
    fs = out["flow_to_deposit_stats"]
    if fs and fs.get("std", 0) > 0.5:
        reasons.append(f"新增资金流向的月度标准差 {fs['std']:.2f} 过大，信噪比不足")
    if not reasons:
        reasons.append("数据覆盖与信噪比均满足，可进入回归")
    out["verdict"] = "；".join(reasons)

    print(f"\n判决：{out['verdict']}")
    print("\n★ 本模块只能给政策前的基准，不能给 12 号文的因果结论——"
          "政策后样本不存在。")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n→ {OUT}")

    # 落一份可读表（政策前最后 24 期）
    tab = f[f["ym"] <= "2023-12-01"].tail(24)[
        ["ym", "premium", "deposit", "assets", "deposit_share", "flow_to_deposit"]]
    tab.to_csv("out/insurer_flow.csv", index=False, encoding="utf-8-sig")
    print(f"→ out/insurer_flow.csv（政策前最后 24 期）")


if __name__ == "__main__":
    main()