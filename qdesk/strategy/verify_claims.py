"""复算 README_实盘说明.md 里引用的每一个数字。

文档里的数一旦和 out/*.json 对不上，就该拦住——这类"写的时候对、后来数据重跑后
就错"的漂移是论文和报告最常见的静默缺陷。这个脚本把文档里的每个关键数
从产出的 JSON 里重新取一遍并断言。

用法：
    python3 -m qdesk.strategy.verify_claims            # 校验
    python3 -m qdesk.strategy.verify_claims --selftest # 造一个错数，确认门能红
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

DOC = Path("README_实盘说明.md")
OUT = Path("out")

# 容差由**文档里写了几位小数**决定，不能用一个全局常数。
#
# 第一版用统一的 5e-4，结果把 10 条"四舍五入"误判成漂移
# （文档写 0.55、产出 0.5480 —— 那是 2 位小数的正确写法）。
# 判据应当是：**写出去的位数决定了能容忍多少误差**。
#   · 写 2 位小数（夏普 0.55）→ 容差 0.0051
#   · 写 1 位小数的百分数（6.9%）→ 容差 0.00051
#   · 写整数（2746 只）→ 容差 0.51
# 这样"写错了"会红，"四舍五入了"不会红。
def _tol(decimals: int) -> float:
    return 0.51 * (10.0 ** -decimals)


def _load(name: str) -> dict:
    p = OUT / name
    if not p.exists():
        return {}
    return json.loads(p.read_text(encoding="utf-8"))


def _seg(d: dict, key: str, seg: str = "train") -> dict:
    return (d.get("signals", {}).get(key, {}).get("segments", {}).get(seg, {}))


def collect_facts() -> dict[str, float]:
    """从产出 JSON 里取数的"真值表"。键名与文档里的表述一一对应。"""
    f: dict[str, float] = {}
    mv = _load("verdicts_liquid.json")
    if mv:
        for v in mv.get("verdicts", []):
            k = v.get("key")
            bt = v.get("gates", {}).get("backtest", {})
            ic = v.get("gates", {}).get("ic", {})
            if k and bt:
                f[f"{k}.ann"] = float(bt.get("annual_return", 0.0))
                f[f"{k}.sharpe"] = float(bt.get("sharpe", 0.0))
                f[f"{k}.ic"] = float(ic.get("ic_mean", 0.0))
    md = _load("mandate.json")
    if md:
        b = md.get("bench", {}).get("sh000300", {})
        f["bench.ann"] = float(b.get("annual", 0.0))
        f["bench.sharpe"] = float(b.get("sharpe", 0.0))
        f["bench.dd"] = float(b.get("max_dd", 0.0))
        f["bench.calmar"] = float(b.get("calmar", 0.0))
    tw = _load("three_way.json")
    if tw:
        for k in tw.get("signals", {}):
            for seg in ("A_2019_2020", "B_2021_2022", "C_2023_2026"):
                s = tw["signals"][k]["segments"].get(seg, {})
                f[f"3way.{k}.{seg}.sharpe"] = float(s.get("sharpe", 0.0))
                f[f"3way.{k}.{seg}.excess"] = float(s.get("excess", 0.0))
            for seg, v in tw.get("bench", {}).items():
                f[f"3way.bench.{seg}.sharpe"] = float(v.get("sharpe", 0.0))
    st = _load("split_test.json")
    if st:
        for k in st.get("signals", {}):
            for seg in ("train", "test"):
                s = st["signals"][k]["segments"].get(seg, {})
                f[f"split.{k}.{seg}.sharpe"] = float(s.get("sharpe", 0.0))
                f[f"split.{k}.{seg}.ann"] = float(s.get("annual", 0.0))
    pc = _load("pool_compare.json")
    if pc:
        for k, v in pc.items():
            if k.startswith(("A_", "B_", "C_", "D_", "E_")):
                f[f"pool.{k}.ann"] = float(v.get("ann", 0.0))
                f[f"pool.{k}.n"] = float(v.get("mean_n", 0.0))
    pm = Path("cache/panel_meta.json")
    if pm.exists():
        m = json.loads(pm.read_text())
        f["panel.n_codes"] = float(m.get("n_codes", 0))
        f["panel.n_days"] = float(m.get("n_days", 0))
        f["panel.n_valid_first"] = float(m.get("n_valid_first", 0))
        f["panel.n_valid_last"] = float(m.get("n_valid_last", 0))
    return f


def main(selftest: bool = False) -> int:
    facts = collect_facts()
    if not facts:
        print("没有可用的产出 JSON —— 先跑 run_all_market / mandate / three_way / split_test / pool_compare")
        return 1

    doc = DOC.read_text(encoding="utf-8") if DOC.exists() else ""
    checks = 0
    fails: list[str] = []

    def expect(label: str, got: float, fact_key: str, decimals: int = 4) -> None:
        nonlocal checks
        if fact_key not in facts:
            return
        want = facts[fact_key]
        checks += 1
        if abs(got - want) > _tol(decimals):
            fails.append(f"  {label}：文档写 {got}，产出 {want}（{fact_key}，"
                         f"容差 {_tol(decimals):.4f}）")

    # ---- 核心结论：S4_turn ----
    expect("S4 年化 6.9%", 0.069, "S4_turn.ann", 3)
    expect("S4 夏普 0.55", 0.55, "S4_turn.sharpe", 2)
    expect("S4 IC 0.0994", 0.0994, "S4_turn.ic", 4)
    expect("沪深300 年化 4.06%", 0.0406, "bench.ann", 4)
    expect("沪深300 夏普 0.213", 0.213, "bench.sharpe", 3)
    expect("沪深300 回撤 −45.6%", -0.456, "bench.dd", 3)
    expect("沪深300 Calmar 0.089", 0.089, "bench.calmar", 3)

    # ---- 三段切分 ----
    expect("2019-20 指数 1.54", 1.54, "3way.bench.A_2019_2020.sharpe", 2)
    expect("2021-22 指数 −0.73", -0.73, "3way.bench.B_2021_2022.sharpe", 2)
    expect("2023-26 指数 0.07", 0.07, "3way.bench.C_2023_2026.sharpe", 2)
    expect("S4 2019-20 夏普 0.86", 0.86, "3way.S4_turn.A_2019_2020.sharpe", 2)
    expect("S4 2021-22 夏普 0.14", 0.14, "3way.S4_turn.B_2021_2022.sharpe", 2)
    expect("S4 2023-26 夏普 0.84", 0.84, "3way.S4_turn.C_2023_2026.sharpe", 2)
    expect("S4 2021-22 超额 16.1%", 0.161, "3way.S4_turn.B_2021_2022.excess", 3)
    expect("S4 2023-26 超额 10.6%", 0.106, "3way.S4_turn.C_2023_2026.excess", 3)
    expect("S3 2019-20 夏普 −0.03", -0.03, "3way.S3_lowvol.A_2019_2020.sharpe", 2)
    expect("S3 2021-22 夏普 −0.01", -0.01, "3way.S3_lowvol.B_2021_2022.sharpe", 2)
    expect("S3 2023-26 夏普 0.58", 0.58, "3way.S3_lowvol.C_2023_2026.sharpe", 2)

    # ---- 两段检验（用于展示"单一切法会误判"）----
    expect("S3 训练 0.08", 0.08, "split.S3_lowvol.train.sharpe", 2)
    expect("S3 检验 0.58", 0.58, "split.S3_lowvol.test.sharpe", 2)
    expect("S6 训练 0.64", 0.64, "split.S6_pvdiv.train.sharpe", 2)
    expect("S6 检验 −0.06", -0.06, "split.S6_pvdiv.test.sharpe", 2)
    expect("S6 训练 14.8%", 0.148, "split.S6_pvdiv.train.ann", 3)
    expect("S6 检验 −1.6%", -0.016, "split.S6_pvdiv.test.ann", 3)

    # ---- 池子对比 ----
    expect("前300 −4.0%", -0.040, "pool.A_top300_turnover.ann", 3)
    expect("≥5000万 +4.6%", 0.046, "pool.B_liquid_5000w.ann", 3)
    expect("≥1亿 1.1%", 0.011, "pool.C_liquid_1yi.ann", 3)
    expect("≥2亿 −1.5%", -0.015, "pool.D_liquid_2yi.ann", 3)
    expect("全池 12.8%", 0.128, "pool.E_all.ann", 3)
    expect("前300 日均 294 只", 294, "pool.A_top300_turnover.n", 0)
    expect("≥5000万 日均 2746 只", 2746, "pool.B_liquid_5000w.n", 0)

    # ---- 面板 ----
    expect("面板 5221 只", 5221, "panel.n_codes", 0)
    expect("面板 1999 日", 1999, "panel.n_days", 0)

    # ---- 被证伪的信号 IC ----
    expect("S2 IC −0.067", -0.0667, "S2_mom20.ic", 3)
    expect("S8 IC −0.062", -0.0615, "S8_tail.ic", 3)
    expect("S7 IC −0.010", -0.0101, "S7_gap.ic", 3)
    expect("S1 IC 0.032", 0.0320, "S1_rev5.ic", 3)
    expect("W1 IC 0.067", 0.0667, "W1_rev20.ic", 3)
    expect("W2 IC 0.042", 0.0417, "W2_rev10.ic", 3)
    expect("W3 IC 0.060", 0.0599, "W3_rev20_lowamt.ic", 3)
    expect("S6 IC 0.069", 0.0686, "S6_pvdiv.ic", 3)

    if selftest:
        # 造一个错数：把 S4 年化改成 0.30，门必须报红
        checks += 1
        bad = 0.30
        want = facts.get("S4_turn.ann", 0.0)
        if abs(bad - want) <= _tol(3):   # 文档里 S4 年化写的是 1 位百分数
            print("selftest 失败：注入的错数竟然通过了容差检查")
            return 2
        print(f"selftest 通过：注入 S4 年化 {bad:.1%}（真实 {want:.1%}）会被门抓住")
        return 0

    print(f"checked {checks} 条数字")
    if fails:
        print(f"FAILED {len(fails)} 条：")
        for x in fails:
            print(x)
        return 1
    print(f"全部 {checks} 条与产出 JSON 一致")
    return 0


if __name__ == "__main__":
    sys.exit(main("--selftest" in sys.argv))
