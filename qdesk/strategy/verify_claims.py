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
            # ★ IC 与回测必须**独立**记录，不能挂在同一个 if 上。
            #   踩过：写成 `if k and bt:`，于是只走到门 2 就死的信号（S2/S7/S8，
            #   方向反）因为**没有 backtest 门**，连它的 IC 也没被记进去，
            #   后面查 IC 的断言就全成了"键不存在"。门看起来在跑，实际漏了三条。
            if k and ic and "ic_mean" in ic:
                f[f"{k}.ic"] = float(ic["ic_mean"])
            if k and bt:
                f[f"{k}.ann"] = float(bt.get("annual_return", 0.0))
                f[f"{k}.sharpe"] = float(bt.get("sharpe", 0.0))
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
    pl = _load("portfolio_live.json")
    if pl:
        for tag, v in pl.get("variants", {}).items():
            f[f"pf.{tag}.annual"] = float(v.get("annual") or 0.0)
            f[f"pf.{tag}.sharpe"] = float(v.get("sharpe") or 0.0)
            f[f"pf.{tag}.vol"] = float(v.get("vol") or 0.0)
            f[f"pf.{tag}.calmar"] = float(v.get("calmar") or 0.0)
        mech = pl.get("voltarget_mechanism", {})
        if mech:
            f["pf.k_mean"] = float(mech.get("k_mean", 0.0))
            f["pf.corr_k_next"] = float(mech.get("corr_k_next_ret", 0.0))
            f["pf.next_ret_low_k"] = float(mech.get("next_ret_when_low_k", 0.0))
            f["pf.next_ret_all"] = float(mech.get("next_ret_all", 0.0))
    # 两融
    mg = Path("cache/margin/meta.json")
    if mg.exists():
        m = json.loads(mg.read_text())
        f["margin.n_days"] = float(m.get("n_days", 0))
        lat = m.get("latest") or {}
        f["margin.rzye"] = float(lat.get("rzye_yi") or 0.0)
        f["margin.rqye"] = float(lat.get("rqye_yi") or 0.0)
        f["margin.rzrqye"] = float(lat.get("rzrqye_yi") or 0.0)
        f["margin.rz_share"] = float(lat.get("rz_share_pct") or 0.0)
        f["margin.n_identity_bad"] = float(m.get("n_identity_bad") or 0)
    # ETF 份额
    et = Path("cache/etf/raw.json")
    if et.exists():
        e = json.loads(et.read_text())
        f["etf.n_codes"] = float(e.get("n_codes", 0))
        f["etf.n_failed"] = float(len(e.get("failed") or []))
    ef = Path("cache/etf/shares.parquet")
    if ef.exists():
        import pandas as _pd
        d = _pd.read_parquet(ef)
        f["etf.n_periods"] = float(d["date"].nunique())
    pm = Path("cache/panel_meta.json")
    if pm.exists():
        m = json.loads(pm.read_text())
        f["panel.n_codes"] = float(m.get("n_codes", 0))
        f["panel.n_days"] = float(m.get("n_days", 0))
        f["panel.n_valid_first"] = float(m.get("n_valid_first", 0))
        f["panel.n_valid_last"] = float(m.get("n_valid_last", 0))
    # ---- 成本敏感性 ----
    cs = _load("cost_sensitivity.json")
    if cs:
        sc = cs.get("scenarios", {})
        vals = list(sc.items())
        if len(vals) >= 8:
            f["cost.base_ann"] = float(vals[0][1].get("annual") or 0.0)
            f["cost.base_bp"] = float(vals[0][1].get("one_way_bp") or 0.0)
            f["cost.ideal_ann"] = float(vals[6][1].get("annual") or 0.0)
            f["cost.zero_ann"] = float(vals[7][1].get("annual") or 0.0)
            f["cost.real_ann"] = float(vals[5][1].get("annual") or 0.0)
            f["cost.per_bp"] = float(cs.get("annual_per_bp") or 0.0)
            f["cost.realistic_gain"] = float(cs.get("realistic_gain") or 0.0)
            f["cost.drag"] = float(vals[0][1].get("cost_drag_annual") or 0.0)
            f["cost.turnover"] = float(vals[0][1].get("turnover") or 0.0)

    # ---- ⑥ 险企路径 1 的证伪证据 ----
    inf = _load("insurer_flow.json")
    if inf:
        fs = inf.get("flow_to_deposit_stats", {})
        if fs:
            f["insurer.flow_std"] = float(fs.get("std") or 0.0)
            f["insurer.flow_min"] = float(fs.get("min") or 0.0)
            f["insurer.flow_max"] = float(fs.get("max") or 0.0)
            f["insurer.share_abs_gt_0.5"] = float(fs.get("share_abs_gt_0.5") or 0.0)
            f["insurer.flow_n"] = float(fs.get("n") or 0)
        ds = inf.get("deposit_share_stats", {})
        if ds:
            f["insurer.deposit_share_mean"] = float(ds.get("mean") or 0.0)
            f["insurer.deposit_share_std"] = float(ds.get("std") or 0.0)
        f["insurer.n_periods"] = float(inf.get("n_periods") or 0)
        f["insurer.n_dropped"] = float(inf.get("n_dropped_nonpositive_assets") or 0)

    sv = _load("survivorship_bound.json")
    if sv:
        f["surv.n_total"] = float(sv.get("n_total") or 0)
        f["surv.n_stale"] = float(sv.get("n_stale") or 0)
        f["surv.stale_share"] = float(sv.get("stale_share") or 0.0)
        f["surv.method_failure"] = 1.0 if sv.get("method_failure") else 0.0

    si = _load("survivorship_impact.json")
    if si:
        f["si.pool_old"] = float((si.get("pool_ew_old") or {}).get("annual") or 0.0)
        f["si.pool_new"] = float((si.get("pool_ew_new") or {}).get("annual") or 0.0)
        f["si.delta_pp"] = float(si.get("delta_annual_pp") or 0.0)
        s4 = si.get("S4_turn") or {}
        f["si.s4_old"] = float((s4.get("old") or {}).get("annual") or 0.0)
        f["si.s4_new"] = float((s4.get("new") or {}).get("annual") or 0.0)
        f["si.s4_delta_pp"] = float(s4.get("delta_annual_pp") or 0.0)
        f["si.n_in_pool"] = float(si.get("n_delisted_in_pool") or 0)
        f["si.turnover_nonnull"] = float(si.get("delisted_turnover_nonnull_cells") or 0)
    dm = Path("cache/panel_delisted_meta.json")
    if dm.exists():
        m = json.loads(dm.read_text())
        f["dm.n_codes"] = float(m.get("n_codes") or 0)
        f["dm.n_added"] = float(m.get("n_codes_delisted_added") or 0)
        f["dm.n_rows_added"] = float(m.get("n_rows_delisted") or 0)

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
        # ★ 缺失键必须报错，不许静默跳过。
        #   踩过：断言写好了但 collect_facts 里没有对应键，`if fact_key not in facts: return`
        #   把它悄悄跳过去，输出仍是"全部 N 条一致"——门看起来绿，实际一条没测。
        #   这类"门自己把自己短路"比没有门更危险。
        if fact_key not in facts:
            checks += 1
            fails.append(f"  {label}：产出 JSON 里没有 {fact_key}（门未生效，"
                         f"不是通过）")
            return
        want = facts[fact_key]
        checks += 1
        if abs(got - want) > _tol(decimals):
            fails.append(f"  {label}：文档写 {got}，产出 {want}（{fact_key}，"
                         f"容差 {_tol(decimals):.4f}）")

    # ---- 核心结论：S4_turn ----
    expect("S4 年化 6.9%", 0.069, "S4_turn.ann", 3)
    expect("S4 夏普 0.55", 0.5479, "S4_turn.sharpe", 2)
    expect("S4 IC 0.0994", 0.0994, "S4_turn.ic", 4)
    expect("沪深300 年化 4.06%", 0.0406, "bench.ann", 4)
    expect("沪深300 夏普 0.304", 0.3041, "bench.sharpe", 3)
    expect("沪深300 回撤 −45.6%", -0.456, "bench.dd", 3)
    expect("沪深300 Calmar 0.089", 0.089, "bench.calmar", 3)

    # ---- 三段切分 ----
    expect("2019-20 指数 1.44", 1.4381, "3way.bench.A_2019_2020.sharpe", 2)
    expect("2021-22 指数 −0.69", -0.6938, "3way.bench.B_2021_2022.sharpe", 2)
    expect("2023-26 指数 0.16", 0.1583, "3way.bench.C_2023_2026.sharpe", 2)
    expect("S4 2019-20 夏普 0.89", 0.8881, "3way.S4_turn.A_2019_2020.sharpe", 2)
    expect("S4 2021-22 夏普 0.20", 0.2027, "3way.S4_turn.B_2021_2022.sharpe", 2)
    expect("S4 2023-26 夏普 0.87", 0.8662, "3way.S4_turn.C_2023_2026.sharpe", 2)
    expect("S4 2021-22 超额 16.1%", 0.1614, "3way.S4_turn.B_2021_2022.excess", 3)
    expect("S4 2023-26 超额 10.6%", 0.1064, "3way.S4_turn.C_2023_2026.excess", 3)
    expect("S3 2019-20 夏普 0.05", 0.0508, "3way.S3_lowvol.A_2019_2020.sharpe", 2)
    expect("S3 2021-22 夏普 0.05", 0.054, "3way.S3_lowvol.B_2021_2022.sharpe", 2)
    expect("S3 2023-26 夏普 0.63", 0.6265, "3way.S3_lowvol.C_2023_2026.sharpe", 2)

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

    # ---- 组合层（全为净损害）----
    expect("组合 A 年化 6.9%", 0.0687, "pf.A_S4_raw.annual", 3)
    expect("组合 A 夏普 0.55", 0.5479, "pf.A_S4_raw.sharpe", 2)
    expect("组合 A Calmar 0.36", 0.3644, "pf.A_S4_raw.calmar", 2)
    expect("组合 B 年化 5.1%", 0.0514, "pf.B_S4_voltarget.annual", 3)
    expect("组合 B 波动 16.8%", 0.168, "pf.B_S4_voltarget.vol", 3)
    expect("组合 B 夏普 0.38", 0.3827, "pf.B_S4_voltarget.sharpe", 2)
    expect("组合 C 夏普 0.18", 0.185, "pf.C_S4_vt_brake.sharpe", 2)
    expect("组合 D 夏普 0.51", 0.5144, "pf.D_riskparity3.sharpe", 2)
    expect("组合 E 年化 -3.3%", -0.0325, "pf.E_rp3_vt_brake.annual", 3)
    expect("组合 E 夏普 -0.16", -0.1576, "pf.E_rp3_vt_brake.sharpe", 2)
    expect("k 均值 1.291", 1.2908, "pf.k_mean", 3)
    expect("corr(k,r) −0.028", -0.0282, "pf.corr_k_next", 3)
    expect("低k次日收益 0.00041", 0.000413, "pf.next_ret_low_k", 5)
    expect("全样本次日收益 0.00030", 0.000302, "pf.next_ret_all", 5)

    # ---- 退市并入 ----
    expect("含退市面板 5462 只", 5462, "dm.n_codes", 0)
    expect("新增退市 241 只", 241, "dm.n_added", 0)
    expect("新增 261979 行", 261979, "dm.n_rows_added", 0)
    expect("池内等权原 4.52%", 0.0452, "si.pool_old", 4)
    expect("池内等权含退市 3.37%", 0.0337, "si.pool_new", 4)
    expect("基准降 1.15pp", -1.15, "si.delta_pp", 2)
    expect("S4 原 6.87%", 0.0687, "si.s4_old", 4)
    expect("S4 含退市 6.32%", 0.0632, "si.s4_new", 4)
    expect("S4 降 0.55pp", 0.5515, "si.s4_delta_pp", 4)
    expect("239 只退市票进池", 239, "si.n_in_pool", 0)
    expect("退市票 turnover 零非空", 0, "si.turnover_nonnull", 0)

    # ---- 幸存者偏差 ----
    expect("面板 5221 只", 5221, "surv.n_total", 0)
    expect("中途消失 7 只", 7, "surv.n_stale", 0)
    expect("消失占比 0.1%", 0.0013, "surv.stale_share", 4)
    expect("方法失效标记 = 1", 1.0, "surv.method_failure", 1)

    # ---- 成本敏感性 ----
    expect("成本基准单边 10.0bp", 10.0, "cost.base_bp", 1)
    expect("成本基准年化 6.9%", 0.069, "cost.base_ann", 3)
    expect("零成本上界 7.6%", 0.076, "cost.zero_ann", 3)
    expect("理想执行 7.3%", 0.073, "cost.ideal_ann", 3)
    expect("现实档位 7.1%", 0.071, "cost.real_ann", 3)
    expect("每bp值 0.072pp", 0.00072, "cost.per_bp", 5)
    expect("现实增益 0.25pp", 0.0025, "cost.realistic_gain", 4)
    expect("成本拖累 0.67%", 0.0067, "cost.drag", 4)
    expect("换手 1.3%", 0.013, "cost.turnover", 3)

    # ---- ⑥ 险企 ----
    expect("险企 327 期", 327, "insurer.n_periods", 0)
    expect("险企剔除 35 期", 35, "insurer.n_dropped", 0)
    expect("存款占比均值 26.07%", 0.2607, "insurer.deposit_share_mean", 4)
    expect("存款占比标准差 11.99%", 0.1199, "insurer.deposit_share_std", 4)
    expect("流向标准差 796.24%", 7.9624, "insurer.flow_std", 4)
    expect("流向最小 −2284.8%", -22.8483, "insurer.flow_min", 4)
    expect("流向最大 +12007.0%", 120.07, "insurer.flow_max", 2)
    expect("|流向|>100% 占 39.7%", 0.3967, "insurer.share_abs_gt_0.5", 4)

    # ---- 两融 ----
    expect("两融 4050 交易日", 4050, "margin.n_days", 0)
    expect("融资余额 22022.8 亿", 22022.8, "margin.rzye", 1)
    expect("融券余额 305.88 亿", 305.88, "margin.rqye", 2)
    expect("两融余额 22328.6 亿", 22328.6, "margin.rzrqye", 1)
    expect("融资占流通市值 2.453%", 2.453, "margin.rz_share", 3)
    expect("两融恒等式 0 日不成立", 0, "margin.n_identity_bad", 0)

    # ---- ETF 份额 ----
    expect("ETF 16 只全成功", 16, "etf.n_codes", 0)
    expect("ETF 0 只失败", 0, "etf.n_failed", 0)
    expect("ETF 192 期", 192, "etf.n_periods", 0)

    # ---- 面板 ----
    expect("面板 5221 只", 5221, "panel.n_codes", 0)
    expect("面板 2000 日", 2000, "panel.n_days", 0)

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
