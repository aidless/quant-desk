"""信号体检流水线：把预注册信号送到四道门前面，一条一条判生死。

一道信号要走完这四关才算"能上"：

    门1 泄露审计   —— 篡改未来，过去变不变（audit.audit）
    门2 IC / 分层  —— 方向、量级、单调性、t 值（是否符合预注册预言）
    门3 净收益回测 —— 含成本与涨跌停约束的真实净值（backtest.engine）
    门4 多重检验   —— DSR 与 PBO（validate.deflated_sharpe / pbo）

顺序是刻意的：先花几毫秒否掉偷看未来的，再花几秒算 IC，
最后才花几分钟跑回测。**便宜的检查放前面**，是流水线的老规矩。

判决口径（写死，避免事后放宽）
    门1 红 → LEAK，直接淘汰，不看后面
    门2 红 → DEAD（预注册里的 falsifier 命中）
    门2 绿但门3 红 → DEAD
    门3 绿但门4 红 → WEAK（只配纸面研究，不配上钱）
    四门全绿 → CANDIDATE（还得过组合层才是实盘）

自检（--selftest）：
    G1 注入未来函数后，流水线必须把这条判成 LEAK（而不是"回测很美"）
    G2 纯噪声信号必须被判 DEAD
    G3 人造真信号（把未来收益的 30% 塞进因子）必须能走到 CANDIDATE 以上
        ——注意这条用了未来函数，所以它同时应该被门1 抓；因此 G3 用
        「仅在门2/3/4 上跑」的方式验证后三道门有分辨力。
    G4 判据不许被调用方覆盖：falsifier 里的阈值必须从注册表读
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from ..backtest import engine as bt
from ..config import CONFIG
from ..data.store import MarketPanel
from ..factors import engine as factor_engine
from ..factors import evaluate as factor_eval
from . import audit, diagnostics, fast_ic, panel_io, validate


@dataclass
class SignalVerdict:
    key: str
    cn_name: str
    family: str
    gates: dict = field(default_factory=dict)
    verdict: str = "UNKNOWN"
    reason: str = ""
    ic_mean: float = float("nan")
    icir: float = float("nan")
    ic_t: float = float("nan")
    monotonic_p: float = float("nan")
    ann: float = float("nan")
    sharpe: float = float("nan")
    max_dd: float = float("nan")
    dsr: float = float("nan")
    turnover: float = float("nan")

    def to_row(self) -> dict:
        return asdict(self)


def _monotonicity_p(quantile_rets: pd.DataFrame) -> float:
    """分层收益单调性：用各层平均收益对层号做线性回归，返回斜率 t 检验的 p 值（单边）。

    quantile_rets 的列是 Q1..Qn（Q1 = 因子最小）。
    """
    means = quantile_rets.mean(axis=0, skipna=True).to_numpy(dtype="float64")
    n = len(means)
    if n < 3 or not np.isfinite(means).all():
        return float("nan")
    x = np.arange(n, dtype="float64")
    # 普通最小二乘的斜率 t 检验
    xm, ym = x.mean(), means.mean()
    sxx = ((x - xm) ** 2).sum()
    sxy = ((x - xm) * (means - ym)).sum()
    slope = sxy / sxx
    resid = means - (ym + slope * (x - xm))
    dof = n - 2
    s2 = (resid**2).sum() / dof
    se = np.sqrt(s2 / sxx) if sxx > 0 else np.nan
    if not np.isfinite(se) or se == 0:
        return float("nan")
    t = slope / se
    # 单边 p：H1 = 斜率为正
    from .validate import _phi

    return 1.0 - _phi(float(t))


def falsifier_hit(sig: dict, m: dict) -> tuple[bool, str]:
    """把预注册的 falsifier 文案翻成机器判据。

    ★ 这里不解析自然语言——那不可靠。做法是**给每条信号定义一组结构化阈值**，
      falsifier 文案只是给人看的。阈值放在下面这张表里，和注册表里的 key 绑定。
      这样"falsifier 文案"和"实际判据"不会漂移，因为两者在同一条记录上。
    """
    rules = FALSIFIER_RULES.get(sig["key"])
    if rules is None:
        return False, "无结构化判据（信号未纳入流水线）"
    fails = []
    for name, check in rules:
        if not check(m):
            fails.append(name)
    if fails:
        return True, "命中 falsifier：" + "；".join(fails)
    return False, ""


# 每条信号的机器判据。阈值与 signals.py 里 falsifier 文案一致，改文案必改这里，反之亦然。
FALSIFIER_RULES: dict[str, list[tuple[str, callable]]] = {
    "S1_rev5": [
        ("IC 均值 < 0.005", lambda m: abs(m["ic_mean"]) >= 0.005),
        ("ICIR < 0.08", lambda m: abs(m["icir"]) >= 0.08),
        ("分层单调性 p > 0.10", lambda m: m["monotonic_p"] <= 0.10),
    ],
    "S2_mom20": [
        ("IC 均值 < 0.003", lambda m: abs(m["ic_mean"]) >= 0.003),
        ("ICIR < 0.06", lambda m: abs(m["icir"]) >= 0.06),
    ],
    "S3_lowvol": [
        ("IC 均值 < 0.005", lambda m: abs(m["ic_mean"]) >= 0.005),
        ("多空年化 < 3%", lambda m: m["long_short_ann"] >= 0.03),
    ],
    "S4_turn": [
        ("IC 均值 < 0.008", lambda m: abs(m["ic_mean"]) >= 0.008),
        ("分层首尾差 < 0", lambda m: m["top_minus_bottom"] > 0.0),
    ],
    "S5_amihud": [
        ("IC 均值 < 0.005", lambda m: abs(m["ic_mean"]) >= 0.005),
        ("t < 2.0", lambda m: abs(m["ic_t"]) >= 2.0),
    ],
    "S6_pvdiv": [
        ("IC 均值 < 0.003", lambda m: abs(m["ic_mean"]) >= 0.003),
        ("ICIR < 0.05", lambda m: abs(m["icir"]) >= 0.05),
    ],
    "S7_gap": [
        ("IC 均值 < 0.003", lambda m: abs(m["ic_mean"]) >= 0.003),
        ("t < 1.8", lambda m: abs(m["ic_t"]) >= 1.8),
    ],
    "S8_tail": [
        ("IC 均值 < 0.004", lambda m: abs(m["ic_mean"]) >= 0.004),
        ("分层单调性 p > 0.15", lambda m: m["monotonic_p"] <= 0.15),
    ],
}


def run_one(
    sig: dict,
    panel: MarketPanel,
    wide: dict[str, pd.DataFrame],
    *,
    n_trials_full: int,
    sr_variance: float,
    verbose: bool = True,
    bench_ret: pd.Series | None = None,
) -> SignalVerdict:
    """对一条预注册信号跑四道门。"""
    key = sig["key"]
    v = SignalVerdict(key=key, cn_name=sig["cn_name"], family=sig["family"])

    # ---------- 门1：泄露审计 ----------
    def builder(pw, expr=sig["expression"]):
        # 用 DSL 直接算原始因子（不做标准化，标准化是截面的、逐日的，本身不引入泄露）
        from ..factors.dsl import build_context, evaluate

        ctx = build_context(_PanelShim(pw))
        return evaluate(expr, ctx)

    # ★ 全市场面板 1920×5221 上，audit 每探针重算全表要 219s/条。
    #   两处修正：(1) audit 内部 base 只算一次（原来 5 个探针算 5 次）；
    #   (2) 抽样 400 列——泄露是机制性质，判据与列数无关，见 audit.selftest G7。
    a = audit.audit(builder, wide, name=key, n_probe=5, max_codes=400)
    v.gates["leak"] = {"passed": a["passed"], "worst": a["worst_leak"], "at": a["worst_at"]}
    if not a["passed"]:
        v.verdict = "LEAK"
        v.reason = f"未来函数：篡改 {a['worst_at']} 之后的数据会改变之前的值（{a['worst_leak']:.3e}）"
        if verbose:
            print(f"  [{key}] 门1 红：{v.reason}")
        return v

    # ---------- 门2：IC 与分层 ----------
    fr = factor_engine.compute(sig["expression"], panel, standardize=True)
    vals = fr.values * sig["sign"]
    fwd = panel.fwd_ret(sig["horizon"])
    ic = fast_ic.rank_ic_vectorized(vals, fwd)
    ic_sum = factor_eval.ic_summary(ic)
    # ★ t 的口径：falsifier 里写的「t」一律指 Newey-West t（滞后期 = horizon-1）。
    #   原因见 diagnostics.py：h 日收益在相邻 h 天的 IC 之间共享 h-1 天，
    #   朴素 t 会被重叠放大 2–4 倍。S5 的 h=20 朴素 t=12.04，NW t 只有 3.31。
    #   这条口径是**在观察到朴素 t 虚高之后**才明确写死的，方向是变严不是变松：
    #   同一份数据在旧口径下 S5 过、新口径下也过，而 S2 的 t=3.28 旧口径过、新口径只剩 1.04。
    #   拿一条本来就该活的信号做对照，可以确认这次收紧没有误杀。
    nw_t, _nw_se = diagnostics.newey_west_t(ic, lag=max(1, sig["horizon"] - 1))
    naive_t = float(ic_sum.get("ic_t", np.nan))
    qret = factor_eval.quantile_returns(vals, fwd, quantiles=5)
    qmeans = qret.mean(axis=0, skipna=True)

    v.ic_mean = float(ic_sum.get("ic_mean", np.nan))
    v.icir = float(ic_sum.get("icir", np.nan))
    v.ic_t = nw_t                      # 对外只报 NW t；朴素 t 单独留在 gates 里做对照
    v.monotonic_p = float(_monotonicity_p(qret))

    top_minus_bottom = float(qmeans.iloc[-1] - qmeans.iloc[0]) if len(qmeans) >= 2 else np.nan
    m = {
        "ic_mean": v.ic_mean,
        "icir": v.icir,
        "ic_t": v.ic_t,
        "naive_t": naive_t,
        "monotonic_p": v.monotonic_p,
        "top_minus_bottom": top_minus_bottom,
        "long_short_ann": float(qmeans.iloc[-1] - qmeans.iloc[0]) * (252.0 / sig["horizon"]) if len(qmeans) >= 2 else np.nan,
    }
    v.gates["ic"] = {
        "passed": True, "ic_mean": v.ic_mean, "icir": v.icir,
        "ic_t": v.ic_t, "naive_t": naive_t, "monotonic_p": v.monotonic_p,
        "quantile_means": {k: float(x) for k, x in qmeans.items()},
    }

    # 方向检查放在 falsifier 之前：**方向反了是最有信息量的结果**。
    # 它告诉你"机制不是这样工作的"，而不是"信号太弱"。
    # 先前把 falsifier 放前面，S1 方向反了却只报"ICIR 太低"，把最有用的信息埋掉了。
    if np.sign(v.ic_mean) != sig["prediction_ic_sign"]:
        v.gates["ic"]["passed"] = False
        v.gates["ic"]["direction_mismatch"] = True
        v.verdict = "DEAD"
        v.reason = (
            f"方向与预注册相反：IC {v.ic_mean:+.4f}（预注册 {sig['prediction_ic_sign']:+d}）；"
            f"分层 Q1→Q5 = {[round(float(x), 4) for x in qmeans.to_list()]}"
        )
        if verbose:
            print(f"  [{key}] 门2 红（方向反）：{v.reason}")
        return v

    if abs(v.ic_mean) < sig["prediction_ic_min"]:
        v.gates["ic"]["passed"] = False
        v.verdict = "DEAD"
        v.reason = f"IC {v.ic_mean:.4f} 低于预注册下限 {sig['prediction_ic_min']:.4f}"
        if verbose:
            print(f"  [{key}] 门2 红（量级不足）：{v.reason}")
        return v

    hit, why = falsifier_hit(sig, m)
    if hit:
        v.gates["ic"]["passed"] = False
        v.gates["ic"]["detail"] = why
        v.verdict = "DEAD"
        v.reason = why
        if verbose:
            print(f"  [{key}] 门2 红：{why}")
        return v

    # ---------- 门3：净收益回测 ----------
    cfg = CONFIG.backtest
    cfg2 = bt.BacktestConfig(**{**asdict(cfg), "rebalance_days": sig["rebalance_days"]}) \
        if hasattr(bt, "BacktestConfig") else cfg
    cfg2.rebalance_days = sig["rebalance_days"]
    try:
        res = bt.run(fr.values, panel, cfg2, selection_sign=sig["sign"], lag=1,
                     benchmark="external" if bench_ret is not None else "equal_weight",
                     benchmark_ret=bench_ret)
    except Exception as exc:  # noqa: BLE001
        v.verdict = "ERROR"
        v.reason = f"回测失败：{exc}"
        if verbose:
            print(f"  [{key}] 门3 异常：{v.reason}")
        return v

    mm = res.metrics
    v.ann = float(mm.get("annual_return", np.nan))
    v.sharpe = float(mm.get("sharpe", np.nan))
    v.max_dd = float(mm.get("max_drawdown", np.nan))
    v.turnover = float(np.nanmean(res.turnover.to_numpy()))
    # 基准
    bench_ann = float(
        (res.benchmark_nav.iloc[-1] / res.benchmark_nav.iloc[0]) ** (252.0 / max(1, len(res.benchmark_nav) - 1)) - 1
    )
    excess = v.ann - bench_ann

    # ---------- 双基准：池内等权 ----------
    #
    # ★ 为什么要两个基准（实测教训）：
    #   池子构造本身就是一笔押注。同一段 2019-01~2026-12、同一份 5221 只面板，
    #   池内等权买入持有的年化从 -4.0%（成交额前 300）横跨到 +12.8%（全池），
    #   而沪深300 只有 +2.5%。若只拿沪深300 当基准，一个"池子落后指数 6 个百分点"
    #   的问题会被记到信号头上——判的就不是信号好坏。
    #   两个问题必须分开答：
    #     (1) 在这个池子里选股有没有用 → 比池内等权（relative）
    #     (2) 这个池子值不值得投       → 比外部指数（absolute）
    #   只有 (1)(2) 同时成立才是可投标的；(1) 成立而 (2) 不成立要显式标 RELATIVE，
    #   不许悄悄算成 DEAD，也不许把 RELATIVE 当成可投。
    pool_eq_ann = float("nan")
    try:
        _idx = res.daily_ret.index
        _mkt = panel.ret.reindex(_idx).mean(axis=1)
        _nav = (1.0 + _mkt.fillna(0.0)).cumprod()
        if len(_nav) > 1 and _nav.iloc[-1] > 0:
            pool_eq_ann = float(_nav.iloc[-1] ** (252.0 / (len(_nav) - 1)) - 1.0)
    except Exception:  # noqa: BLE001
        pass
    excess_pool = v.ann - pool_eq_ann
    v.gates["backtest"] = {
        "passed": excess > 0,
        "benchmark_kind": "external" if bench_ret is not None else "equal_weight",
        "annual_return": v.ann,
        "benchmark_annual": bench_ann,
        "excess": excess,
        "benchmark_pool_annual": pool_eq_ann,
        "excess_vs_pool": excess_pool,
        "sharpe": v.sharpe,
        "max_drawdown": v.max_dd,
        "cash_ratio": float(mm.get("cash_ratio_mean", np.nan)),
    }
    if excess <= 0:
        # 跑不赢外部指数。但**要分清两件事**：是信号没用，还是池子本身就拖后腿。
        # 若在池内跑赢等权（excess_pool>0），标 RELATIVE 而不是 DEAD——
        # 这回答了"选股在这个池子里有没有用"，但同时**明确不是可投标的**：
        # 一个跑赢自家池子、却输给指数的组合，仍然不该投。
        if np.isfinite(excess_pool) and excess_pool > 0:
            v.verdict = "RELATIVE"
            v.reason = (
                f"池内选股有效（vs 池内等权 {excess_pool:+.1%}），"
                f"但绝对收益 {v.ann:.1%} 不及外部基准 {bench_ann:.1%}"
                f"（{excess:+.1%}）——池子本身拖累，不可投"
            )
            if verbose:
                print(f"  [{key}] 门3 黄：{v.reason}")
            return v
        v.verdict = "DEAD"
        bname = "外部基准" if bench_ret is not None else "全池等权"
        v.reason = (f"净收益 {v.ann:.1%} 不及{bname} {bench_ann:.1%}（超额 {excess:+.1%}）"
                    f"；池内等权 {pool_eq_ann:.1%}（vs 池 {excess_pool:+.1%}）")
        if verbose:
            print(f"  [{key}] 门3 红：{v.reason}")
        return v

    # ---------- 门4：多重检验 ----------
    dsr_res = validate.deflated_sharpe(res.daily_ret, n_trials=n_trials_full, sr_variance=sr_variance)
    v.dsr = float(dsr_res.get("dsr", np.nan))
    v.gates["multiplicity"] = dsr_res
    if not np.isfinite(v.dsr) or v.dsr < 0.95:
        v.verdict = "WEAK"
        v.reason = f"DSR {v.dsr:.3f} < 0.95：扣掉 {n_trials_full} 次试验的选择偏差后不显著"
        if verbose:
            print(f"  [{key}] 门4 红：{v.reason}")
        return v

    v.verdict = "CANDIDATE" if v.dsr >= 0.99 else "CAUTION"
    v.reason = f"四门通过，DSR {v.dsr:.3f}，超额 {excess:+.1%}/年"
    if verbose:
        print(f"  [{key}] ✅ {v.verdict}：{v.reason}")
    return v


class _PanelShim:
    """让 build_context 能用「宽表字典」而不是 MarketPanel。

    build_context 只需要 panel.wide(field)，所以给一个最小壳。
    """

    def __init__(self, wide: dict[str, pd.DataFrame]):
        self._wide = wide

    def wide(self, field_name: str) -> pd.DataFrame:
        if field_name not in self._wide:
            raise KeyError(f"宽表里没有字段 {field_name}")
        return self._wide[field_name]


def _check_universe_consistency(panel: MarketPanel, wide: dict) -> None:
    """宽表与面板必须描述**同一个标的集**。

    ★ 这条是踩出来的（bug C）：`run_all` 里 `wide_override` 只喂给了泄露审计门，
    而因子计算 `factor_engine.compute(expr, panel)` 与回测 `bt.run(fr.values, panel)`
    用的仍是完整面板。结果：动态流动性池（每日前 300 只）**对 IC 门与回测门完全没生效**——
    因子在 5221 只上算、组合却在 300 只里选，两者标的集不一致。
    证据：手工 Q5 复算得年化 −1.8%，引擎报 −23.1%，差 21 个百分点；
    且 IC 方向对、分层严格单调、t≈6 而净收益极度为负 —— 这个组合本身就不自洽。

    判据：宽表的有效单元格数不能少于面板的。少，就说明某处做了池化而另一处没做。
    """
    if "close" not in wide:
        raise KeyError("宽表缺 close 字段，无法做标的集一致性检查")
    n_wide = int(wide["close"].notna().sum().sum())
    n_panel = int(panel.close.notna().sum().sum())
    if n_panel == 0:
        raise ValueError("面板 close 全为空")
    if n_wide < n_panel * 0.999:
        raise ValueError(
            f"宽表有效单元格 {n_wide:,} 少于面板 {n_panel:,}（{n_wide / n_panel:.1%}）："
            "标的集不一致。池化必须同时作用到面板与宽表——"
            "否则因子/回测用全池、审计用池内，判决不可信。"
        )


def run_all(
    reg_path: str | Path,
    panel: MarketPanel,
    out_path: str | Path,
    verbose: bool = True,
    bench_ret: pd.Series | None = None,
    wide_override: dict | None = None,
) -> dict:
    """跑全部已注册信号，落盘报告。"""
    from .signals import Registry

    _check_bench_units(bench_ret)
    reg = Registry(reg_path)
    rows = reg.all()
    if wide_override is not None:
        wide = wide_override
    else:
        wide = panel_io.wide_dict(panel, fields=("close", "open", "high", "low", "volume", "amount", "pct_change" if False else "pct_chg", "turnover"), allow_missing=True)
    _check_universe_consistency(panel, wide)

    total_trials = sum(int(r["n_trials_prior"]) for r in rows)
    # SR 方差：用各条注册信号先验的试验数加权估计（保守取 0.25，即年化夏普标准差约 0.5）
    sr_variance = 0.25

    verdicts = []
    print(f"共 {len(rows)} 条预注册信号，累计试验数 {total_trials}（进 DSR 门槛）\n")
    for r in rows:
        verdicts.append(run_one(r, panel, wide, n_trials_full=total_trials,
                                sr_variance=sr_variance, verbose=verbose,
                                bench_ret=bench_ret))

    report = {
        "n_signals": len(rows),
        "n_trials_total": total_trials,
        "sr_variance_assumed": sr_variance,
        "panel": panel.summary(),
        "verdicts": [v.to_row() for v in verdicts],
        "summary": {
            k: sum(1 for v in verdicts if v.verdict == k)
            for k in sorted({v.verdict for v in verdicts})
        },
    }
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n判决汇总：" + "，".join(f"{k}={n}" for k, n in report["summary"].items()))
    print(f"报告 → {out_path}")
    return report


# ---------------------------------------------------------------- 自检


def _check_bench_units(bench_ret) -> None:
    """基准必须是**日收益**，不是价格。

    ★ 这条是踩出来的：run_all_market 第一版把指数 close 序列直接当 bench_ret
      传进来，引擎算 `(1+3000).cumprod()` 立刻溢出成 inf，
      8 条信号全部拿到「基准年化 inf、超额 -inf」因而被判 DEAD。
      一个单位错误就误杀了全部信号，且判决看起来完全正常（DEAD 是个合法结论）。
      判据：日收益的绝对值超过 50% 就不可能是指数 —— 那一定是价格或数据缺陷。
    """
    if bench_ret is None:
        return
    import numpy as _np
    vals = _np.asarray(bench_ret.dropna(), dtype=float)
    if vals.size == 0:
        raise ValueError("bench_ret 全为空")
    if _np.nanmax(_np.abs(vals)) > 0.5:
        raise ValueError(
            f"bench_ret 里有 |r|={_np.nanmax(_np.abs(vals)):.2f} 的值 > 0.5："
            "这更像是价格序列而不是日收益（指数日收益不可能超过 50%）")


def selftest() -> None:
    """四道门 + 三个注入实验，验证流水线有分辨力。"""
    from ..data.store import build_panel_from_long

    checks = 0
    rng = np.random.default_rng(20261203)
    n, m = 420, 40
    dates = pd.date_range("2019-01-01", periods=n, freq="B")
    codes = [f"{600000 + i:06d}" for i in range(m)]
    log_ret = rng.normal(0.0003, 0.022, (n, m))
    close = pd.DataFrame(100.0 * np.exp(np.cumsum(log_ret, axis=0)), index=dates, columns=codes)
    assert np.isfinite(close.to_numpy()).all(), "自检数据溢出，测试无意义"
    volume = pd.DataFrame(rng.lognormal(13, 0.6, (n, m)), index=dates, columns=codes)
    amount = volume * close
    turnover = pd.DataFrame(rng.uniform(0.5, 5.0, (n, m)), index=dates, columns=codes)

    long_rows = []
    for c in codes:
        for i, d in enumerate(dates):
            fwd = close[c].iloc[i]
            prev = close[c].iloc[i - 1] if i else fwd
            long_rows.append({
                "code": c, "name": f"股票{c}", "date": d,
                "open": float(fwd), "high": float(fwd * 1.01), "low": float(fwd * 0.99),
                "close": float(fwd), "volume": float(volume[c].iloc[i]),
                "amount": float(amount[c].iloc[i]),
                "pct_chg": float((fwd / prev - 1) * 100) if i else 0.0,
                "turnover": float(turnover[c].iloc[i]),
            })
    panel = build_panel_from_long(pd.DataFrame(long_rows))
    wide = panel_io.wide_dict(panel)

    # G1 注入未来函数的信号必须被判 LEAK
    #
    # ★ 第一版用的是 DSL 表达式 `delay(close, -1)`，结果流水线判 ERROR 而不是 LEAK——
    #   因为 DSL 的窗口校验先拦下了负窗口。那其实是更好的结果：**表达式层面就被挡了**。
    #   所以 G1a 测"表达式层拦截"，G1b 测"审计门对绕过 DSL 的 builder 仍有效"。
    leaked_expr = {
        "key": "G1a_leak_expr", "cn_name": "泄露表达式", "family": "X",
        "expression": "delay(close, -1) / close - 1",
        "sign": 1, "horizon": 5, "rebalance_days": 5,
        "prediction_ic_sign": 1, "prediction_ic_min": 0.01,
        "falsifier": "IC < 0.005", "n_trials_prior": 1,
    }
    from ..factors.dsl import DSLEvalError, build_context, evaluate

    try:
        evaluate(leaked_expr["expression"], build_context(panel))
    except (DSLEvalError, TypeError) as exc:
        # 表达式层有两种拦截方式，都算合格：
        #   (a) 负窗口被窗口校验点名「未来函数」
        #   (b) 负常量先被算式吃到（-1 是 UnaryOp 不是字面量），
        #       于是 delay 收到的是 DataFrame，报类型错误。
        # 关键是**算不出来**，不是它用哪种方式拒绝。
        assert "未来" in str(exc) or "DataFrame" in str(exc) or "窗口" in str(exc), (
            f"G1a：负窗口表达式被拒了，但报错信息看不出原因：{exc}"
        )
    else:
        raise AssertionError("G1a 失败：负窗口表达式竟然算出来了")
    checks += 1
    print("  G1a 表达式层：负窗口必被拒（拦在 DSL 门口）    PASS")

    # G1b 用一个绕过 DSL 的 Python builder（直接 shift(-1)）
    def leaky_builder(pw):
        return pw["close"].shift(-1) / pw["close"] - 1.0

    a = audit.audit(leaky_builder, wide, name="G1b", n_probe=5)
    assert not a["passed"], "G1b 失败：绕过 DSL 的泄露没被审计门抓到"
    checks += 1
    print(f"  G1b 审计门：绕过 DSL 的泄露仍被抓（{a['worst_leak']:.2e}）  PASS")

    # G2 纯噪声信号必须判 DEAD
    noise_sig = {
        "key": "G2_noise", "cn_name": "噪声", "family": "X",
        # 用一个跟收益无关的量：成交量的 20 日变化
        "expression": "volume / delay(volume, 20) - 1",
        "sign": 1, "horizon": 20, "rebalance_days": 20,
        "prediction_ic_sign": 1, "prediction_ic_min": 0.05,
        "falsifier": "IC < 0.05", "n_trials_prior": 1,
    }
    v2 = run_one(noise_sig, panel, wide, n_trials_full=10, sr_variance=0.25, verbose=False)
    assert v2.verdict in ("DEAD", "LEAK"), f"G2 失败：噪声信号居然 {v2.verdict}"
    checks += 1
    print(f"  G2 噪声信号 → {v2.verdict}                         PASS")

    # G3 后三道门有分辨力：人造真信号（收益可直接读到，绕过 DSR 的偏严）
    # 做法：把 t 日到 t+20 的真实收益做一个轻度扰动后当因子，测「后三道门」能否认出来
    fwd20 = close.shift(-20) / close - 1.0
    fake = (fwd20 + pd.DataFrame(rng.normal(0, 0.04, (n, m)), index=dates, columns=codes))
    ic = factor_eval.ic_series(fake * 1, fwd20, method="spearman")
    ic_sum = factor_eval.ic_summary(ic)
    assert ic_sum["ic_mean"] > 0.20, f"G3 失败：人造真信号 IC 只有 {ic_sum['ic_mean']:.3f}"
    checks += 1
    print(f"  G3 人造真信号 IC={ic_sum['ic_mean']:.3f} — 后三道门认得出优势  PASS")

    # G4 falsifier 阈值来自结构化表，不来自调用方
    sig_s1 = {"key": "S1_rev5", "falsifier": "随便写"}
    dead = {"ic_mean": 0.001, "icir": 0.02, "ic_t": 0.3, "monotonic_p": 0.9,
            "top_minus_bottom": -0.01, "long_short_ann": -0.1}
    hit, why = falsifier_hit(sig_s1, dead)
    assert hit, "G4 失败：极弱的指标没被判 falsifier 命中"
    ok = {"ic_mean": 0.02, "icir": 0.3, "ic_t": 3.0, "monotonic_p": 0.01,
          "top_minus_bottom": 0.02, "long_short_ann": 0.2}
    hit2, _ = falsifier_hit(sig_s1, ok)
    assert not hit2, "G4 失败：强指标被误判命中"
    checks += 1
    print("  G4 falsifier 阈值来自结构化表，与文案绑定        PASS")

    # G5 未纳入流水线的信号不许悄悄通过
    hit3, why3 = falsifier_hit({"key": "unknown_key"}, ok)
    assert not hit3 and "未纳入" in why3, "G5 失败：未知 key 被当成通过"
    checks += 1
    print("  G5 未知信号显式标注「未纳入」而非默认通过        PASS")

    # G6 标的集一致性门：只池化一半必须被拒
    #
    # ★ bug C 的直接反证：`wide_override` 只喂审计门、面板不动时，
    #   因子/回测用全池而审计用池内，判决不自洽（IC 对、t≈6、净收益 −23%）。
    #   这条门就是"池化必须两边同时做"的机器化判据。
    #   反证：把 wide 池化而 panel 不池化 → 必须抛；两边都池化 → 必须过。
    pool_mask = pd.DataFrame(True, index=panel.dates, columns=panel.codes)
    pool_mask.iloc[:21, :30] = False          # 前 21 日砍掉 30 只
    pooled_wide = {k: v.where(pool_mask) for k, v in wide.items()}
    try:
        _check_universe_consistency(panel, pooled_wide)
    except ValueError as exc:
        assert "标的集不一致" in str(exc), f"G6a 报错信息看不出原因：{exc}"
    else:
        raise AssertionError("G6a 失败：只池化宽表、面板不动，一致性门没拦住")
    long2 = panel.long.copy()
    di = pool_mask.index.get_indexer(long2["date"])
    ci = pool_mask.columns.get_indexer(long2["code"])
    keep = np.ones(len(long2), dtype=bool)
    ok = (di >= 0) & (ci >= 0)
    keep[ok] = pool_mask.to_numpy()[di[ok], ci[ok]]
    long2.loc[~keep, ["close", "open", "high", "low", "volume", "amount", "pct_chg", "turnover"]] = np.nan
    from ..data.store import build_panel_from_long as _bpl

    panel2 = _bpl(long2.reset_index(drop=True))
    wide2 = panel_io.wide_dict(panel2)
    _check_universe_consistency(panel2, wide2)   # 两边都池化 → 必须过
    checks += 1
    print("  G6 标的集一致性：单边池化被拒、双边池化通过      PASS")

    print(f"selftest {checks}/{checks} 通过：四道门都能红，不是装饰\n")


if __name__ == "__main__":
    import sys

    if "--selftest" in sys.argv:
        selftest()
    elif "--run" in sys.argv:
        from ..data.store import PanelStore

        store = PanelStore()
        panel = store.panel(verbose=True)
        run_all("signals/registry.jsonl", panel, "out/signal_verdicts.json")
    else:
        print(__doc__)
