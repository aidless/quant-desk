"""预测登记与核对：让「能不能预测」变成一个可证伪的实验。

为什么需要这个模块
------------------
用户要求「预测股市，三天后看差别大不大」。这个请求本身是对的——它把
「能不能预测」从一句争论变成了一个可检验的命题。要让它真的有检验力，
必须做三件事：

  1. **先登记，后看结果**。事后说"我早就觉得会涨"毫无意义。
     登记时算 sha256 指纹，核对时重算比对——改了任何一个字段都会被抓住。
  2. **给出可判定的预测形式**。只给"会涨"没法评分，必须给：
     点预测（中位数）、区间（P10–P90）、方向概率 P(涨)。
  3. **先声明样本量问题**。三天的对错**不构成证据**：单次命中概率本来就接近
     50%，一次结果无论对错都在噪声里。要判断有无预测能力，至少需要几十次
     独立预测，看命中率是否显著偏离 50%。这条必须写在登记记录里，
     否则三天后很容易被读成"准"或"不准"。

本模块不假装能预测
------------------
预测值来自**历史条件分布的中位数**，不是任何模型判断。以 2026-12-03 为例：
3 日条件均值 +0.12%、中位 +0.03%、P(涨) 51.0%、NW t=+0.77（不显著）。
所以预测值本质上就是"约等于不变"——这是诚实的，也是唯一有数据支持的。
如果硬要给一个"会涨 3%"的预测，那才是编的。
"""

from __future__ import annotations

import hashlib
import json
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from .diagnostics import newey_west_t

BENCH = Path("cache/index/sh000300_2000.parquet")
LEDGER = Path("sim/forecasts.jsonl")
CORE_FIELDS = ("as_of", "target_date", "horizon", "spot", "point", "lo", "hi", "prob_up")


def _fingerprint(rec: dict) -> str:
    """锁定核心字段的指纹。核对时重算，不一致=登记后被改过。"""
    core = {k: rec.get(k) for k in CORE_FIELDS}
    blob = json.dumps(core, ensure_ascii=False, sort_keys=True, default=str)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]


def _load_bench() -> tuple[pd.Series, pd.Series]:
    b = pd.read_parquet(BENCH, columns=["date", "close"]).set_index("date")["close"].sort_index()
    r = b.pct_change(fill_method=None).replace([np.inf, -np.inf], np.nan)
    r = r.where(r.abs() <= 0.45).dropna()
    return b, r


def _future_trading_days(after: pd.Timestamp, n: int) -> list[pd.Timestamp]:
    from ..data.calendar import _calendar
    cal = _calendar()
    fut = cal[cal > after]
    return list(fut[:n])


def make_forecast(horizon: int = 3) -> dict:
    """按历史条件分布生成一个预测。全部数字可复算，没有模型成分。"""
    b, r = _load_bench()
    vol = r.rolling(20).std() * np.sqrt(252)
    volp = vol.rank(pct=True)
    cur_vol = float(vol.iloc[-1])
    cur_pct = float(volp.iloc[-1])
    spot = float(b.iloc[-1])
    as_of = pd.Timestamp(b.index[-1])

    fwd = (1 + r).rolling(horizon).apply(np.prod, raw=True).shift(-horizon) - 1
    band_lo, band_hi = max(0.0, cur_pct - 0.10), min(1.0, cur_pct + 0.10)
    mask = (volp >= band_lo) & (volp <= band_hi)
    cond = fwd[mask].dropna()
    alls = fwd.dropna()
    if len(cond) < 20:
        raise RuntimeError(f"条件样本只有 {len(cond)} 个，不足以给分布")

    t_nw, _ = newey_west_t(cond, lag=max(1, horizon - 1))
    fut = _future_trading_days(as_of, horizon)
    if len(fut) < horizon:
        raise RuntimeError(f"交易日历只到 {fut[-1] if fut else 'N/A'}，不足以覆盖 {horizon} 日")

    rec = {
        "kind": "forecast",
        "as_of": str(as_of.date()),
        "target_date": str(fut[horizon - 1].date()),
        "horizon": horizon,
        "spot": round(spot, 2),
        # ---- 三个可判定的预测值 ----
        "point": round(spot * (1 + float(cond.median())), 2),
        "lo": round(spot * (1 + float(cond.quantile(0.10))), 2),
        "hi": round(spot * (1 + float(cond.quantile(0.90))), 2),
        "prob_up": round(float((cond > 0).mean()), 4),
        # ---- 依据 ----
        "basis": {
            "method": "历史条件分布中位数（vol 分位 ±10pp 内），非模型判断",
            "vol20": round(cur_vol, 4), "vol_pct_rank": round(cur_pct, 4),
            "vol_band": [round(band_lo, 4), round(band_hi, 4)],
            "cond_n": int(len(cond)),
            "cond_mean": round(float(cond.mean()), 6),
            "cond_median": round(float(cond.median()), 6),
            "cond_p10": round(float(cond.quantile(0.10)), 6),
            "cond_p90": round(float(cond.quantile(0.90)), 6),
            "t_nw": round(float(t_nw), 4),
            "significant": bool(np.isfinite(t_nw) and abs(t_nw) > 1.96),
            "uncond_n": int(len(alls)),
            "uncond_median": round(float(alls.median()), 6),
            "uncond_prob_up": round(float((alls > 0).mean()), 4),
        },
        "caveat": (
            f"三天的对错**不构成证据**。单次命中概率本就在 50% 附近；"
            f"要判断有无预测能力，至少需要几十次独立预测，看命中率是否显著偏离 50%。"
            f"本条预测的 NW t={t_nw:+.2f}，"
            f"{'显著' if abs(t_nw) > 1.96 else '不显著——即条件分布与无条件分布无可辨别差异'}。"
        ),
    }
    rec["fingerprint"] = _fingerprint(rec)
    return rec


def register(horizon: int = 3) -> dict:
    rec = make_forecast(horizon)
    LEDGER.parent.mkdir(parents=True, exist_ok=True)
    with LEDGER.open("a", encoding="utf-8") as f:
        f.write(json.dumps({**rec, "logged_at": pd.Timestamp.now().isoformat(timespec="seconds")},
                           ensure_ascii=False) + "\n")
    print(f"已登记预测（指纹 {rec['fingerprint']}）：")
    print(f"  {rec['as_of']} 收盘 {rec['spot']:.2f} → {rec['target_date']} 预测")
    print(f"  点预测 {rec['point']:.2f}（{(rec['point']/rec['spot']-1)*100:+.2f}%）")
    print(f"  区间 P10–P90：{rec['lo']:.2f} ~ {rec['hi']:.2f}"
          f"（{(rec['lo']/rec['spot']-1)*100:+.2f}% ~ {(rec['hi']/rec['spot']-1)*100:+.2f}%）")
    print(f"  P(涨) = {rec['prob_up']:.1%}（全样本 {rec['basis']['uncond_prob_up']:.1%}）")
    print(f"  NW t = {rec['basis']['t_nw']:+.2f}"
          f"（{'显著' if rec['basis']['significant'] else '不显著'}）")
    print(f"\n  ★ {rec['caveat']}")
    return rec


def verify_ready() -> None:
    """核对所有到期预测。"""
    if not LEDGER.exists():
        print("还没有登记过预测。先跑 --register")
        return
    b, _ = _load_bench()
    recs = [json.loads(l) for l in LEDGER.read_text(encoding="utf-8").splitlines() if l.strip()]
    done = 0
    for rec in recs:
        if rec.get("kind") != "forecast":
            continue
        fp = _fingerprint(rec)
        tampered = fp != rec.get("fingerprint")
        tgt = pd.Timestamp(rec["target_date"])
        if tgt not in b.index:
            print(f"  {rec['as_of']} → {rec['target_date']}：目标日不在行情里（未到或休市）")
            continue
        actual = float(b.loc[tgt])
        chg = actual / rec["spot"] - 1
        in_range = rec["lo"] <= actual <= rec["hi"]
        hit_dir = (chg > 0) == (rec["prob_up"] > 0.5)
        err = actual - rec["point"]
        done += 1
        print(f"\n  {rec['as_of']} → {rec['target_date']}"
              f"{'  ⚠️ 指纹不符（登记后被改过）' if tampered else ''}")
        print(f"    实际 {actual:.2f}（{chg:+.2%}）  预测点 {rec['point']:.2f}  误差 {err:+.2f}")
        print(f"    区间 [{rec['lo']:.2f}, {rec['hi']:.2f}]  "
              f"{'命中' if in_range else '**落在区间外**'}")
        print(f"    方向：预测 P(涨)={rec['prob_up']:.1%} → 实际"
              f"{'涨' if chg > 0 else '跌'}，{'一致' if hit_dir else '不一致'}")
    print(f"\n已核对 {done} 条 / 共 {len([r for r in recs if r.get('kind')=='forecast'])} 条")

    # 统计：命中率是否显著偏离 50%
    hits = []
    for rec in recs:
        tgt = pd.Timestamp(rec.get("target_date", "1900-01-01"))
        if tgt in b.index:
            chg = float(b.loc[tgt]) / rec["spot"] - 1
            hits.append(int((chg > 0) == (rec["prob_up"] > 0.5)))
    if len(hits) >= 5:
        p = np.mean(hits)
        print(f"\n方向命中率 {p:.1%}（{len(hits)} 次）")
        print(f"  ★ 要判断有无预测能力需要几十次以上；{len(hits)} 次的结果仍在噪声范围内。")
    elif hits:
        print(f"\n只有 {len(hits)} 次可核对——**远不足以判断预测能力**。"
              f"单次命中概率本就接近 50%。")


def selftest() -> None:
    """4 道门。"""
    checks = 0

    # G1 预测三要素必须齐全且自洽
    rec = make_forecast(3)
    for k in CORE_FIELDS:
        assert k in rec, f"G1 失败：缺字段 {k}"
    assert rec["lo"] <= rec["point"] <= rec["hi"], \
        f"G1 失败：区间 [{rec['lo']}, {rec['hi']}] 没包住点预测 {rec['point']}"
    assert 0.0 <= rec["prob_up"] <= 1.0, f"G1 失败：概率 {rec['prob_up']} 越界"
    print(f"  G1 三要素：点 {rec['point']:.2f} ∈ [{rec['lo']:.2f}, {rec['hi']:.2f}]，"
          f"P(涨)={rec['prob_up']:.1%}  PASS")
    checks += 1

    # G2 指纹必须能抓住篡改
    fp0 = rec["fingerprint"]
    rec2 = dict(rec); rec2["point"] = rec["point"] * 1.05
    assert _fingerprint(rec2) != fp0, "G2 失败：改了 point 指纹却没变"
    rec3 = dict(rec); rec3["prob_up"] = 0.99
    assert _fingerprint(rec3) != fp0, "G2 失败：改了 prob_up 指纹却没变"
    print("  G2 指纹：改 point / 改 prob_up 都被抓出  PASS")
    checks += 1

    # G3 目标日必须是交易日，且严格晚于当前
    tgt = pd.Timestamp(rec["target_date"])
    from ..data.calendar import is_trading_day
    assert is_trading_day(tgt), f"G3 失败：目标日 {tgt.date()} 不是交易日"
    assert tgt > pd.Timestamp(rec["as_of"]), "G3 失败：目标日不晚于当前日"
    print(f"  G3 目标日：{rec['as_of']} → {rec['target_date']}（交易日、严格在后）  PASS")
    checks += 1

    # G4 诚实性：t 不显著时必须能看出来
    assert "significant" in rec["basis"], "G4 失败：缺 significant 标记"
    assert "不构成证据" in rec["caveat"] or "不显著" in rec["caveat"], \
        "G4 失败：caveat 里没有样本量警告"
    print(f"  G4 诚实性：NW t={rec['basis']['t_nw']:+.2f}，"
          f"significant={rec['basis']['significant']}，caveat 含警告  PASS")
    checks += 1

    print(f"selftest {checks}/{checks} 通过：三要素/指纹/目标日/诚实性\n")


if __name__ == "__main__":
    import sys
    a = sys.argv[1:]
    if "--selftest" in a:
        selftest()
    elif "--register" in a:
        h = 3
        for x in a:
            if x.startswith("--horizon="):
                h = int(x.split("=")[1])
        register(h)
    elif "--verify" in a:
        verify_ready()
    else:
        verify_ready()