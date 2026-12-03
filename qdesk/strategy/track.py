"""实盘跟踪：把每日清单变成一条可审计的"计划 vs 实际"记录。

为什么必须有这个模块
--------------------
回测能回答"这个信号在历史上有没有用"，**不能**回答"照这份清单做，真实会发生什么"。
两者之间的差距有确定的来源，而且每一条都能测量：

  1. **执行价差**：清单按 T 日收盘算权重，实际在 T+1 开盘成交。开盘跳空是纯损失。
  2. **不可成交**：涨停买不进、停牌不能动。回测里有掩码，实盘里是"这只票我没买到"。
  3. **跟踪误差**：权重漂移（涨了的票占比变大）与调仓节奏（20 日一次）之间的差。
  4. **成本实现**：回测用 20bp 单边估算，实盘是佣金+印花+滑点的真实加总。

不做这层跟踪，系统就只是"一个能跑回测的脚本"，不是"可实盘执行的系统"。

设计要点
--------
· **只追加，不改写**。`sim/track.jsonl` 每行一条记录，永不清空、永不覆盖。
  改写历史记录等于把"事后知道结果"注入到"当时怎么想"的记录里。
· **三种状态分开存**：`planned`（清单产出）、`executed`（人工确认成交）、
  `marked`（按市价重估）。缺哪个就明确标缺，不许用相邻状态的值顶替。
· **基准同框**：每条记录同时存当时的沪深300 点位，否则事后无法判断"跑输"
  是因为选股差还是因为大盘跌。
· **未执行也必须记**。跳过调仓是一次决策，不记录就变成了"从未计划过"。

用法
----
    python3 -m qdesk.strategy.track --plan out/plan_latest.json      # 登记计划
    python3 -m qdesk.strategy.track --executed '{"600000":0.045,...}' # 登记成交
    python3 -m qdesk.strategy.track --report                          # 出跟踪报告
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

TRACK = Path("sim/track.jsonl")
BENCH = Path("cache/index/sh000300_2000.parquet")
LONG = Path("cache/panel_all.parquet")


def _append(rec: dict) -> None:
    """追加一条记录。只追加，不改写。"""
    TRACK.parent.mkdir(parents=True, exist_ok=True)
    # ★ 默认用当前时间，但**允许显式传入** logged_at 覆盖。
    #   第一版无条件覆盖，导致自检里三条记录的 logged_at 全变成同一秒，
    #   配对逻辑拿不到时间序 → 全部判"未执行"。
    #   真实使用时补记历史（比如昨天忘了记）也需要能指定时间。
    rec = {**rec, "logged_at": rec.get("logged_at")
           or pd.Timestamp.now().isoformat(timespec="seconds")}
    with TRACK.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def load_records() -> pd.DataFrame:
    if not TRACK.exists():
        return pd.DataFrame()
    rows = [json.loads(l) for l in TRACK.read_text(encoding="utf-8").splitlines() if l.strip()]
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows)
    for c in ("as_of", "earliest_exec"):
        if c in df:
            df[c] = pd.to_datetime(df[c].astype(str).str[:10], errors="coerce")
    return df.sort_values("logged_at").reset_index(drop=True)


def _bench_close() -> pd.Series | None:
    if not BENCH.exists():
        return None
    b = pd.read_parquet(BENCH, columns=["date", "close"])
    return b.set_index("date")["close"].sort_index()


def log_plan(plan_path: str = "out/plan_latest.json") -> dict:
    """登记一份清单。同时冻结当时的基准点位——事后无法补记。"""
    p = json.loads(Path(plan_path).read_text(encoding="utf-8"))
    b = _bench_close()
    as_of = pd.Timestamp(str(p["as_of"]))
    bench_now = None
    if b is not None and len(b):
        upto = b[b.index <= as_of]
        if len(upto):
            bench_now = float(upto.iloc[-1])
    rec = {
        "kind": "planned",
        "as_of": str(as_of.date()),
        "earliest_exec": str(p.get("earliest_exec", ""))[:10],
        "nav_total": float(p.get("nav_total", 0.0)),
        "target_weights": {k: round(float(v), 6) for k, v in p.get("target_weights", {}).items()},
        "n_orders": len(p.get("orders", [])),
        "buy_amount": float(sum(o["amount"] for o in p.get("orders", [])
                               if o.get("side") == "BUY")),
        "sell_amount": float(sum(o["amount"] for o in p.get("orders", [])
                                if o.get("side") == "SELL")),
        "bench_close": bench_now,
        "source": plan_path,
    }
    _append(rec)
    print(f"已登记计划：{rec['as_of']}  {len(rec['target_weights'])} 只目标持仓，"
          f"买 {rec['buy_amount']:,.0f} / 卖 {rec['sell_amount']:,.0f}，"
          f"基准 {bench_now}")
    return rec


def log_executed(weights_json: str, as_of: str | None = None,
                 note: str = "") -> dict:
    """登记**实际成交后**的持仓权重。

    ★ 必须登记实际值，不许把计划值抄一遍。两者之间的差就是执行损耗，
      抄一遍等于宣称"我的执行完美"，那是自欺。
    """
    w = json.loads(weights_json)
    w = {str(k): round(float(v), 6) for k, v in w.items()}
    tot = sum(w.values())
    if tot > 1.0001:
        raise ValueError(f"权重合计 {tot:.4f} > 1，杠杆不被允许")
    rec = {
        "kind": "executed",
        "as_of": as_of or str(pd.Timestamp.today().date()),
        "weights": w,
        "n_holdings": len([v for v in w.values() if v > 1e-9]),
        "cash_weight": round(1.0 - tot, 6),
        "note": note,
    }
    _append(rec)
    print(f"已登记成交：{rec['as_of']}  {rec['n_holdings']} 只，"
          f"现金 {rec['cash_weight']:.1%}")
    return rec


def log_skip(as_of: str, reason: str) -> dict:
    """登记"本次跳过调仓"。

    ★ 跳过也是一次决策。不记录就变成"从未计划过"，跟踪记录会凭空少一期，
      事后看像是"系统那天没跑"而不是"我决定不动"。
    """
    rec = {"kind": "skipped", "as_of": as_of, "reason": reason}
    _append(rec)
    print(f"已登记跳过：{as_of}  原因：{reason}")
    return rec


def realized(records: pd.DataFrame) -> pd.DataFrame:
    """把 planned → executed 配对，算执行损耗。

    配对规则：按时间顺序，每条 planned 找**它之后最近的一条** executed。
    找不到的 planned 标为 `unexecuted`（明确标缺，不猜）。
    """
    if records.empty:
        return pd.DataFrame()
    plans = records[records["kind"] == "planned"]
    execs = records[records["kind"] == "executed"]
    if plans.empty:
        return pd.DataFrame()

    # ★ logged_at 是 ISO 字符串，但同一天的 "09:35" 与 "15:00" 字符串比较是对的，
    #   跨时区或带毫秒时会错。先转成 Timestamp 再比。
    #   第一版直接用字符串比，结果 09:35 的 executed 配不上 15:00 的 planned，
    #   跟踪报告会显示"全部未执行"——一个会让整层跟踪失效的静默错误。
    if not execs.empty:
        ex = execs.copy()
        ex["_t"] = pd.to_datetime(ex["logged_at"], errors="coerce")
        ex = ex.sort_values("_t")
    else:
        ex = execs

    out = []
    for _, p in plans.iterrows():
        p_t = pd.to_datetime(p["logged_at"], errors="coerce")
        if len(ex):
            later = ex[ex["_t"] > p_t]
        else:
            later = ex
        e = later.iloc[0] if len(later) else None
        tgt = p["target_weights"] if isinstance(p["target_weights"], dict) else {}
        rec = {
            "plan_as_of": p["as_of"],
            "plan_n": len(tgt),
            "plan_bench": p.get("bench_close"),
            "exec_as_of": e["as_of"] if e is not None else None,
            "exec_n": e["n_holdings"] if e is not None else None,
            "status": "executed" if e is not None else "unexecuted",
        }
        if e is not None and tgt:
            w = e["weights"] if isinstance(e["weights"], dict) else {}
            common = set(tgt) & set(w)
            rec["overlap"] = len(common) / max(1, len(tgt))
            # 执行损耗：权重向量的 L1 距离的一半（即需要再平衡的比例）
            keys = set(tgt) | set(w)
            rec["tracking_l1"] = 0.5 * sum(
                abs(float(tgt.get(k, 0.0)) - float(w.get(k, 0.0))) for k in keys)
        out.append(rec)
    return pd.DataFrame(out)


def report() -> dict:
    r = load_records()
    if r.empty:
        print("还没有任何跟踪记录。先跑 --plan 登记一份清单。")
        return {}
    print(f"跟踪记录 {len(r)} 条：")
    for k, n in r["kind"].value_counts().items():
        print(f"  {k:<10} {n} 条")

    rp = realized(r)
    out = {"n_records": int(len(r)), "by_kind": r["kind"].value_counts().to_dict()}
    if not rp.empty:
        n_exec = int((rp["status"] == "executed").sum())
        out["n_plans"] = int(len(rp))
        out["n_executed"] = n_exec
        out["n_unexecuted"] = int(len(rp) - n_exec)
        if n_exec:
            out["mean_overlap"] = float(rp["overlap"].dropna().mean())
            out["mean_tracking_l1"] = float(rp["tracking_l1"].dropna().mean())
        print(f"\n计划 {len(rp)} 期，已执行 {n_exec} 期，未执行 {len(rp)-n_exec} 期")
        if n_exec:
            print(f"  选票重合度均值 {out['mean_overlap']:.1%}")
            print(f"  权重偏离（L1/2）均值 {out['mean_tracking_l1']:.2%}"
                  f" —— 这就是执行损耗的直接度量")
        if len(rp) - n_exec:
            print(f"  ★ {len(rp)-n_exec} 期未执行。未执行不是缺失，是决策——"
                  f"用 --skip 记录原因，否则跟踪会凭空少一期。")
    return out


def selftest() -> None:
    """5 道门：只追加 / 配对正确 / 未执行可见 / 权重校验 / 基准冻结。"""
    import tempfile

    global TRACK
    checks = 0
    old = TRACK
    tmp = Path(tempfile.mkdtemp()) / "track.jsonl"
    TRACK = tmp
    try:
        # G1 只追加：写两次，行数必须累加而不是覆盖
        _append({"kind": "planned", "as_of": "2026-01-05", "target_weights": {"A": 0.5},
                 "logged_at": "2026-01-05T15:00:00", "bench_close": 4000.0})
        n1 = len(tmp.read_text(encoding="utf-8").strip().splitlines())
        _append({"kind": "planned", "as_of": "2026-01-06", "target_weights": {"A": 0.5},
                 "logged_at": "2026-01-06T15:00:00", "bench_close": 4010.0})
        n2 = len(tmp.read_text(encoding="utf-8").strip().splitlines())
        assert n2 == n1 + 1 == 2, f"G1 失败：追加后行数 {n2}，应 2"
        checks += 1
        print("  G1 只追加：两次写入累计 2 行，未覆盖        PASS")

        # G2 配对：planned → 其后最近的 executed
        _append({"kind": "executed", "as_of": "2026-01-06", "weights": {"A": 0.48},
                 "n_holdings": 1, "cash_weight": 0.52, "note": "",
                 "logged_at": "2026-01-06T09:35:00"})
        recs = load_records()
        rp = realized(recs)
        assert len(rp) == 2, f"G2 失败：应配对出 2 期，得到 {len(rp)}"
        # 第一条 planned 被 09:35 的 executed 配对（时间在其后）
        assert rp.iloc[0]["status"] == "executed", "G2 失败：第一条计划未配对到执行"
        assert abs(rp.iloc[0]["overlap"] - 1.0) < 1e-9, "G2 失败：选票重合度算错"
        # A 的目标 0.5、实际 0.48 → L1/2 = 0.01
        assert abs(rp.iloc[0]["tracking_l1"] - 0.01) < 1e-9, \
            f"G2 失败：跟踪偏离 {rp.iloc[0]['tracking_l1']}，应 0.01"
        checks += 1
        print(f"  G2 配对：重合度 {rp.iloc[0]['overlap']:.0%}、"
              f"偏离 {rp.iloc[0]['tracking_l1']:.2%}  PASS")

        # G3 未执行必须可见，不许静默消失
        assert rp.iloc[1]["status"] == "unexecuted", \
            "G3 失败：第二期计划之后没有 executed，却未标 unexecuted"
        assert pd.isna(rp.iloc[1]["overlap"]), "G3 失败：未执行却算了重合度"
        checks += 1
        print("  G3 未执行可见：第 2 期标 unexecuted 且不算重合度  PASS")

        # G4 权重合计 > 1 必须报错（不许加杠杆）
        try:
            log_executed('{"A": 0.7, "B": 0.5}')
        except ValueError as exc:
            assert "杠杆" in str(exc), f"G4 失败：报错信息不明确：{exc}"
            print("  G4 权重校验：合计 1.2 > 1 被拒                PASS")
        else:
            raise AssertionError("G4 失败：权重合计 1.2 竟然通过")
        checks += 1

        # G5 基准必须冻结在登记时刻，不能事后回填
        r0 = load_records().iloc[0]
        assert float(r0["bench_close"]) == 4000.0, \
            f"G5 失败：基准点位 {r0['bench_close']}，应冻结为 4000.0"
        checks += 1
        print("  G5 基准冻结：登记时的 4000.0 被保留，不回填  PASS")
    finally:
        TRACK = old

    print(f"selftest {checks}/{checks} 通过：跟踪只追加、未执行不静默、不加杠杆\n")


if __name__ == "__main__":
    import sys

    a = sys.argv[1:]
    if "--selftest" in a:
        selftest()
    elif "--plan" in a:
        i = a.index("--plan")
        log_plan(a[i + 1] if len(a) > i + 1 else "out/plan_latest.json")
    elif "--executed" in a:
        i = a.index("--executed")
        log_executed(a[i + 1])
    elif "--skip" in a:
        i = a.index("--skip")
        log_skip(a[i + 1], a[i + 2] if len(a) > i + 2 else "")
    elif "--report" in a:
        report()
    else:
        selftest()
        print("用法: --plan <json> | --executed '<json>' | --skip <date> <reason> | --report")