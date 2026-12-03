"""成本敏感性：S4_turn 的收益对滑点有多敏感，执行方式能救回多少。

为什么值得单独做
----------------
S4_turn 的换手是 1.3%/日、成本 0.5%/年，而年化只有 6.9%——成本占了收益的 7%。
成本结构里：

    佣金 2.5bp（双边，券商可谈到 1.5bp 甚至 1bp）
    滑点 5.0bp（**占单边成本的 50%，是最可能被压下来的一块**）
    印花税 5.0bp（只在卖出收，法定，无法改变）

所以「降成本」这件事有确定的物理上限：印花税动不了，佣金能砍一半，
滑点取决于下单方式（市价单 → 限价单/分批/VWAP）。

判据（先声明）
--------------
对每个滑点档位重跑同一个因子、同一份面板，看年化变化。
**只报告实测，不假设"限价单能省多少"**——省多少取决于具体的单簿结构，
本模块只回答"每省 1bp 滑点值多少年化"这个边际价格。

★ 这不是新试验：因子、池、参数全部不变，只改成本假设。
  但它确实改变结论的可执行性，所以结果要单独记，不并入 n_trials。
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from ..backtest import engine as bt
from ..config import CONFIG
from ..data.store import MarketPanel
from ..factors import engine as fe
from . import panel_io
from .run_all_market import apply_pool_to_panel, liquid_pool
from .split_test import stats

OUT = Path("out/cost_sensitivity.json")
LONG = Path("cache/panel_all.parquet")
REG = Path("signals/registry.jsonl")
KEY = "S4_turn"


def main() -> None:
    reg = {json.loads(l)["key"]: json.loads(l)
           for l in REG.read_text(encoding="utf-8").splitlines() if l.strip()}
    s = reg[KEY]

    long = pd.read_parquet(LONG)
    long = long[long["date"] >= "2019-01-01"]
    panel = MarketPanel(long, CONFIG.data)
    wide = panel_io.wide_dict(panel, allow_missing=True)
    mask = liquid_pool(wide, threshold=5e7, lookback=60)
    del wide
    panel = apply_pool_to_panel(panel, mask)
    print(f"池：每日均值 {mask.sum(axis=1).mean():.0f} 只 × {len(panel.dates)} 日", flush=True)

    fr = fe.compute(s["expression"], panel, standardize=True)
    z = fr.values * s["sign"]
    del fr

    base = CONFIG.backtest
    out: dict = {
        "signal": KEY,
        "base_cost_bp": {"commission": base.commission_bp,
                         "slippage": base.slippage_bp,
                         "stamp": base.stamp_bp},
        "scenarios": {},
    }

    # 场景：(名称, 佣金bp, 滑点bp, 印花bp)
    scenarios = [
        ("现设定 2.5/5.0/5.0", 2.5, 5.0, 5.0),
        ("佣金谈到 1.5bp", 1.5, 5.0, 5.0),
        ("佣金 1.0bp（机构档）", 1.0, 5.0, 5.0),
        ("限价单滑点减半 2.5bp", 2.5, 2.5, 5.0),
        ("限价单滑点 1.0bp", 2.5, 1.0, 5.0),
        ("佣金1.5 + 滑点2.5", 1.5, 2.5, 5.0),
        ("佣金1.0 + 滑点1.0（理想执行）", 1.0, 1.0, 5.0),
        ("零成本（上界，不可实现）", 0.0, 0.0, 0.0),
    ]

    print(f"\n{'场景':<28}{'单边bp':>8}{'年化':>9}{'夏普':>7}{'回撤':>9}{'成本拖累':>10}")
    print("-" * 74)
    for name, comm, slip, stamp in scenarios:
        cfg = bt.BacktestConfig(**{f: getattr(base, f) for f in base.__dataclass_fields__})
        cfg.rebalance_days = s["rebalance_days"]
        cfg.commission_bp = comm
        cfg.slippage_bp = slip
        cfg.stamp_bp = stamp
        res = bt.run(pd.DataFrame(z), panel, cfg, selection_sign=1, lag=1,
                     benchmark="equal_weight")
        st = stats(res.daily_ret)
        drag = float(res.metrics.get("cost_drag_annual", np.nan))
        one_way = comm + slip + stamp * 0.5
        out["scenarios"][name] = {
            "commission_bp": comm, "slippage_bp": slip, "stamp_bp": stamp,
            "one_way_bp": one_way,
            "annual": st.get("annual"), "sharpe": st.get("sharpe"),
            "max_dd": st.get("max_dd"),
            "cost_drag_annual": drag,
            "turnover": float(np.nanmean(res.turnover.to_numpy())),
        }
        print(f"{name:<28}{one_way:>8.2f}{st.get('annual', float('nan')):>8.1%}"
              f"{st.get('sharpe', float('nan')):>7.2f}"
              f"{st.get('max_dd', float('nan')):>8.1%}{drag:>9.2%}")

    # 边际价格：每省 1bp 单边成本值多少年化
    sc = out["scenarios"]
    base_row = sc["现设定 2.5/5.0/5.0"]
    ideal = sc["零成本（上界，不可实现）"]
    span_bp = base_row["one_way_bp"] - ideal["one_way_bp"]
    span_ann = ideal["annual"] - base_row["annual"]
    per_bp = span_ann / span_bp if span_bp else float("nan")
    out["annual_per_bp"] = float(per_bp)
    print(f"\n边际价格：单边成本每降 1bp → 年化 +{per_bp*100:.3f} 个百分点"
          f"（从 {base_row['one_way_bp']:.1f}bp 到 0bp，年化从 "
          f"{base_row['annual']:.1%} 升到 {ideal['annual']:.1%}）")

    # 可实现的现实档位
    real = sc["佣金1.5 + 滑点2.5"]
    gain = real["annual"] - base_row["annual"]
    out["realistic_gain"] = float(gain)
    print(f"现实可执行档位（佣金 1.5 + 滑点 2.5）：单边 "
          f"{real['one_way_bp']:.1f}bp，年化 {real['annual']:.1%}"
          f"（+{gain*100:.2f}pp，相对提升 {gain/base_row['annual']:.1%}）")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n→ {OUT}")
    print("\n注：印花税 5bp 只在卖出收，法定，无法改变；它是成本的硬底。")


if __name__ == "__main__":
    main()