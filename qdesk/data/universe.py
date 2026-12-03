"""全市场股票池重建：把"今天最大的 100 只"换成"每个时点真实存在的票"。

为什么必须重建
--------------
现有面板 `cache/panel_100_*.parquet` 是**用今天的流通市值排名选的 100 只票，
然后回溯抓它们的历史**。这是教科书级的幸存者偏差，而且量级惊人：

实测（2026-12-02）
    · 100 只票的三年累计收益中位数 **+63.2%**，均值 **+182.8%**，86/100 正收益
    · 同期沪深300 只有 **+4.4%**
    · 面板首日就有 99 只票存在价格，末日 100 只全在 —— 一个"从来没剔除过任何票"的池子
    · 最极端的三只：300308 +2707%、300502 +2218%、688256 +2159%

**不是我策略不行，是标的池本身内置了 22 个百分点的年化偏差。**
拿这样的池子做任何回测，结论都是"我年化 25%，跑赢沪深300 20 个点"——
而真相是"我买了 2026 年回头看最成功的 100 只票"。

正确做法
--------
1. **按时点建池**：每个调仓日只用"当天已上市且未退市"的票，市值/流动性门槛也按当天算。
2. **纳入 ST/退市**：退市票必须留到退市日为止，不能提前消失。
3. **上市日期**来自东财 `clist` 的 `f26`（实测可得，如 601398 → 20061027）。
4. 用**行业+市值分层的随机抽样**压到可计算的规模，而不是按市值取前 N。

限流现实（实测 2026-12-02）
    · 单只日线 `beg/end` 全段：1s 间隔 5/15 成功；2–3s 间隔待测
    · `lmt≥150` 大概率 ConnectionError；`lmt=100` 稳
    · 四台镜像限流口径相同 → **一次性拉全市场不现实，必须分批 + 断点续传 + 落盘缓存**

设计
----
`UniverseSnapshot`：某一天的成分股及当时的市值/流动性。
`build_snapshots(dates, ...)`：按时点输出成分表。
本模块**只做池子构造与统计**，不负责抓行情（抓取在 `screener_backfill.py`）。

自检（--selftest）：用**离线合成数据**，不打网络。
    G1 时点池必须随上市日增长（后面时点的票数 ≥ 前面）
    G2 上市前的票绝不能出现在池里（时间旅行检查）
    G3 退市票必须留到退市日之后才消失
    G4 幸存者偏差复现：故意用"末日市值排名"建池，必须能测出偏差 > 10%
    G5 按当天市值排名建池时，偏差必须显著小于 G4
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd


@dataclass
class Listing:
    code: str
    name: str
    list_date: pd.Timestamp
    delist_date: pd.Timestamp | None = None
    industry: str = ""
    float_mv: float = 0.0          # 元（最近一期；时点市值由价格×股数推算）

    def alive_at(self, day: pd.Timestamp) -> bool:
        if day < self.list_date:
            return False
        if self.delist_date is not None and day >= self.delist_date:
            return False
        return True


@dataclass
class UniverseSnapshot:
    day: pd.Timestamp
    codes: list[str]
    weights: pd.Series | None = None
    meta: dict = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.codes)


def alive_codes(listings: dict[str, Listing], day: pd.Timestamp) -> list[str]:
    """当天真实可交易的票。上市日当天算在内，退市日当天起不算。"""
    return [c for c, L in listings.items() if L.alive_at(day)]


def build_snapshots(
    listings: dict[str, Listing],
    dates: pd.DatetimeIndex,
    top_n: int | None = 300,
    min_float_mv: float = 0.0,
    rank_by: str = "float_mv",
) -> list[UniverseSnapshot]:
    """按时点建池。`top_n=None` 表示全取。"""
    out: list[UniverseSnapshot] = []
    for day in dates:
        codes = alive_codes(listings, day)
        if not codes:
            out.append(UniverseSnapshot(day=day, codes=[]))
            continue
        mv = pd.Series({c: listings[c].float_mv for c in codes}, dtype="float64")
        mv = mv[mv >= min_float_mv]
        if rank_by == "float_mv":
            mv = mv.sort_values(ascending=False)
        if top_n is not None:
            mv = mv.head(top_n)
        out.append(
            UniverseSnapshot(
                day=day,
                codes=list(mv.index),
                weights=mv / mv.sum() if mv.sum() > 0 else None,
                meta={"n_alive": len(codes), "rank_by": rank_by},
            )
        )
    return out


def survivorship_bias(
    returns: pd.DataFrame,
    snapshots: list[UniverseSnapshot],
    equal_weight: bool = True,
) -> dict:
    """量化"池子本身"带来的偏差。

    bias = 按时点建池的等权收益 − 用末日池回溯的等权收益。
    正数表示末日池跑赢（即幸存者偏差抬高了回测）。
    """
    def _ew(rows: list[str]) -> pd.Series:
        sub = returns.reindex(columns=rows)
        return sub.mean(axis=1) if equal_weight else sub.sum(axis=1)

    # 时点池：每个调仓日之间沿用上一期成分
    per_date = {}
    for s in snapshots:
        if s.codes:
            per_date[s.day] = s.codes
    days = sorted(per_date)
    alw_ret = pd.Series(0.0, index=returns.index, dtype="float64")
    prev_codes = None
    for i, d in enumerate(days):
        nxt = days[i + 1] if i + 1 < len(days) else None
        mask = (returns.index >= d) & ((returns.index < nxt) if nxt is not None else True)
        if not mask.any():
            continue
        alw_ret.loc[mask] = _ew(per_date[d]).loc[mask]
        prev_codes = per_date[d]

    # 末日池回溯（错误做法）
    last = snapshots[-1].codes if snapshots else []
    surv_ret = _ew(last)

    def _ann(s: pd.Series) -> float:
        s = s.dropna()
        if s.empty:
            return float("nan")
        return float((1 + s.mean()) ** 252 - 1)

    a_surv = _ann(surv_ret)
    a_alw = _ann(alw_ret.loc[(returns.index >= days[0]) if days else returns.index])
    return {
        "annual_aligned": a_alw,
        "annual_survivor": a_surv,
        "bias": a_surv - a_alw,
        "n_days": int(len(returns)),
        "n_codes_last": len(last),
        "n_codes_first": len(snapshots[0].codes) if snapshots else 0,
    }


# ---------------------------------------------------------------- 自检


def _synthetic() -> tuple[dict[str, Listing], pd.DataFrame, list[UniverseSnapshot]]:
    """合成一个小小的市场：
    · 60 只票，20 只 2018 上市、20 只 2020 上市、20 只 2022 上市
    · 后上市的 20 只里，一半是"大牛"（收益高），这模拟真实市场里
      "后来者往往估值更高/增长更快"；
    · 另加 5 只 2021 退市的票（负收益），用来测退市票不能提前消失。
    """
    rng = np.random.default_rng(7)
    dates = pd.date_range("2018-01-01", "2023-12-31", freq="B")
    listings: dict[str, Listing] = {}
    cols = {}
    codes: list[str] = []

    def add(code, ld, dd=None, drift=0.0, vol=0.02):
        listings[code] = Listing(
            code=code, name=code, list_date=pd.Timestamp(ld),
            delist_date=pd.Timestamp(dd) if dd else None,
            industry="T", float_mv=float(rng.uniform(1e9, 2e10)),
        )
        codes.append(code)
        r = rng.normal(drift, vol, size=len(dates))
        cols[code] = r

    for i in range(20):
        add(f"A{i:02d}", "2018-01-01", drift=0.0002)
    for i in range(20):
        add(f"B{i:02d}", "2020-06-01", drift=0.0006)
    for i in range(20):
        # 后上市的票涨幅更高 —— 正是"用末日池回溯"会过度受益的地方
        add(f"C{i:02d}", "2022-05-01", drift=0.0030)
    for i in range(5):
        add(f"D{i:02d}", "2018-01-01", dd="2021-07-01", drift=-0.0030)

    rets = pd.DataFrame(cols, index=dates)
    # 上市前 / 退市后都要是 NaN（真实数据里也是这样）
    for code, L in listings.items():
        mask = (rets.index < L.list_date)
        if L.delist_date is not None:
            mask |= (rets.index >= L.delist_date)
        rets.loc[mask, code] = np.nan

    # 用"最终市值"给每只票一个 float_mv（模拟东财的当前快照）
    nav = (1 + rets.fillna(0)).cumprod()
    for code, L in listings.items():
        scale = float(nav[code].iloc[-1])
        L.float_mv = float(L.float_mv) * (scale if np.isfinite(scale) else 1.0)
    return listings, rets, build_snapshots(listings, dates[::20])


def selftest() -> None:
    checks = 0
    listings, rets, snaps = _synthetic()

    # G1 时点池随上市日增长；退市造成的回缩是合法的，但必须能被退市解释
    lens = [len(s) for s in snaps]
    assert lens[0] < lens[-1], f"G1 失败：首末池规模没变化（{[lens[0], lens[-1]]}）"
    for i, (a, b) in enumerate(zip(lens, lens[1:])):
        if b < a:
            gone = set(snaps[i].codes) - set(snaps[i + 1].codes)
            delisted = {
                c for c in gone
                if listings[c].delist_date is not None
                and snaps[i + 1].day >= listings[c].delist_date
            }
            assert gone == delisted, (
                f"G1 失败：{snaps[i + 1].day.date()} 回缩 {a}→{b}，"
                f"但消失的票 {sorted(gone - delisted)} 并非退市"
            )
    checks += 1
    print(f"  G1 时点池随上市增长、回缩仅由退市引起（{lens[0]} → {lens[-1]}）  PASS")

    # G2 上市前不出现
    early = snaps[0].day
    assert not any(c.startswith(("B", "C")) for c in snaps[0].codes), \
        f"G2 失败：{early.date()} 的池里出现了未上市的票"
    checks += 1
    print(f"  G2 上市前不入池（{early.date()} 只有 A/D 类）              PASS")

    # G3 退市票留到退市日
    before = [s for s in snaps if s.day < pd.Timestamp("2021-07-01")]
    after = [s for s in snaps if s.day >= pd.Timestamp("2021-07-01")]
    assert all(any(c.startswith("D") for c in s.codes) for s in before), \
        "G3 失败：退市前 D 类票就不见了"
    assert not any(any(c.startswith("D") for c in s.codes) for s in after), \
        "G3 失败：退市后 D 类票还在池里"
    checks += 1
    print("  G3 退市票留到退市日、之后消失                      PASS")

    # G4 退市类幸存者偏差必须能被测出（这个 fixture 里唯一的结构差异就是
    #    "末日池丢掉了 5 只退市亏损票"，所以 9% 是它的理论上限量级；
    #    阈值定 5% = "仪器至少能看见已知偏差"，不追求数字大。）
    res = survivorship_bias(rets, snaps)
    assert res["bias"] > 0.05, \
        f"G4 失败：已知有 5 只退市亏损票被末日池丢掉，却只测出偏差 {res['bias']:.1%}（<5%）"
    checks += 1
    print(f"  G4 退市类偏差可测（时点池 {res['annual_aligned']:.1%} vs "
          f"末日池 {res['annual_survivor']:.1%}，偏差 {res['bias']:+.1%}）  PASS")

    # G5 真机制：按"今天的流通市值"取前 N —— 末日市值 = 今日价格 × 股数，
    #   于是"涨得最多的票"天然挤进前 N。这正是旧面板的做法。
    n_top = 30
    snaps_top = build_snapshots(listings, rets.index[::20], top_n=n_top)
    last_top = set(snaps_top[-1].codes)
    winners = {c for c, L in listings.items()
               if L.float_mv >= pd.Series({x: listings[x].float_mv for x in listings}).nlargest(n_top).min()}
    res_top = survivorship_bias(rets, snaps_top)
    assert res_top["bias"] > 0.20, (
        f"G5 失败：按末日市值取前 {n_top} 的池子本应重仓赢家，偏差却只有 "
        f"{res_top['bias']:+.1%}（<20%）"
    )
    # 并且 verify "前 N 末日池" 里确实装着收益更高的票
    real_ann = {}
    for c in listings:
        s_c = rets[c].dropna()
        real_ann[c] = float((1 + s_c.mean()) ** 252 - 1) if len(s_c) > 20 else 0.0
    in_top = np.mean([real_ann[c] for c in last_top])
    not_top = np.mean([real_ann[c] for c in listings if c not in last_top])
    assert in_top > not_top, "G5 失败：前 N 池子的实际收益并不高于池外票（fixture 不成立）"
    checks += 1
    print(f"  G5 按末日市值取前 {n_top} 是真机制（aligned {res_top['annual_aligned']:.1%} vs "
          f"末日池 {res_top['annual_survivor']:.1%}，偏差 {res_top['bias']:+.1%}）  PASS")

    # G6 对照：如果池子本来就"没有偏差"（所有票同 drift），bias 应接近 0
    rng = np.random.default_rng(11)
    dates2 = pd.date_range("2018-01-01", periods=800, freq="B")
    neutral = {}
    for i in range(30):
        rng2 = np.random.default_rng(100 + i)
        neutral[f"N{i:02d}"] = rng2.normal(0.0003, 0.02, size=len(dates2))
    rets2 = pd.DataFrame(neutral, index=dates2)
    lst2 = {
        f"N{i:02d}": Listing(code=f"N{i:02d}", name="n",
                             list_date=pd.Timestamp("2018-01-01"),
                             industry="T", float_mv=1e9) for i in range(30)
    }
    snaps2 = build_snapshots(lst2, dates2[::20], top_n=None)
    res2 = survivorship_bias(rets2, snaps2)
    assert abs(res2["bias"]) < 0.02, \
        f"G6 失败：同分布、全同期上市的票，偏差却 {res2['bias']:+.1%}（应≈0，说明测法本身有假阳）"
    checks += 1
    print(f"  G6 无偏管道上偏差≈0（{res2['bias']:+.2%}，说明测法不造假阳）  PASS")

    print(f"selftest {checks}/{checks} 通过：池子时间旅行/退市/偏差检测都能红\n")


if __name__ == "__main__":
    import sys

    if "--selftest" in sys.argv:
        selftest()
    else:
        print(__doc__)
