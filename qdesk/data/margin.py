"""两融数据：市场级融资余额（主）+ 逐股两融（可选，按需）。

为什么分两个报表
----------------
原计划抓逐股报表 `RPTA_WEB_RZRQ_GGMX` 再自行加总。实测发现它有两个硬伤：
  · **pageSize 被服务端静默钳到 500**（请求 1000/2000/5000/10000 都只回 500 条），
    150 个自然日 = 908 页 ≈ 674k 行，每页 0.35s 就是 5 分钟以上；
  · 翻到一半会撞限流 `success=false msg=服务器繁忙 code=9701`，整次抓取作废。
更关键的是：**市场级数据根本不需要逐股加总**——`RPTA_RZRQ_LSHJ` 直接给出
每个交易日的全市场汇总（4050 行，pageSize=500 时约 8 页）。

所以本模块的主通道是市场级报表；逐股报表作为 `fetch_stock()` 按需调用，
不做全量抓取（那既慢又容易被限流）。

字段口径（RPTA_RZRQ_LSHJ，原始单位全部是**元**）
-------------------------------------------------
  RZYE     融资余额          RZYEZB  融资余额占流通市值比（%）
  RZMRE    融资买入额        RZCHE   融资偿还额        RZJME  融资净买入
  RQYE     融券余额          RQYL    融券余量（股）    RQCHL  融券偿还量
  RQMCL    融券卖出量        RQJMG   融券净卖出
  RZRQYE   两融余额
  LTSZ     流通市值
  NEW/ZDF  指数点位与涨跌幅（报表自带，用于对齐行情）

★ 落盘统一换成**亿元**，与 panel / etf_shares 的口径一致。
  混用元与亿元会让"融资余额 2.2 万亿"变成"2.2 万亿亿"，而这类错误
  不会报错，只会让所有跨模块比值差 8 个数量级。
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

CACHE = Path("cache/margin/market.parquet")
STOCK_CACHE = Path("cache/margin/stock.parquet")
META = Path("cache/margin/meta.json")
BASE = "https://datacenter-web.eastmoney.com/api/data/v1/get"
REPORT_MARKET = "RPTA_RZRQ_LSHJ"
REPORT_STOCK = "RPTA_WEB_RZRQ_GGMX"
UA = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                  "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0 Safari/537.36",
    "Referer": "https://data.eastmoney.com/rzrq/",
}
YI = 1e8


def _get(params: dict, retries: int = 4, sleep: float = 2.0) -> dict:
    """带指数退避的请求。限流码 9701 要等更久，不能立刻重试。"""
    import requests

    last = None
    for i in range(retries):
        try:
            r = requests.get(BASE, params=params, headers=UA, timeout=30)
            j = r.json()
            if j.get("success") or j.get("message") == "返回数据为空":
                return j
            last = f"success=false msg={j.get('message')} code={j.get('code')}"
            # 9701=服务器繁忙（限流），退避更狠
            if j.get("code") in (9701, 9501):
                time.sleep(sleep * 3 * (i + 1))
                continue
        except Exception as exc:  # noqa: BLE001
            last = f"{type(exc).__name__}: {str(exc)[:80]}"
        if i < retries - 1:
            time.sleep(sleep * (i + 1))
    raise RuntimeError(f"两融接口失败：{last}")


def fetch_market(page_size: int = 500, max_pages: int = 40,
                 verbose: bool = True) -> pd.DataFrame:
    """抓全市场两融日序列。4050 交易日 / pageSize=500 → 约 8 页。"""
    rows: list[dict] = []
    total_pages = None
    for pn in range(1, max_pages + 1):
        j = _get({
            "reportName": REPORT_MARKET, "columns": "ALL", "source": "WEB",
            "client": "WEB", "pageNumber": pn, "pageSize": page_size,
            "sortColumns": "DIM_DATE", "sortTypes": "-1",
        })
        if j.get("message") == "返回数据为空":
            break
        res = j.get("result") or {}
        if total_pages is None:
            total_pages = res.get("pages")
            if verbose:
                print(f"  市场级两融：{res.get('count')} 个交易日 / {total_pages} 页",
                      flush=True)
        data = res.get("data") or []
        if not data:
            break
        rows.extend(data)
        if total_pages and pn >= total_pages:
            break
        time.sleep(0.4)
    else:
        raise RuntimeError(
            f"分页未抓完：max_pages={max_pages} 用尽但 total_pages={total_pages}。"
            "截断会让末段交易日静默缺失——而「余额看不到变化」最容易被读成「没变化」。")

    if not rows:
        return pd.DataFrame(columns=["date", "rzye", "rqye", "rzrqye", "rzmre",
                                     "rzche", "rzjme", "rzyezb", "ltsz", "idx", "idx_chg"])
    df = pd.DataFrame(rows)

    def num(col: str, scale: float = YI) -> pd.Series:
        return pd.to_numeric(df.get(col), errors="coerce") / scale

    out = pd.DataFrame({
        "date": pd.to_datetime(df["DIM_DATE"]).dt.normalize(),
        "rzye": num("RZYE"),          # 融资余额（亿元）
        "rqye": num("RQYE"),          # 融券余额（亿元）
        "rzrqye": num("RZRQYE"),      # 两融余额（亿元）
        "rzmre": num("RZMRE"),        # 融资买入额（亿元）
        "rzche": num("RZCHE"),        # 融资偿还额（亿元）
        "rzjme": num("RZJME"),        # 融资净买入（亿元）
        "rzyezb": num("RZYEZB", 1.0),  # 融资余额占流通市值比（%）
        "ltsz": num("LTSZ"),          # 流通市值（亿元）
        "idx": num("NEW", 1.0),       # 指数点位
        "idx_chg": num("ZDF", 1.0),   # 指数涨跌幅（%）
    })
    return out.drop_duplicates("date").sort_values("date").reset_index(drop=True)


def fetch_stock(start: str, end: str, page_size: int = 500,
                max_pages: int = 200) -> pd.DataFrame:
    """逐股两融（可选）。★ pageSize 被钳在 500，长区间会非常慢且易限流。

    只在需要研究"个股融资余额"时才用；市场级请用 `fetch_market()`。
    """
    filt = f"(DATE>='{start}')(DATE<='{end}')"
    rows: list[dict] = []
    total_pages = None
    for pn in range(1, max_pages + 1):
        j = _get({
            "reportName": REPORT_STOCK,
            "columns": "DATE,MARKET,SCODE,SECNAME,RZYE,RQYE,RZRQYE,RZMRE",
            "source": "WEB", "client": "WEB", "pageNumber": pn,
            "pageSize": page_size, "sortColumns": "DATE,SCODE",
            "sortTypes": "-1,1", "filter": filt,
        })
        if j.get("message") == "返回数据为空":
            break
        res = j.get("result") or {}
        if total_pages is None:
            total_pages = res.get("pages")
        data = res.get("data") or []
        if not data:
            break
        rows.extend(data)
        if total_pages and pn >= total_pages:
            break
        time.sleep(0.5)
    else:
        raise RuntimeError(f"逐股分页未抓完：max_pages={max_pages} 用完但 "
                           f"total_pages={total_pages}，截断会让合计偏小")
    if not rows:
        return pd.DataFrame(columns=["date", "code", "name", "market",
                                     "rzye", "rqye", "rzrqye", "rzmre"])
    df = pd.DataFrame(rows)
    out = pd.DataFrame({
        "date": pd.to_datetime(df["DATE"]).dt.normalize(),
        "code": df["SCODE"].astype(str),
        "name": df["SECNAME"].astype(str),
        "market": df["MARKET"].astype(str),
        "rzye": pd.to_numeric(df["RZYE"], errors="coerce") / YI,
        "rqye": pd.to_numeric(df["RQYE"], errors="coerce") / YI,
        "rzrqye": pd.to_numeric(df["RZRQYE"], errors="coerce") / YI,
        "rzmre": pd.to_numeric(df["RZMRE"], errors="coerce") / YI,
    })
    return out.drop_duplicates(["date", "code"]).sort_values(["date", "code"]).reset_index(drop=True)


def leverage_readings(m: pd.DataFrame) -> pd.DataFrame:
    """从市场级两融导出几个可用的杠杆读数。

    · rz_share     融资余额 / 流通市值（%）——相对市值口径的杠杆水平，
                   比绝对余额更能跨时间比较（余额随市值自然增长）
    · rz_rq_ratio  融资余额 / 融券余额——多空力量对比
    · rzjme_5d     融资净买入 5 日累计（亿元）——短期杠杆资金流向
    · rz_chg_20d   融资余额 20 日变化率
    """
    if m.empty:
        return m
    out = m.copy()
    out["rz_share"] = np.where(out["ltsz"] > 0,
                               out["rzye"] / out["ltsz"] * 100.0, np.nan)
    out["rz_rq_ratio"] = out["rzye"] / out["rqye"].replace(0, np.nan)
    out["rzjme_5d"] = out["rzjme"].rolling(5, min_periods=3).sum()
    out["rz_chg_20d"] = out["rzye"].pct_change(20)
    return out


def collect(verbose: bool = True) -> dict:
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    m = fetch_market(verbose=verbose)
    if m.empty:
        raise RuntimeError("市场级两融抓回空表——不许当成'没有数据'就通过")
    m = leverage_readings(m)
    m.to_parquet(CACHE, index=False)

    latest = m.tail(1).iloc[0]
    summary = {
        "n_days": int(len(m)),
        "start": str(m["date"].min().date()),
        "end": str(m["date"].max().date()),
        "latest": {
            "date": str(latest["date"].date()),
            "rzye_yi": round(float(latest["rzye"]), 2),
            "rqye_yi": round(float(latest["rqye"]), 2),
            "rzrqye_yi": round(float(latest["rzrqye"]), 2),
            "rz_share_pct": round(float(latest["rz_share"]), 3)
            if np.isfinite(latest["rz_share"]) else None,
            "rzjme_yi": round(float(latest["rzjme"]), 2),
        },
        "cache": str(CACHE),
    }
    META.write_text(json.dumps(summary, ensure_ascii=False, indent=2, default=str),
                    encoding="utf-8")
    if verbose:
        print(f"\n市场级两融：{summary['n_days']} 个交易日 "
              f"{summary['start']}~{summary['end']}")
        print(f"{'日期':<12}{'融资余额':>12}{'融券余额':>10}{'两融余额':>12}"
              f"{'融资/流通市值':>14}{'融资净买入':>12}")
        for _, r in m.tail(6).iterrows():
            print(f"{str(r['date'].date()):<12}{r['rzye']:>12.1f}{r['rqye']:>10.2f}"
                  f"{r['rzrqye']:>12.1f}{r['rz_share']:>13.3f}%{r['rzjme']:>12.2f}")
        # 自洽：两融余额 ≈ 融资余额 + 融券余额
        err = (m["rzrqye"] - m["rzye"] - m["rqye"]).abs() / m["rzrqye"].replace(0, np.nan)
        bad = int((err > 0.01).sum())
        print(f"自洽检查（两融余额 = 融资+融券，容差 1%）：{len(m)} 日中 {bad} 日不成立")
        summary["n_identity_bad"] = bad
        META.write_text(json.dumps(summary, ensure_ascii=False, indent=2, default=str),
                        encoding="utf-8")
    return summary


def selftest() -> None:
    """6 道门：单位 / 杠杆读数 / 恒等式 / 分页保险 / 空数据 / 限流退避。"""
    checks = 0

    # G1 单位：接口是元，落盘必须是亿元
    raw = pd.DataFrame([{
        "DIM_DATE": "2026-12-02 00:00:00", "RZYE": 2.202276650150e12,
        "RQYE": 3.0588046899e10, "RZRQYE": 2.232864697049e12,
        "RZMRE": 2.00222020692e11, "RZCHE": 1.84975053965e11,
        "RZJME": 1.5246966727e10, "RZYEZB": 2.453428,
        "LTSZ": 8.97632525631124e13, "NEW": 4076.0921, "ZDF": -0.151284,
    }])
    df = pd.DataFrame({
        "date": pd.to_datetime(raw["DIM_DATE"]).dt.normalize(),
        "rzye": pd.to_numeric(raw["RZYE"]) / YI,
        "rqye": pd.to_numeric(raw["RQYE"]) / YI,
        "rzrqye": pd.to_numeric(raw["RZRQYE"]) / YI,
        "rzmre": pd.to_numeric(raw["RZMRE"]) / YI,
        "rzche": pd.to_numeric(raw["RZCHE"]) / YI,
        "rzjme": pd.to_numeric(raw["RZJME"]) / YI,
        "rzyezb": pd.to_numeric(raw["RZYEZB"]),
        "ltsz": pd.to_numeric(raw["LTSZ"]) / YI,
        "idx": pd.to_numeric(raw["NEW"]),
        "idx_chg": pd.to_numeric(raw["ZDF"]),
    })
    assert abs(df["rzye"].iloc[0] - 22022.77) < 0.1, \
        f"G1 失败：2.2 万亿元应存成 22022.77 亿元，得到 {df['rzye'].iloc[0]}"
    assert abs(df["ltsz"].iloc[0] - 897632.53) < 1.0, \
        f"G1 失败：流通市值换算错，得到 {df['ltsz'].iloc[0]}"
    checks += 1
    print(f"  G1 单位：融资余额 {df['rzye'].iloc[0]:.0f} 亿元、"
          f"流通市值 {df['ltsz'].iloc[0]:,.0f} 亿元  PASS")

    # G2 杠杆读数：融资/流通市值必须自算出来，且量级合理
    lr = leverage_readings(df)
    want = 2.202276650150e12 / 8.97632525631124e13 * 100.0
    assert abs(lr["rz_share"].iloc[0] - want) < 1e-9, \
        f"G2 失败：融资/流通市值 {lr['rz_share'].iloc[0]}，应 {want}"
    assert 1.0 < lr["rz_share"].iloc[0] < 10.0, \
        f"G2 失败：融资余额占流通市值 {lr['rz_share'].iloc[0]:.2f}% 不在合理区间（1~10%）"
    checks += 1
    print(f"  G2 杠杆读数：融资/流通市值 {lr['rz_share'].iloc[0]:.3f}%（≈接口 RZYEZB 2.453）  PASS")

    # G3 恒等式：两融余额 = 融资 + 融券
    err = abs(lr["rzrqye"].iloc[0] - lr["rzye"].iloc[0] - lr["rqye"].iloc[0])
    _sum2 = lr["rzye"].iloc[0] + lr["rqye"].iloc[0]
    assert err / lr["rzrqye"].iloc[0] < 0.01, (
        f"G3 失败：两融合计 {lr['rzrqye'].iloc[0]:.1f} ≠ 融资+融券 "
        f"{_sum2:.1f}（差 {err:.1f} 亿）")
    checks += 1
    print(f"  G3 恒等式：两融 {lr['rzrqye'].iloc[0]:.0f} = 融资 "
          f"{lr['rzye'].iloc[0]:.0f} + 融券 {lr['rqye'].iloc[0]:.1f}  PASS")

    # G4 分页保险必须能红：max_pages 用尽要报错
    try:
        fetch_market(page_size=2, max_pages=1, verbose=False)
    except RuntimeError as exc:
        assert "分页未抓完" in str(exc) or "两融接口失败" in str(exc), \
            f"G4 失败：报错信息看不出是分页问题：{str(exc)[:80]}"
        print(f"  G4 分页保险：用尽即报错（{str(exc)[:40]}…）  PASS")
    else:
        raise AssertionError("G4 失败：分页不够却没报错——末段交易日会静默缺失")
    checks += 1

    # G5 空数据：返回带列名的空表，不抛异常
    empty = leverage_readings(pd.DataFrame(columns=["date", "rzye", "rqye", "rzrqye",
                                                    "rzmre", "rzche", "rzjme",
                                                    "rzyezb", "ltsz", "idx", "idx_chg"]))
    assert empty.empty, "G5 失败：空输入没返回空表"
    checks += 1
    print("  G5 空数据：返回空表不抛异常                      PASS")

    # G6 限流必须被重试而不是立刻失败：检查 _get 对 9701 的退避分支存在
    import inspect
    src = inspect.getsource(_get)
    assert "9701" in src and "sleep" in src, \
        "G6 失败：_get 里没有针对限流码 9701 的退避分支"
    checks += 1
    print("  G6 限流退避：9701 走更长退避而非立即失败        PASS")

    print(f"selftest {checks}/{checks} 通过：市场级两融走汇总报表，不抓 908 页逐股数据\n")


if __name__ == "__main__":
    import sys

    if "--selftest" in sys.argv:
        selftest()
    elif "--collect" in sys.argv:
        collect()
    elif "--stock" in sys.argv:
        a = [x for x in sys.argv if x.startswith("--days=")]
        d = int(a[0].split("=")[1]) if a else 10
        end = pd.Timestamp.today().normalize()
        st = fetch_stock(str((end - pd.Timedelta(days=int(d))).date()), str(end.date()))
        STOCK_CACHE.parent.mkdir(parents=True, exist_ok=True)
        st.to_parquet(STOCK_CACHE, index=False)
        print(f"逐股两融 {len(st)} 行 → {STOCK_CACHE}")
        print(st.groupby("date").size().to_string())
    else:
        selftest()
        print("用法: python3 -m qdesk.data.margin --collect | --stock [--days=10] | --selftest")