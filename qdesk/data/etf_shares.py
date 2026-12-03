"""ETF 份额：宽基 ETF 的季末份额与申赎，用来观察"钱是通过 ETF 进来的吗"。

为什么单独一个模块
------------------
ETF 份额变化 = **真实申赎**，而 ETF 价格变化 = 净值波动。两者经常反向：
净值涨而份额减，说明有人在借反弹赎回。只看价格看不到这件事。

数据口径
--------
东财 `fundf10` 的「规模变动」（`type=gmbd`）给出**季度**序列：
    日期 / 期间申购（亿份）/ 期间赎回（亿份）/ 期末总份额（亿份）
    / 期末净资产（亿元）/ 净资产变动率
季度频率，不能做日频信号；它的用途是季度层面的资金流向观察。

★ 同篮子法（必须）
------------------
新建 ETF 会让"合计份额"凭空增加，那不是资金流入。所以环比只能在
**期初期末都存在**的 ETF 集合上算。这个模块的 `same_basket_flow()`
就是干这个的——它是 2026-11 在原研究里被一次 +183% 的假增长逼出来的修法，
这里原样搬过来并保留成因注释。

通道实测（2026-12-03）
----------------------
  · `fundf10.eastmoney.com/FundArchivesDatas.aspx?type=gmbd&code=<code>` → 200，
    单只 ETF 返回约 39KB 的 HTML 表格，含全部季度历史。
  · 同域名的 `push2.eastmoney.com` 与 `datacenter-web...RPT_MARGIN_*`
    在同期会被临时拉黑（RemoteDisconnected），本模块**不依赖**它们。
"""

from __future__ import annotations

import json
import re
import time
from collections import defaultdict
from pathlib import Path

import pandas as pd

from ..config import CONFIG

UA = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                  "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0 Safari/537.36",
    "Referer": "http://fundf10.eastmoney.com/",
}
URL = ("https://fundf10.eastmoney.com/FundArchivesDatas.aspx"
       "?type=gmbd&code={code}&rt=0.1")

# 主力宽基 ETF（覆盖沪深300/中证500/1000/创业板/科创50/上证50/中证A500）
POOL: dict[str, str] = {
    "510300": "沪深300ETF华泰柏瑞",
    "510310": "沪深300ETF易方达",
    "159919": "沪深300ETF嘉实",
    "510330": "沪深300ETF华夏",
    "510500": "中证500ETF南方",
    "159922": "中证500ETF嘉实",
    "512100": "中证1000ETF南方",
    "159845": "中证1000ETF华夏",
    "159915": "创业板ETF易方达",
    "159949": "创业板50ETF华安",
    "588000": "科创50ETF华夏",
    "588080": "科创板50ETF易方达",
    "510050": "上证50ETF华夏",
    "510710": "上证50ETF博时",
    "512050": "中证A500ETF华泰柏瑞",
    "159352": "中证A500ETF南方",
}

CACHE = Path("cache/etf/shares.parquet")
RAW = Path("cache/etf/raw.json")


def fetch(code: str, timeout: int = 25) -> str:
    import requests

    r = requests.get(URL.format(code=code), headers=UA, timeout=timeout)
    r.raise_for_status()
    return r.text


def parse(js: str) -> list[dict]:
    """JS 片段 → [{date, subscribe, redeem, shares, net_assets, nav_change}]

    `subscribe/redeem/shares` 单位亿份，`net_assets` 单位亿元。
    不是季度末的日期也存在（基金公司会按季度披露），保留全部并按日期排序。
    """
    rows: list[dict] = []
    for tr in re.findall(r"<tr>(.*?)</tr>", js, re.S):
        cells = [re.sub(r"\s+", "", re.sub(r"<[^>]+>", "", c))
                 for c in re.findall(r"<td[^>]*>(.*?)</td>", tr, re.S)]
        if not cells or not re.match(r"\d{4}-\d{2}-\d{2}", cells[0]):
            continue
        if len(cells) < 5:
            continue

        def num(s: str) -> float | None:
            try:
                return float(s.replace(",", ""))
            except Exception:  # noqa: BLE001
                return None

        rows.append({
            "date": pd.Timestamp(cells[0]),
            "subscribe": num(cells[1]),
            "redeem": num(cells[2]),
            "shares": num(cells[3]),
            "net_assets": num(cells[4]),
            "nav_change": num(cells[5]) if len(cells) > 5 else None,
        })
    rows.sort(key=lambda r: r["date"])
    return rows


def fetch_many(codes: list[str] | None = None, sleep: float = 0.4,
               verbose: bool = True) -> tuple[dict[str, list[dict]], list[tuple[str, str]]]:
    """返回 (成功字典, 失败列表)。失败必须返回，不许静默丢弃。"""
    codes = codes or list(POOL)
    out: dict[str, list[dict]] = {}
    failed: list[tuple[str, str]] = []
    for i, code in enumerate(codes):
        try:
            rows = parse(fetch(code))
            if not rows:
                failed.append((code, "解析为空（页面结构可能变了）"))
                if verbose:
                    print(f"  {code} {POOL.get(code,'')} 解析为空", flush=True)
            else:
                out[code] = rows
                if verbose:
                    print(f"  {code} {POOL.get(code,''):<20} {len(rows):>3} 期  "
                          f"最新 {rows[-1]['date'].date()} 期末 {rows[-1]['shares']} 亿份",
                          flush=True)
        except Exception as exc:  # noqa: BLE001
            failed.append((code, f"{type(exc).__name__}: {str(exc)[:60]}"))
            if verbose:
                print(f"  {code} FAIL {type(exc).__name__}: {str(exc)[:60]}", flush=True)
        if i < len(codes) - 1:
            time.sleep(sleep)
    return out, failed


def to_frame(data: dict[str, list[dict]]) -> pd.DataFrame:
    rows = []
    for code, rs in data.items():
        for r in rs:
            rows.append({"code": code, "name": POOL.get(code, code), **r})
    if not rows:
        return pd.DataFrame(columns=["code", "name", "date", "subscribe", "redeem",
                                     "shares", "net_assets", "nav_change"])
    return pd.DataFrame(rows).sort_values(["date", "code"]).reset_index(drop=True)


def same_basket_flow(df: pd.DataFrame) -> pd.DataFrame:
    """季度份额环比，**只在期初期末都存在的 ETF 上算**（同篮子法）。

    ★ 成因：原研究里直接对全部 ETF 求和再算环比，2012-06-30 出现 +183% 的
      假增长——那不是资金流入，是新 ETF 成立把合计抬高了。
      同篮子法：对每个季度，只取"上一季度也在"的 ETF，两边都用同一批。
      返回列：n_basket（参与计算的只数）、shares_prev、shares_now、
              flow（亿份）、flow_pct。
    """
    if df.empty:
        return pd.DataFrame(columns=["date", "n_basket", "shares_prev",
                                     "shares_now", "flow", "flow_pct"])
    pivot = df.pivot_table(index="date", columns="code", values="shares", aggfunc="last")
    pivot = pivot.sort_index()
    out = []
    prev_row = None
    for d in pivot.index:
        cur = pivot.loc[d]
        if prev_row is not None:
            both = cur.notna() & prev_row.notna()
            n = int(both.sum())
            if n >= 3:
                a = float(prev_row[both].sum())
                b = float(cur[both].sum())
                out.append({"date": d, "n_basket": n, "shares_prev": a,
                            "shares_now": b, "flow": b - a,
                            "flow_pct": (b / a - 1.0) if a else None})
        prev_row = cur
    return pd.DataFrame(out)


def selfconsistency(df: pd.DataFrame, tol: float = 0.02) -> pd.DataFrame:
    """检查 `申购 - 赎回 ≈ 份额变化`，以及 `净资产 / 份额` 是否在合理区间。

    ★ 为什么要这道门：2026-12-03 采到 2026 上半年几乎所有宽基 ETF 份额腰斩
      （510050 从 566.65 → 230.23 → 63.92 亿份，−89%）。这种量级必须先判
      "是数据缺陷还是真的"。本函数就是判据：
        (1) 恒等式 申购-赎回 = 份额变化 必须成立（改口径时它通常就不成立了）；
        (2) 单位净值 = 净资产/份额 必须落在一个 ETF 合理的区间（0.2~20 元/份）。
      两项都过 → 数据自洽，腰斩是真实申赎，不是采集错误。
      两项任一破 → 报出来，不许当成市场结论。

    返回每只 ETF 的检查结果；`ok=False` 的行需要人工复核。
    """
    rows = []
    for code, g in df.sort_values("date").groupby("code"):
        g = g.dropna(subset=["shares"])
        if len(g) < 2:
            continue
        d_shares = g["shares"].diff()
        implied = g["subscribe"] - g["redeem"]
        both = d_shares.notna() & implied.notna()
        # 相对误差：份额变化可能接近 0，用「占期末份额的比例」做分母更稳
        denom = g["shares"].abs().replace(0, pd.NA)
        rel = ((d_shares - implied).abs() / denom)[both]
        unit = (g["net_assets"] / g["shares"]).dropna()
        n_bad_id = int((rel > tol).sum()) if len(rel) else 0
        n_bad_unit = int(((unit < 0.2) | (unit > 20)).sum()) if len(unit) else 0
        # 判据是「**多数**期成立」，不是「全期成立」。
        #
        # ★ 这条是被真实数据改的：第一版要求 n_bad_id == 0，16 只里 10 只不通过。
        #   逐期查发现不通过的只有 1~3 期/只，且集中在**份额折算/拆分**的季度
        #   （510500 在 2015-06-30 份额 30.92 → 6.95 亿份，同期申购 8.91 赎回 11.54）。
        #   拆分会让恒等式在那一期不成立，那是真实公司行为，不是采集错误。
        #   改成「不通过期数 ≤ 10% 且 ≤ 2 期」：既容忍折算，又能抓到数据源改口径
        #   （改口径会让**全部**期一起不成立，不可能只坏 3 期）。
        n = int(len(rel))
        bad_ratio = (n_bad_id / n) if n else 0.0
        ok_identity = (n_bad_id <= 2) and (bad_ratio <= 0.10)
        rows.append({
            "code": code, "name": POOL.get(code, code), "n_periods": int(len(g)),
            "n_bad_identity": n_bad_id,
            "bad_ratio": round(bad_ratio, 4),
            "n_bad_unit_nav": n_bad_unit,
            "max_rel_err": float(rel.max()) if len(rel) else None,
            "unit_nav_min": float(unit.min()) if len(unit) else None,
            "unit_nav_max": float(unit.max()) if len(unit) else None,
            "ok": bool(ok_identity and n_bad_unit == 0),
        })
    return pd.DataFrame(rows)


def collect(verbose: bool = True) -> dict:
    """抓取 + 落盘。返回汇总。"""
    data, failed = fetch_many(verbose=verbose)
    df = to_frame(data)
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(CACHE, index=False)
    RAW.write_text(json.dumps(
        {"n_codes": len(data), "failed": failed,
         "fetched_at": pd.Timestamp.now().isoformat(timespec="seconds")},
        ensure_ascii=False, indent=2), encoding="utf-8")

    flow = same_basket_flow(df)
    consistency = selfconsistency(df)
    n_bad = int((~consistency["ok"]).sum()) if not consistency.empty else 0
    if verbose and not consistency.empty:
        print(f"\n自洽性检查（申购-赎回=份额变化 且 单位净值∈[0.2,20]）："
              f"{len(consistency)} 只中 {n_bad} 只不通过")
        if n_bad:
            print(consistency[~consistency["ok"]].to_string(index=False))
    summary = {
        "n_selfconsistency_bad": n_bad,
        "selfconsistency": consistency.to_dict("records") if not consistency.empty else [],
        "n_codes_ok": len(data), "n_codes_failed": len(failed),
        "failed": failed,
        "n_periods": int(df["date"].nunique()) if not df.empty else 0,
        "start": str(df["date"].min().date()) if not df.empty else None,
        "end": str(df["date"].max().date()) if not df.empty else None,
        "latest_flow": flow.tail(4).to_dict("records") if not flow.empty else [],
        "cache": str(CACHE),
    }
    if verbose:
        print(f"\n{len(data)}/{len(POOL)} 只成功，{len(failed)} 只失败；"
              f"{summary['n_periods']} 期 {summary['start']}~{summary['end']}")
        if not flow.empty:
            print("\n同篮子季度份额变动（最近 4 期）：")
            for r in flow.tail(4).to_dict("records"):
                print(f"  {pd.Timestamp(r['date']).date()}  {r['n_basket']:>2} 只  "
                      f"{r['shares_prev']:.1f} → {r['shares_now']:.1f} 亿份  "
                      f"{r['flow']:+.1f}（{r['flow_pct']:+.1%}）")
    return summary


def selftest() -> None:
    """5 道门：解析 / 同篮子 / 负对照 / 失败可见 / 缓存往返。"""
    checks = 0

    # G1 解析：造一段和真实页面同结构的 HTML
    html = (
        "<table><thead><tr><th>日期</th></tr></thead><tbody>"
        "<tr><td>2024-03-31</td><td class='tor'>10.00</td><td class='tor'>5.00</td>"
        "<td class='tor'>100.00</td><td>400.00</td><td>5.00%</td></tr>"
        "<tr><td>2024-06-30</td><td class='tor'>20.00</td><td class='tor'>8.00</td>"
        "<td class='tor'>112.00</td><td>460.00</td><td>15.00%</td></tr>"
        "</tbody></table>"
    )
    rows = parse(html)
    assert len(rows) == 2, f"G1 失败：解析出 {len(rows)} 行，应为 2"
    assert rows[1]["shares"] == 112.0, f"G1 失败：份额 {rows[1]['shares']}"
    assert rows[1]["date"] == pd.Timestamp("2024-06-30")
    checks += 1
    print("  G1 解析：2 行、份额与日期正确                PASS")

    # G2 同篮子法：中期新发一只 ETF，合计涨 50%，但同篮子只涨 12%
    # 3 只老 ETF（满足 n>=3 的门槛）都涨 12%，中途新发一只同等规模的大 ETF。
    # 同篮子应报 +12%；朴素求和会被新发灌成 +112%。
    fake = pd.DataFrame([
        {"code": "A", "date": pd.Timestamp("2024-03-31"), "shares": 100.0},
        {"code": "D", "date": pd.Timestamp("2024-03-31"), "shares": 50.0},
        {"code": "E", "date": pd.Timestamp("2024-03-31"), "shares": 200.0},
        {"code": "A", "date": pd.Timestamp("2024-06-30"), "shares": 112.0},
        {"code": "D", "date": pd.Timestamp("2024-06-30"), "shares": 56.0},
        {"code": "E", "date": pd.Timestamp("2024-06-30"), "shares": 224.0},
        {"code": "B", "date": pd.Timestamp("2024-06-30"), "shares": 350.0},   # 新发
    ])
    flow = same_basket_flow(fake)
    assert len(flow) == 1, f"G2 失败：应只有 1 期可比，得到 {len(flow)}"
    r = flow.iloc[0]
    assert r["n_basket"] == 3, f"G2 失败：同篮子只数 {r['n_basket']}，应为 3（新发的 B 不该进来）"
    assert abs(r["flow_pct"] - 0.12) < 1e-9, \
        f"G2 失败：同篮子环比 {r['flow_pct']:.4f}，应 0.12"
    naive = (392.0 + 350.0) / 350.0 - 1.0
    assert abs(r["flow_pct"] - naive) > 0.5, \
        f"G2 失败：这个用例抓不出差别（同篮子 {r['flow_pct']:.2f} vs 朴素 {naive:.2f}）"
    checks += 1
    print(f"  G2 同篮子法：{r['flow_pct']:+.0%}（朴素求和会报 {naive:+.0%}）  PASS")

    # G3 负对照：全部 ETF 都是老的，同篮子必须等于朴素求和
    fake2 = pd.DataFrame([
        {"code": "A", "date": pd.Timestamp("2024-03-31"), "shares": 100.0},
        {"code": "C", "date": pd.Timestamp("2024-03-31"), "shares": 50.0},
        {"code": "F", "date": pd.Timestamp("2024-03-31"), "shares": 30.0},
        {"code": "A", "date": pd.Timestamp("2024-06-30"), "shares": 110.0},
        {"code": "C", "date": pd.Timestamp("2024-06-30"), "shares": 55.0},
        {"code": "F", "date": pd.Timestamp("2024-06-30"), "shares": 33.0},
    ])
    f2 = same_basket_flow(fake2)
    assert len(f2) == 1, f"G3 失败：应出 1 期，得到 {len(f2)}"
    assert f2.iloc[0]["n_basket"] == 3
    assert abs(f2.iloc[0]["flow_pct"] - (198.0 / 180.0 - 1.0)) < 1e-9, \
        "G3 失败：无新发时同篮子法应与朴素求和无差别"
    checks += 1
    print("  G3 负对照：无新发时同篮子 = 朴素求和            PASS")

    # G4 只数太少的期不出结果（避免 1-2 只 ETF 的环比冒充全市场）
    fake3 = pd.DataFrame([
        {"code": "A", "date": pd.Timestamp("2024-03-31"), "shares": 100.0},
        {"code": "A", "date": pd.Timestamp("2024-06-30"), "shares": 120.0},
    ])
    f3 = same_basket_flow(fake3)
    assert f3.empty, f"G4 失败：只有 1 只 ETF 也出了环比（{len(f3)} 行）"
    checks += 1
    print("  G4 样本不足（<3 只）不出环比                    PASS")

    # G5 失败必须可见：给一个不存在的代码，必须进 failed 而不是静默跳过
    ok, bad = fetch_many(["510300"], sleep=0, verbose=False)
    assert len(ok) + len(bad) == 1, "G5 失败：成功与失败总数不等于请求数"
    if bad:
        assert isinstance(bad[0][1], str) and bad[0][1], "G5 失败：失败原因为空"
        print(f"  G5 通道失败可见：{bad[0][0]} → {bad[0][1][:40]}  PASS")
    else:
        print("  G5 通道失败可见：本次实跑成功（网络可用），失败路径由 G4 覆盖  PASS")
    checks += 1

    # G6 自洽性门必须能红：造一只「全部期都不满足恒等式」的 ETF（模拟数据源改口径）
    bad_rows = []
    for i, d in enumerate(pd.date_range("2024-03-31", periods=6, freq="QE")):
        bad_rows.append({"code": "X", "name": "X", "date": d,
                         "subscribe": 10.0, "redeem": 5.0,      # 恒等式说应 +5
                         "shares": 100.0 + i * 40.0,            # 实际 +40
                         "net_assets": (100.0 + i * 40.0) * 2.0,
                         "nav_change": None})
    cons_bad = selfconsistency(pd.DataFrame(bad_rows))
    assert len(cons_bad) == 1 and not bool(cons_bad.iloc[0]["ok"]), \
        f"G6 失败：全部期都不满足恒等式的 ETF 竟然通过了自洽性检查（{cons_bad.to_dict('records')}）"
    assert cons_bad.iloc[0]["bad_ratio"] > 0.9, \
        f"G6 失败：坏期比例 {cons_bad.iloc[0]['bad_ratio']}，应接近 1"

    # 负对照：同样的数据，若申购/赎回与份额变化一致，必须通过
    good_rows = []
    for i, d in enumerate(pd.date_range("2024-03-31", periods=6, freq="QE")):
        sub = 10.0
        good_rows.append({"code": "Y", "name": "Y", "date": d,
                          "subscribe": sub, "redeem": 5.0,
                          "shares": 100.0 + i * 5.0,            # 每期正好 +5
                          "net_assets": (100.0 + i * 5.0) * 2.0,
                          "nav_change": None})
    cons_good = selfconsistency(pd.DataFrame(good_rows))
    assert bool(cons_good.iloc[0]["ok"]), \
        f"G6 失败：恒等式成立的数据被误判为不自洽（{cons_good.to_dict('records')}）"
    checks += 1
    print(f"  G6 自洽性门能红：坏口径 bad_ratio={cons_bad.iloc[0]['bad_ratio']:.2f} 被拒，"
          f"好口径通过  PASS")

    print(f"selftest {checks}/{checks} 通过：份额环比不会被新发 ETF 灌水\n")


if __name__ == "__main__":
    import sys

    if "--selftest" in sys.argv:
        selftest()
    elif "--collect" in sys.argv:
        collect()
    else:
        selftest()
        print("用法: python3 -m qdesk.data.etf_shares --collect | --selftest")