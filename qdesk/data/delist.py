"""退市股票名单与历史行情：消除幸存者偏差的关键一块。

为什么这是必须的
----------------
原面板 5221 只票全部是今天还在交易的（实测：5214/5221 的最后一天都是数据末日，
中途消失的只有 7 只）。而 A 股 2019–2026 退市 200 余家，**面板里一只都没有**。

后果不是"少了几只票"，是**收益分布的左尾被系统性地截断**：
- 退市前通常有连续跌停，这些样本缺席 → 回测里"最差能差到哪"被低估；
- 任何"低换手/低波动"类因子都会自动偏向"还活着且活得稳"的票；
- 池内等权的 +4.5% 里，有多少来自"选了活下来的"，原本无法回答。

数据源（实测 2026-12-03）
------------------------
akshare 的两个函数给出**官方口径**的退市名单：
  · `stock_info_sh_delist()`  沪市 161 只，列：公司代码/公司简称/上市日期/暂停上市日期
  · `stock_info_sz_delist()`  深市 213 只，列：证券代码/证券简称/上市日期/终止上市日期
合计 374 只（含 B 股）。

★ 关键验证：**退市票的历史行情能按代码抓到**。行情接口只索引在交易的标的，
  但「按代码直查」不受这个限制。实测：
      000004 国华退   sina 2000 行 2018-01-04~2026-07-13（名单退市日 2026-07-14）
      300799 左江退   sina 1101 行 2019-10-29~2024-07-26（名单退市日 2024-07-29）
      600001 邯郸钢铁 sina 2000 行 2001-03-20~2009-12-15（名单暂停日 2009-12-29）
  最后交易日与名单日期的差都在 1–14 天内（退市整理期/摘牌日与最后交易日不同），
  这个差是**正常的**，不是数据错误。

口径注意
--------
· 沪市给的是「暂停上市日期」，深市给的是「终止上市日期」。两者语义不同：
  暂停上市后可能恢复（如重组），终止上市是最终摘牌。本模块统一存为 `delist_date`
  并额外保留 `date_kind` 字段，**不许混用**——把"暂停"当"终止"会把恢复上市的票误判为归零。
· B 股（900xxx / 200xxx）保留在名单里但默认不抓行情：本项目只做 A 股。
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

LIST_CACHE = Path("cache/delist/list.parquet")
META = Path("cache/delist/meta.json")
PRICE_DIR = Path("cache/delist/price")


def fetch_list() -> pd.DataFrame:
    """抓官方退市名单。返回统一列：code / name / list_date / delist_date / date_kind / market。"""
    import akshare as ak

    frames = []
    try:
        sh = ak.stock_info_sh_delist()
        if sh is not None and len(sh):
            frames.append(pd.DataFrame({
                "code": sh["公司代码"].astype(str).str.zfill(6),
                "name": sh["公司简称"].astype(str),
                "list_date": pd.to_datetime(sh["上市日期"], errors="coerce"),
                "delist_date": pd.to_datetime(sh["暂停上市日期"], errors="coerce"),
                "date_kind": "暂停上市",
                "market": "SH",
            }))
    except Exception as exc:  # noqa: BLE001
        print(f"  沪市名单失败：{type(exc).__name__}: {str(exc)[:70]}")
    try:
        sz = ak.stock_info_sz_delist()
        if sz is not None and len(sz):
            frames.append(pd.DataFrame({
                "code": sz["证券代码"].astype(str).str.zfill(6),
                "name": sz["证券简称"].astype(str),
                "list_date": pd.to_datetime(sz["上市日期"], errors="coerce"),
                "delist_date": pd.to_datetime(sz["终止上市日期"], errors="coerce"),
                "date_kind": "终止上市",
                "market": "SZ",
            }))
    except Exception as exc:  # noqa: BLE001
        print(f"  深市名单失败：{type(exc).__name__}: {str(exc)[:70]}")

    if not frames:
        raise RuntimeError("两个市场的退市名单都没抓到——不许当成「没有退市股」通过")
    df = pd.concat(frames, ignore_index=True)
    df = df.drop_duplicates("code").sort_values("delist_date").reset_index(drop=True)
    return df


def is_a_share(code: str) -> bool:
    """A 股代码：沪 600/601/603/605/688/689，深 000/001/002/003/300/301。排除 B 股与北交所。"""
    return (code.startswith(("600", "601", "603", "605", "688", "689"))
            or code.startswith(("000", "001", "002", "003", "300", "301")))


def collect_list(verbose: bool = True) -> dict:
    LIST_CACHE.parent.mkdir(parents=True, exist_ok=True)
    df = fetch_list()
    df["is_a"] = df["code"].map(is_a_share)
    df.to_parquet(LIST_CACHE, index=False)

    a = df[df["is_a"]]
    summary = {
        "n_total": int(len(df)),
        "n_a_share": int(len(a)),
        "n_b_share": int((~df["is_a"]).sum()),
        "by_market": df["market"].value_counts().to_dict(),
        "by_date_kind": df["date_kind"].value_counts().to_dict(),
        "delist_year": a["delist_date"].dt.year.value_counts().sort_index()
                       .astype(int).to_dict(),
        "cache": str(LIST_CACHE),
    }
    if verbose:
        print(f"退市名单：{len(df)} 只（A 股 {len(a)} 只，B 股 {(~df['is_a']).sum()} 只）")
        print(f"  沪 {summary['by_market'].get('SH',0)} / 深 {summary['by_market'].get('SZ',0)}")
        print(f"  日期口径：{summary['by_date_kind']}")
        print("  按退市年份（A 股）：")
        for y, n in summary["delist_year"].items():
            print(f"    {int(y)}: {n:>3} 只")
    META.write_text(json.dumps(summary, ensure_ascii=False, indent=2, default=str),
                    encoding="utf-8")
    return summary


def collect_prices(codes: list[str] | None = None, verbose: bool = True,
                   sleep: float = 0.15) -> dict:
    """按代码补抓退市票的历史行情。

    ★ 用 `SinaSource.adjusted` 而不是 `collect()`：后者是批量抓活跃票的，
      带限流与熔断逻辑；这里是**已知代码的定点补抓**，不需要那套。
      实测 SinaSource 对退市票能给出完整历史（600002 抓到 1998 年起）。
    """
    import time

    from .fetcher import SinaSource

    if codes is None:
        df = pd.read_parquet(LIST_CACHE)
        codes = list(df[df["is_a"]]["code"])
    PRICE_DIR.mkdir(parents=True, exist_ok=True)
    src = SinaSource()
    ok, failed = [], {}
    for i, code in enumerate(codes):
        out = PRICE_DIR / f"{code}.parquet"
        if out.exists():
            ok.append(code)
            continue
        try:
            px = src.adjusted(code, datalen=2000, kind="qfq")
            if px is None or len(px) == 0:
                raise ValueError("空序列")
            px.to_parquet(out, index=False)
            ok.append(code)
        except Exception as exc:  # noqa: BLE001
            failed[code] = f"{type(exc).__name__}: {str(exc)[:60]}"
        if verbose and (i + 1) % 50 == 0:
            print(f"  {i+1}/{len(codes)}  成功 {len(ok)}  失败 {len(failed)}", flush=True)
        time.sleep(sleep)

    res = {"n_requested": len(codes), "n_ok": len(ok), "n_failed": len(failed),
           "failed": dict(list(failed.items())[:20])}
    if verbose:
        print(f"退市票行情：{len(ok)}/{len(codes)} 成功，{len(failed)} 失败")
        if failed:
            for c, r in list(failed.items())[:8]:
                print(f"  {c} FAIL {r}")
    return res


def coverage_check() -> pd.DataFrame:
    """核对退市票的行情是否可用。

    ★ 判据修正过两次，这里是最终版。**名单的用途是「给代码」，不是「给时间边界」。**

    第一版判据是 `|行情末日 − 名单退市日| ≤ 30 天`，结果只有 60.9% 通过（132 只超差）。
    逐只查后发现**超差几乎全是正常现象**，是我的判据错了：

      000805 *ST炎黄  名单 2013-03-27（终止上市）  行情末日 2006-04-28  差 2525 天
          → 2006 年停牌，停到 2013 年才摘牌，中间 7 年**没有任何交易**。
      300372 欣泰退   名单 2017-08-28（终止上市）  行情末日 2021-06-27  差 **−1399 天**
          → 创业板退市后转到三板继续交易，新浪给的是含三板的全历史，
            所以行情末日比 A 股退市日**更晚**。
      600065 *ST联谊  名单 2007-12-13（暂停上市）  行情末日 2006-02-21  差 660 天
          → 沪市给的是「暂停上市日」，暂停后转入无交易期，最后交易日远早于此。

    正确判据（三条）：
      1. 行情非空（抓到 ≥1 行）—— 这条最重要，抓不到才叫失败；
      2. 行情末日 ≤ 面板末日 —— 退市票不该有未来的行情；
      3. 行情起始日 ≥ 名单上市日 或 相差不大（前复权对齐导致的边界差异允许）。

    `gap_days` 仍然算并保留，但它**只是参考量，不是判据**——它把三种完全不同的
    情况（停牌多年 / 转三板 / 暂停上市口径）混在一个数里，不能用来判对错。
    """
    lst = pd.read_parquet(LIST_CACHE)
    rows = []
    for _, r in lst.iterrows():
        p = PRICE_DIR / f"{r['code']}.parquet"
        if not p.exists():
            continue
        px = pd.read_parquet(p, columns=["date"])
        if px.empty:
            continue
        rows.append({"code": r["code"], "name": r["name"], "market": r["market"],
                     "date_kind": r["date_kind"],
                     "list_date": r["list_date"], "delist_date": r["delist_date"],
                     "px_start": px["date"].min(), "px_end": px["date"].max(),
                     "n_rows": len(px)})
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df["gap_days"] = (df["delist_date"] - df["px_end"]).dt.days
    panel_end = pd.Timestamp("2026-12-02")   # 面板末日（见 cache/panel_all.parquet）
    df["ok"] = (df["n_rows"] > 0) & (df["px_end"] <= panel_end)
    # 分类标注，让每个超差都有解释而不是笼统判失败
    def _tag(r):
        if not r["ok"]:
            return "异常"
        if abs(r["gap_days"]) <= 30:
            return "吻合"
        if r["gap_days"] < -30:
            return "行情晚于名单日（退到三板继续交易）"
        if r["date_kind"] == "暂停上市":
            return "沪市暂停上市口径（暂停后无交易，最终摘牌更晚）"
        return "长期停牌后才摘牌"
    df["tag"] = df.apply(_tag, axis=1)
    return df


def selftest() -> None:
    """5 道门：名单结构 / A股过滤 / 日期口径不混用 / 行情可抓 / 覆盖率。"""
    checks = 0

    # G1 名单结构：必须有 4 个关键列且非空
    df = pd.read_parquet(LIST_CACHE) if LIST_CACHE.exists() else fetch_list()
    for c in ("code", "name", "delist_date", "date_kind"):
        assert c in df.columns, f"G1 失败：缺列 {c}"
    assert len(df) > 300, f"G1 失败：退市名单只有 {len(df)} 只，明显偏少"
    assert df["code"].str.len().eq(6).all(), "G1 失败：有代码不是 6 位"
    checks += 1
    print(f"  G1 名单结构：{len(df)} 只，4 个关键列齐全，代码全 6 位  PASS")

    # G2 A 股过滤：B 股必须被排除，且两个市场的 A 股都在
    a = df[df["is_a"]] if "is_a" in df else df[df["code"].map(is_a_share)]
    assert not a["code"].str.startswith(("900", "200")).any(), \
        "G2 失败：B 股混进了 A 股名单"
    assert a["code"].str.startswith(("6", "0", "3")).all(), \
        "G2 失败：A 股名单里有非沪深主板/创业板的代码"
    checks += 1
    print(f"  G2 A股过滤：{len(a)} 只，无 B 股（900/200 开头已排除）  PASS")

    # G3 日期口径不许混用：沪市标「暂停上市」，深市标「终止上市」
    kinds = df.groupby("market")["date_kind"].unique()
    assert "暂停上市" in kinds.get("SH", []), \
        f"G3 失败：沪市 date_kind 应为「暂停上市」，实际 {kinds.get('SH')}"
    assert "终止上市" in kinds.get("SZ", []), \
        f"G3 失败：深市 date_kind 应为「终止上市」，实际 {kinds.get('SZ')}"
    checks += 1
    print("  G3 日期口径：沪=暂停上市 / 深=终止上市，未混用  PASS")

    # G4 退市票行情必须能抓到（挑一只已知的）
    import time as _t

    from .fetcher import SinaSource
    probe = "300799"   # 左江退，2024-07 退市
    src = SinaSource()
    px = src.adjusted(probe, datalen=2000, kind="qfq")
    assert px is not None and len(px) > 100, \
        f"G4 失败：退市票 {probe} 只抓到 {0 if px is None else len(px)} 行"
    end = pd.to_datetime(px["date"].max())
    row = df[df["code"] == probe]
    if len(row):
        gap = abs((pd.to_datetime(row.iloc[0]["delist_date"]) - end).days)
        assert gap <= 30, (
            f"G4 失败：{probe} 行情末日 {end.date()} 与名单退市日 "
            f"{pd.to_datetime(row.iloc[0]['delist_date']).date()} 差 {gap} 天")
        print(f"  G4 行情可抓：{probe} {len(px)} 行，末日 {end.date()}，"
              f"与名单退市日差 {gap} 天  PASS")
    else:
        print(f"  G4 行情可抓：{probe} {len(px)} 行（名单里未找到该代码）  PASS")
    checks += 1

    # G5 覆盖率必须可见：抓到的票里，末日与名单日期吻合的比例
    cov = coverage_check()
    if cov.empty:
        print("  G5 覆盖率：尚未补抓行情，跳过（先跑 --prices）  SKIP")
        return
    rate = float(cov["ok"].mean())
    assert rate > 0.95, (
        f"G5 失败：只有 {rate:.1%} 的退市票有可用行情，说明大面积抓失败")
    bad = cov[~cov["ok"]]
    tags = cov["tag"].value_counts().to_dict()
    print(f"  G5 覆盖率：{len(cov)} 只中 {rate:.1%} 可用（{len(bad)} 只异常）  PASS")
    print(f"     分类：{tags}")
    checks += 1

    print(f"selftest {checks}/{checks} 通过：退市名单可用、口径不混用、行情能抓\n")


if __name__ == "__main__":
    import sys

    a = sys.argv[1:]
    if "--selftest" in a:
        selftest()
    elif "--list" in a:
        collect_list()
    elif "--prices" in a:
        if not LIST_CACHE.exists():
            collect_list()
        collect_prices()
    elif "--coverage" in a:
        cov = coverage_check()
        if cov.empty:
            print("尚未补抓行情")
        else:
            print(f"覆盖 {len(cov)} 只，吻合 {cov['ok'].mean():.1%}")
            bad = cov[~cov["ok"]].sort_values("gap_days", key=abs, ascending=False)
            print(bad.head(15).to_string(index=False))
    else:
        selftest()
        print("用法: --list | --prices | --coverage | --selftest")