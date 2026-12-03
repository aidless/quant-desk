"""采集上市日期 → 时点股票池（消除幸存者偏差）。

为什么必须做
------------
现有 `cache/panel_100_*.parquet` 是**用今天的流通市值前 100 只回溯抓历史**。
实测：这 100 只三年累计收益中位数 +63.2%（86/100 正收益），同期沪深300 仅 +4.4%，
等权年化 25.1% vs 沪深300 3.3%，**内置约 21.8 个百分点的年化偏差**。
任何在这个池子上跑出的"alpha"都可能是幸存者偏差，不是策略。

通道
----
新浪公司资料页 `vip.stock.finance.sina.com.cn/corp/go.php/vCI_CorpInfo/stockid/{code}.phtml`
    解析：`上市日期：</td><td class="cc"><a …>YYYY-MM-DD</a>`
    实测 8 并发 8 只 0.6s；页面 GBK 编码，必须 `resp.encoding='gbk'`
    `430047` 这类老三板改代码的票会取不到 → 记为 unknown，不猜

输出
----
`cache/universe/listings.parquet`  列：code / name / list_date / symbol_mkt / nmc
`cache/universe/listings_unknown.txt` 取不到的代码
"""

from __future__ import annotations

import argparse
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
import requests

UNIV = Path("cache/universe/sina_all.parquet")
OUT = Path("cache/universe/listings.parquet")
UNKNOWN = Path("cache/universe/listings_unknown.txt")

_UA = {"User-Agent": ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                      "(KHTML, like Gecko) Chrome/120.0 Safari/537.36")}
_URL = "https://vip.stock.finance.sina.com.cn/corp/go.php/vCI_CorpInfo/stockid/{code}.phtml"
_PAT = re.compile(r'上市日期：</td>\s*<td class="cc">\s*<a[^>]*>(\d{4}-\d{2}-\d{2})</a>')


def one(code: str, retries: int = 2) -> tuple[str, str | None, str | None]:
    last = None
    for _ in range(retries):
        try:
            r = requests.get(_URL.format(code=code), timeout=20.0, headers=_UA)
            r.encoding = "gbk"
            if r.status_code != 200:
                last = f"HTTP {r.status_code}"
                time.sleep(0.5)
                continue
            m = _PAT.search(r.text)
            if m:
                return code, m.group(1), None
            last = "pattern not found"
            # 页面存在但没匹配 → 可能是老代码，重试无意义
            return code, None, last
        except Exception as exc:  # noqa: BLE001
            last = f"{type(exc).__name__}: {exc}"
            time.sleep(0.6)
    return code, None, last


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    u = pd.read_parquet(UNIV)
    codes = u["code"].tolist()
    if args.limit:
        codes = codes[: args.limit]
    print(f"采集上市日期：{len(codes)} 只", flush=True)

    found: dict[str, str] = {}
    unknown: dict[str, str] = {}
    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(one, c): c for c in codes}
        for i, fut in enumerate(as_completed(futs), 1):
            code, d, err = fut.result()
            if d:
                found[code] = d
            else:
                unknown[code] = err or "?"
            if i % 500 == 0:
                el = time.perf_counter() - t0
                print(f"  {i}/{len(codes)} 命中 {len(found)} 用时 {el:.0f}s "
                      f"ETA {el/i*(len(codes)-i)/60:.1f}min", flush=True)

    out = u.copy()
    out["list_date"] = pd.to_datetime(out["code"].map(found), errors="coerce")
    out = out[["code", "name", "list_date", "symbol_mkt", "nmc", "trade", "mktcap"]]
    out.to_parquet(OUT, index=False)

    UNKNOWN.write_text("\n".join(f"{c}\t{e}" for c, e in sorted(unknown.items())))
    cover = out["list_date"].notna().mean()
    print(f"\n落盘 {len(out)} 行，上市日期命中 {out['list_date'].notna().sum()} "
          f"({cover:.1%})，未知 {len(unknown)}")
    print(f"文件：{OUT} / {UNKNOWN}")
    print(f"用时 {time.perf_counter()-t0:.0f}s")
    if out["list_date"].notna().any():
        print("\n上市日期分布（按年）：")
        yrs = out["list_date"].dt.year.value_counts().sort_index()
        print(yrs.tail(12).to_string())


if __name__ == "__main__":
    main()
