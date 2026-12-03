"""全市场历史行情批量采集（新浪主通道，断点续传）。

并发实测（2026-12-02）：8 线程 20 只 1.1 秒 → 5580 只约 13 分钟。
北交所（bj 开头 358 只）交易规则不同，默认剔除，可用 --include-bj 打开。

断点续传键：(code, adj, source) → cache/bars/sina/{code}_{sha1}.parquet
已覆盖且覆盖到位的直接跳过，所以可以反复重跑只补缺口。

用法：
    python3 -m qdesk.data.collect_all --limit 200          # 试跑
    python3 -m qdesk.data.collect_all --workers 8         # 全量
    python3 -m qdesk.data.collect_all --report            # 只看进度
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

from .fetcher import FetchCache, SinaSource, Throttle, sym_of

UNIV = Path("cache/universe/sina_all.parquet")
OUT = Path("cache/bars/sina")
REPORT = Path("cache/bars/collect_report.json")


def load_universe(include_bj: bool = False) -> pd.DataFrame:
    u = pd.read_parquet(UNIV)
    if not include_bj:
        u = u[u["symbol_mkt"] != "bj"]
    return u.reset_index(drop=True)


def already(code: str, adj: str, datalen: int, cache: FetchCache,
            target: pd.Timestamp | None = None) -> bool:
    """该票是否已足够新鲜。

    ★ 这里踩过一个会让增量更新**永远不前进**的坑：
      第一版把新鲜度写成「末端在最近 30 个自然日内」。于是任何在 30 天内更新过的票
      都被跳过——每日任务跑完，面板末日还是老日期，而日志显示"已缓存跳过 5460 只"，
      看起来完全正常。**跳过看起来像成功。**

      正确判据取决于用途：
        · 全量补历史（一次性）：30 天足够，省流量；
        · 每日增量（定时任务）：必须要求末根 K 线 >= **最近交易日**，否则永远差一天。
      所以加 `target` 参数：给了就按它判严格新鲜，没给沿用 30 天宽松判据。
    """
    cov = cache.coverage(code, adj, "sina")
    if cov is None:
        return False
    if target is not None:
        return cov[1] >= target and (cov[1] - cov[0]).days >= datalen * 0.9
    return (cov[1] >= pd.Timestamp.today() - pd.Timedelta(days=30)
            and (cov[1] - cov[0]).days >= datalen * 0.9)


def one(code: str, adj: str, datalen: int, cache: FetchCache) -> dict:
    t0 = time.perf_counter()
    try:
        src = SinaSource(throttle=Throttle(min_interval=0.0))
        df = src.adjusted(code, datalen=datalen, kind=adj)
        cache.save(code, adj, "sina", df)
        return {"code": code, "ok": True, "rows": len(df),
                "start": str(df["date"].min().date()), "end": str(df["date"].max().date()),
                "secs": round(time.perf_counter() - t0, 2)}
    except Exception as exc:  # noqa: BLE001
        return {"code": code, "ok": False, "rows": 0,
                "err": f"{type(exc).__name__}: {exc}",
                "secs": round(time.perf_counter() - t0, 2)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--datalen", type=int, default=2000)
    ap.add_argument("--adj", default="qfq")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--include-bj", action="store_true")
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--skip-existing", action="store_true", default=True)
    ap.add_argument("--target-latest", action="store_true",
                    help="按最近交易日判新鲜度（每日定时任务用这个，否则永远差一天）")
    args = ap.parse_args()

    univ = load_universe(args.include_bj)
    cache = FetchCache(root=OUT)

    if args.report:
        done = [c for c in univ["code"] if cache.coverage(c, args.adj, "sina")]
        print(f"已完成 {len(done)}/{len(univ)} ({len(done)/len(univ):.0%})")
        return

    target = None
    if args.target_latest:
        from .calendar import cn_now, last_closed_trading_day
        target = last_closed_trading_day()
        print(f"目标交易日 {target.date() if target is not None else '未知'}"
              f"（北京 {cn_now():%Y-%m-%d %H:%M}）", flush=True)

    todo = univ["code"].tolist()
    if args.skip_existing:
        todo = [c for c in todo if not already(c, args.adj, args.datalen, cache, target)]
    if args.limit:
        todo = todo[: args.limit]
    n_fresh = len([c for c in univ["code"] if already(c, args.adj, args.datalen, cache, target)])
    print(f"待采集 {len(todo)} 只（全池 {len(univ)} 只，已新鲜跳过 {n_fresh} 只）", flush=True)

    results = []
    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(one, c, args.adj, args.datalen, cache): c for c in todo}
        for i, fut in enumerate(as_completed(futs), 1):
            results.append(fut.result())
            if i % 100 == 0:
                ok = sum(1 for r in results if r["ok"])
                el = time.perf_counter() - t0
                eta = el / i * (len(todo) - i)
                print(f"  {i}/{len(todo)} ok={ok} 用时{el:.0f}s ETA {eta/60:.1f}min", flush=True)

    ok = [r for r in results if r["ok"]]
    bad = [r for r in results if not r["ok"]]
    summary = {
        "total": len(todo), "ok": len(ok), "failed": len(bad),
        "fail_rate": round(len(bad) / max(1, len(todo)), 4),
        "secs": round(time.perf_counter() - t0, 1),
        "rows_median": int(pd.Series([r["rows"] for r in ok]).median()) if ok else 0,
        "errors": {r["code"]: r.get("err") for r in bad[:60]},
    }
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"\n完成 ok={len(ok)} failed={len(bad)} 用时 {summary['secs']}s "
          f"中位行数 {summary['rows_median']}")
    for r in bad[:10]:
        print(f"  {r['code']}: {r.get('err')}")


if __name__ == "__main__":
    main()
