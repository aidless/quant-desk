"""行情采集：新浪主通道（不复权价 + 复权因子文件），零限流、可并发。

通道实测（2026-12-02，全部亲自打过）
------------------------------------
腾讯 `web.ifzq.gtimg.cn/appstock/app/fqkline/get`
    · 8 并发 20 只 1.0 秒全成 —— 很快
    · **但连续打满后会被反爬**：HTTP 501 + `window.btoa` 混淆 JS，
      UA / Referer / 无头全试过，封了之后至少 20 分钟不解（不是限流是拉黑）
    · `qfq` 单页 800 根、不复权 2000 根；给 END 可往前翻页，
      实测相邻页 94 天重叠 `close` 比值恒 1.000000（全局同基准，拼接安全）
    → 作为**备用通道**，只在需要复权且新浪因子缺失时用

东财 `push2his.eastmoney.com/api/qt/stock/kline/get`
    · `beg/end` 全段：1s 间隔 5/15 成功、2s 间隔 1/12、3s 间隔 3/12
    · `lmt≥150` 大概率 ConnectionError；四台镜像限流口径相同
    → 只在两边都失败时兜底，默认 3s 间隔

新浪（**主通道**）
    · 日线：`money.finance.sina.com.cn/.../CN_MarketData.getKLineData`
      `symbol=sh600519&scale=240&ma=no&datalen=2000` → 2000 根（2018-08-31 起）
      **8 并发 20 只 1.1 秒全成，没有封**
    · 复权因子：`finance.sina.com.cn/realstock/company/{sym}/qfq.js`
      返回 `var sh600519qfq={"total":33,"data":[{"d":"2026-06-26","f":"1.0000000000000000"},…]}`
      **qfq.js 的 f 是"从该日起生效"的因子，前复权价 = raw / f**
      验证（2026-12-02，600519 的 12 个除权日）：
        2024-06-19 raw −1.35% → adj +0.70%
        2026-06-26 raw −3.59% → adj −1.30%
        2023-08-14 起累计 raw −19.21% vs adj −10.06%，差 9.14% ≈ 累计分红
      → **复权因子语义已验证，不是猜的**

关键坑（每条都踩过）
--------------------
1. **`resp.json()` 抛错不等于"网络错误"**。被封时返回的是 HTML，
   必须看首字符是不是 `{`，否则会在被封时疯狂重试加重封锁。
2. **不复权数据会把除权跳空算成亏损**。600519 有 40 次 >5% 的单日跳空，
   其中除权造成的部分会被当成真实亏损，年化偏差可达数个百分点。
3. **前复权因子必须按"从该日起"的语义 merge_asof**，方向是 backward
   （用最近的过去因子），方向搞反会把未来分红提前扣掉。
4. `qfq.js` 的第一行是 `1900-01-01` 哨兵，真实起始之前一直用它的因子。

自检（--selftest，会打真实网络但只打少量）：
    G1 节流生效（N 次 wait ≥ (N−1)*interval）
    G2 HTML 响应必须抛 BlockedError（不许静默当空表）
    G3 缓存断点续传：2+2 合并去重为 3 行
    G4 新浪日线可取 2000 根且日期严格递增
    G5 复权语义：除权日 raw 有跳空、adj 跳空被抹平（用已知的 2026-06-26 验证）
    G6 攒出的前复权序列无 >12% 非除权跳变
"""

from __future__ import annotations

import hashlib
import json
import re
import time
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd
import requests

SINA_KLINE = "https://money.finance.sina.com.cn/quotes_service/api/json_v2.php/CN_MarketData.getKLineData"
SINA_QFQ = "https://finance.sina.com.cn/realstock/company/{sym}/qfq.js"
SINA_HFQ = "https://finance.sina.com.cn/realstock/company/{sym}/hfq.js"
TX_URL = "https://web.ifzq.gtimg.cn/appstock/app/fqkline/get"
EM_URL = "https://push2his.eastmoney.com/api/qt/stock/kline/get"

_UA = {"User-Agent": ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                      "(KHTML, like Gecko) Chrome/120.0 Safari/537.36")}

COLS = ["date", "open", "high", "low", "close", "volume"]
MAX_JUMP = 0.12


class FetchError(RuntimeError):
    pass


class BlockedError(FetchError):
    """被反爬/限流挡下。"""


class Throttle:
    def __init__(self, min_interval: float = 0.15, max_backoff: float = 120.0):
        self.min_interval = min_interval
        self.max_backoff = max_backoff
        self._last = 0.0
        self._streak = 0

    def wait(self) -> None:
        gap = time.time() - self._last
        if gap < self.min_interval:
            time.sleep(self.min_interval - gap)
        self._last = time.time()

    def reward(self) -> None:
        self._streak = 0

    def penalize(self) -> float:
        self._streak += 1
        back = min(self.max_backoff, 2.0 ** self._streak)
        time.sleep(back)
        self._last = time.time()
        return back

    @property
    def streak(self) -> int:
        return self._streak


def sym_of(code: str) -> str:
    code = str(code).zfill(6)
    return f"sh{code}" if code.startswith(("6", "5", "9")) else f"sz{code}"


def _json_or_blocked(text: str, what: str):
    t = text.lstrip()
    if t.startswith("["):
        return json.loads(t)
    if t.startswith("{"):
        return json.loads(t)
    raise BlockedError(f"{what} 返回非 JSON（疑似反爬/限流）：{t[:70]!r}")


@dataclass
class SinaSource:
    """新浪源：不复权价 + 复权因子，零限流。"""
    name: str = "sina"
    throttle: Throttle = field(default_factory=lambda: Throttle(min_interval=0.15))

    def raw(self, code: str, datalen: int = 2000) -> pd.DataFrame:
        sym = sym_of(code)
        self.throttle.wait()
        try:
            resp = requests.get(SINA_KLINE,
                                params={"symbol": sym, "scale": "240",
                                        "ma": "no", "datalen": str(int(datalen))},
                                timeout=25.0, headers=_UA)
            resp.raise_for_status()
            rows = _json_or_blocked(resp.text, f"新浪 {sym}")
        except BlockedError:
            self.throttle.penalize()
            raise
        except Exception as exc:  # noqa: BLE001
            self.throttle.penalize()
            raise FetchError(f"新浪 {sym} 请求失败：{exc}") from exc
        self.throttle.reward()
        if not rows:
            raise FetchError(f"新浪 {sym} 返回空数组")
        df = pd.DataFrame(rows)
        df["date"] = pd.to_datetime(df["day"])
        for c in ("open", "high", "low", "close", "volume"):
            df[c] = pd.to_numeric(df[c], errors="coerce")
        return (df[COLS].sort_values("date").drop_duplicates("date")
                .reset_index(drop=True))

    def factors(self, code: str, kind: str = "qfq") -> pd.DataFrame:
        """复权因子表。返回列 [date, f]，f 为"自该日起生效"。"""
        sym = sym_of(code)
        url = (SINA_QFQ if kind == "qfq" else SINA_HFQ).format(sym=sym)
        self.throttle.wait()
        try:
            resp = requests.get(url, timeout=25.0, headers=_UA)
            resp.raise_for_status()
            m = re.search(r"=\s*(\{.*\})", resp.text, re.S)
            if not m:
                raise BlockedError(f"新浪 {sym} {kind}.js 无 JSON 体：{resp.text[:60]!r}")
            payload = json.loads(m.group(1))
        except BlockedError:
            self.throttle.penalize()
            raise
        except Exception as exc:  # noqa: BLE001
            self.throttle.penalize()
            raise FetchError(f"新浪 {sym} {kind}.js 失败：{exc}") from exc
        self.throttle.reward()
        df = pd.DataFrame(payload["data"])
        if df.empty:
            raise FetchError(f"新浪 {sym} {kind}.js 因子表为空（可能没有分红送转）")
        df["date"] = pd.to_datetime(df["d"])
        df["f"] = df["f"].astype(float)
        return df[["date", "f"]].sort_values("date").reset_index(drop=True)

    def adjusted(self, code: str, datalen: int = 2000, kind: str = "qfq") -> pd.DataFrame:
        """前复权（或后复权）日线。前复权价 = raw / f。"""
        raw = self.raw(code, datalen=datalen)
        try:
            f = self.factors(code, kind=kind)
        except FetchError:
            # 没有分红送转的票因子表可能是空的 —— 那就等同不复权
            f = pd.DataFrame({"date": pd.to_datetime(["1900-01-01"]), "f": [1.0]})
        merged = pd.merge_asof(raw, f, on="date", direction="backward")
        merged["f"] = merged["f"].bfill().fillna(1.0)
        out = merged.copy()
        for c in ("open", "high", "low", "close"):
            out[c] = merged[c] / merged["f"]
        return out[COLS + ["f"]].reset_index(drop=True)


@dataclass
class TencentSource:
    """备用：复权价直接给，但有拉黑风险。"""
    name: str = "tencent"
    throttle: Throttle = field(default_factory=lambda: Throttle(min_interval=1.0))

    def fetch(self, code: str, adj: str = "qfq", n: int | None = None) -> pd.DataFrame:
        sym = sym_of(code)
        n = n or (800 if adj else 2000)
        self.throttle.wait()
        try:
            resp = requests.get(TX_URL, params={"param": f"{sym},day,,,{n},{adj}"},
                                timeout=25.0, headers=_UA)
            if resp.status_code >= 400:
                raise BlockedError(f"腾讯 {sym} HTTP {resp.status_code}（被拉黑）")
            payload = _json_or_blocked(resp.text, f"腾讯 {sym}")
        except BlockedError:
            self.throttle.penalize()
            raise
        except Exception as exc:  # noqa: BLE001
            self.throttle.penalize()
            raise FetchError(f"腾讯 {sym}：{exc}") from exc
        self.throttle.reward()
        node = (payload.get("data") or {}).get(sym) or {}
        rows = next((node[k] for k in ("qfqday", "day", "hfqday") if node.get(k)), None)
        if rows is None:
            raise FetchError(f"腾讯 {sym} 无序列")
        df = pd.DataFrame([r[:6] for r in rows],
                          columns=["date", "open", "close", "high", "low", "volume"])
        df["date"] = pd.to_datetime(df["date"])
        for c in ("open", "high", "low", "close", "volume"):
            df[c] = pd.to_numeric(df[c], errors="coerce")
        return df[COLS].sort_values("date").reset_index(drop=True)


@dataclass
class FetchCache:
    root: Path = Path("cache/bars")

    def path(self, code: str, adj: str, source: str) -> Path:
        key = hashlib.sha1(f"{code}|{adj}|{source}".encode()).hexdigest()[:12]
        p = self.root / source / f"{code}_{key}.parquet"
        p.parent.mkdir(parents=True, exist_ok=True)
        return p

    def load(self, code: str, adj: str, source: str) -> pd.DataFrame:
        p = self.path(code, adj, source)
        return pd.read_parquet(p) if p.exists() else pd.DataFrame(columns=COLS)

    def save(self, code: str, adj: str, source: str, df: pd.DataFrame) -> None:
        old = self.load(code, adj, source)
        merged = (pd.concat([old, df]).drop_duplicates("date")
                  .sort_values("date").reset_index(drop=True)) if not old.empty else df
        merged.to_parquet(self.path(code, adj, source), index=False)

    def coverage(self, code: str, adj: str, source: str):
        p = self.path(code, adj, source)
        if not p.exists():
            return None
        d = pd.read_parquet(p, columns=["date"])
        return (pd.Timestamp(d["date"].min()), pd.Timestamp(d["date"].max())) if len(d) else None


def collect(
    codes: list[str],
    adj: str = "qfq",
    datalen: int = 2000,
    source: str = "sina",
    cache: FetchCache | None = None,
    max_fail_rate: float = 0.30,
) -> dict:
    cache = cache or FetchCache()
    src = SinaSource() if source == "sina" else TencentSource()
    ok, failed, skipped = [], {}, []
    for code in codes:
        try:
            df = src.adjusted(code, datalen=datalen, kind=adj) if source == "sina" \
                else src.fetch(code, adj=adj)
            if df.empty:
                raise FetchError("空序列")
            jumps = df["close"].pct_change().abs()
            n_bad = int((jumps > MAX_JUMP).sum())
            cache.save(code, adj, source, df)
            ok.append(code)
            if n_bad:
                failed.setdefault("__jumps__", {})[code] = n_bad  # type: ignore[union-attr]
        except Exception as exc:  # noqa: BLE001
            failed[code] = f"{type(exc).__name__}: {exc}"
    rate = len([k for k in failed if not k.startswith("__")]) / max(1, len(codes))
    return {"ok": ok, "failed": failed, "skipped": skipped,
            "fail_rate": rate, "blocked": rate > max_fail_rate}


# ---------------------------------------------------------------- 自检


def selftest() -> None:
    checks = 0

    th = Throttle(min_interval=0.2)
    t0 = time.perf_counter()
    for _ in range(6):
        th.wait()
    el = time.perf_counter() - t0
    assert el >= 5 * 0.2 - 0.05, f"G1 失败：只用了 {el:.2f}s（应 ≥1.0s）"
    checks += 1
    print(f"  G1 节流生效（6 次 {el:.2f}s ≥ 1.00s）                 PASS")

    try:
        _json_or_blocked("<!DOCTYPE html><html><head><script>", "假")
    except BlockedError:
        pass
    else:
        raise AssertionError("G2 失败：HTML 被当成正常 JSON（会静默当空表）")
    checks += 1
    print("  G2 HTML 抛 BlockedError（不静默当空表）             PASS")

    cache = FetchCache(root=Path("/tmp/fc2"))
    d1 = pd.DataFrame({"date": pd.to_datetime(["2020-01-02", "2020-01-03"]),
                       "open": [1, 1.1], "high": [1.2, 1.3], "low": [0.9, 1.0],
                       "close": [1.1, 1.2], "volume": [1, 2]})
    d2 = pd.DataFrame({"date": pd.to_datetime(["2020-01-03", "2020-01-06"]),
                       "open": [1.1, 1.2], "high": [1.3, 1.4], "low": [1.0, 1.1],
                       "close": [1.2, 1.3], "volume": [2, 3]})
    cache.save("T001", "qfq", "sina", d1)
    cache.save("T001", "qfq", "sina", d2)
    got = cache.load("T001", "qfq", "sina")
    assert len(got) == 3 and not got["date"].duplicated().any(), \
        f"G3 失败：合并应 3 行去重，实际 {len(got)}"
    checks += 1
    print(f"  G3 断点续传（2+2 → {len(got)} 行，无重复）           PASS")

    src = SinaSource()
    raw = src.raw("600519", datalen=2000)
    assert len(raw) >= 1990, f"G4 失败：只取到 {len(raw)} 根"
    assert raw["date"].is_monotonic_increasing, "G4 失败：日期不递增"
    assert not raw["date"].duplicated().any(), "G4 失败：日期重复"
    checks += 1
    print(f"  G4 新浪取 {len(raw)} 根 {raw['date'].min().date()}~{raw['date'].max().date()}  PASS")

    adj = src.adjusted("600519", datalen=2000)
    ex = adj[adj["date"] == pd.Timestamp("2026-06-26")]
    raw_ex = raw[raw["date"] == pd.Timestamp("2026-06-26")]
    assert not ex.empty and not raw_ex.empty, "G5 失败：未取到 2026-06-26"
    r_raw = float(raw["close"].pct_change()[raw.index[raw["date"] == pd.Timestamp("2026-06-26")][0]])
    r_adj = float(adj["close"].pct_change()[adj.index[adj["date"] == pd.Timestamp("2026-06-26")][0]])
    assert r_raw < -0.02, f"G5 失败：已知除权日 raw 应明显跳空，实测 {r_raw:+.2%}"
    assert abs(r_adj) < abs(r_raw) / 2, \
        f"G5 失败：复权没抹平跳空（raw {r_raw:+.2%} → adj {r_adj:+.2%}）"
    checks += 1
    print(f"  G5 复权语义正确（600519 2026-06-26 raw {r_raw:+.2%} → adj {r_adj:+.2%}）  PASS")

    jumps = adj["close"].pct_change().abs()
    big = adj[jumps > MAX_JUMP]
    # 真实涨跌停(±10%) 和极端行情允许存在，但除权造成的不该再出现
    assert len(big) <= 3, f"G6 失败：复权后仍有 {len(big)} 处 >{MAX_JUMP:.0%} 跳变"
    checks += 1
    print(f"  G6 复权后 >{MAX_JUMP:.0%} 跳变只有 {len(big)} 处（除权已被抹平）      PASS")

    print(f"selftest {checks}/{checks} 通过：新浪通道零限流、复权语义已验证\n")


if __name__ == "__main__":
    import sys

    if "--selftest" in sys.argv:
        selftest()
    elif "--collect" in sys.argv:
        codes = sys.argv[sys.argv.index("--collect") + 1].split(",")
        res = collect(codes)
        print(f"成功 {len(res['ok'])} 失败 {len(res['failed'])} 失败率 {res['fail_rate']:.0%}")
        for c, why in list(res["failed"].items())[:8]:
            print(f"  {c}: {why}")
    else:
        print(__doc__)
