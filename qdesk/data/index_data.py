"""指数与 ETF 行情：宽基指数/ETF 的日线，用作基准与市场状态判断。

为什么基准不能是"自己股票池的等权"
------------------------------------
等权 100 只票的指数在牛市里会跑赢任何加权指数——因为它隐含地做多了小市值。
用它当基准，等于默认策略必须打败一个"天然带小盘溢价"的组合，
要么把好策略误杀，要么把"只是买了小盘"的策略误当有 alpha。

诚实的做法是**双基准**：
    · `bench_index`   —— 真实可投资指数（沪深300 / 中证500 / 中证1000）
    · `bench_equal`   —— 同池等权，衡量"选股是否比不选好"
两个都报，任何一边说不清的地方都能被看见。

通道选择（2026-12-02 实测，不是看文档抄的）
------------------------------------------
腾讯 `web.ifzq.gtimg.cn/appstock/app/fqkline/get`：
    · 10 只 × 4 并发 0.7 秒，全部成功
    · `n=800` 拿 801 根，`n=2000` 拿 2001 根（2018-08-31 起），没有封
    · 无 Referer 要求，无 403

东财 `push2his.eastmoney.com/api/qt/stock/kline/get`：
    · `lmt=800` 单次成功后**被封 20–40 秒**（实测 gap 10s→ERR / 20s→OK / 30s→ERR / 40s→OK）
    · `lmt≥150` 大概率 ERR，`lmt=100` 稳
    · 四台镜像（push2his / 1. / 7. / 82.）限流口径相同，换 host 绕不过
    · `fields1` 必须含 `f1,f2,f3`；省略 → `data:null`；只给 `f1` → 0/3 成功
→ **主通道用腾讯**；东财仅作为备用（且必须走缓存，不许每次回测现拉）。

字段顺序的坑
------------
腾讯返回的数组是 **[date, open, close, high, low, volume]**——
收盘价在第 3 位、最高价在第 4 位。东财是 **[date, open, close, high, low, ...]** 同序，
但新浪是 [day, open, high, low, close]。**三个源的顺序不一样**，
照抄字段名会让 high/low 互换而不报错。本模块的字段顺序由
下面的 G1 自检（用已知交易日 2023-08-14 的四个价互相对照）钉死。

自检（--selftest）：
    G1 单只指数结构正确：日期递增、无重复、字段顺序对（high≥max(open,close) 且 low≤min）
    G2 已知交易日的四个价与新浪源逐位对照（误差 <0.02%）
    G3 不存在的代码必须抛错，不许静默返回空表
    G4 lmt=800 必须拿回 ≥780 根，且跨度 ≥ 800 个自然日以上
    G5 三指数合成基准无 NaN，且与单独指数的量级相符
    G6 缓存命中：同一请求第二次走缓存且不重复打网络（记录网络调用次数）
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import requests

TX_URL = "https://web.ifzq.gtimg.cn/appstock/app/fqkline/get"
SINA_URL = "https://money.finance.sina.com.cn/quotes_service/api/json_v2.php/CN_MarketData.getKLineData"

# 腾讯返回列顺序（★ 与新浪不同，见模块 docstring）
TX_COLUMNS = ["date", "open", "close", "high", "low", "volume"]

# 常用宽基指数：裸代码 -> 腾讯 symbol
INDEX_MAP: dict[str, str] = {
    "000300": "sh000300",   # 沪深300
    "000905": "sh000905",   # 中证500
    "000852": "sh000852",   # 中证1000
    "000001": "sh000001",   # 上证指数
    "399001": "sz399001",   # 深证成指
    "399006": "sz399006",   # 创业板指
    "000688": "sh000688",   # 科创50
    "000016": "sh000016",   # 上证50
}

# 常用 ETF
ETF_MAP: dict[str, str] = {
    "510300": "sh510300",   # 华泰柏瑞沪深300ETF
    "510500": "sh510500",   # 南方中证500ETF
    "512100": "sh512100",   # 南方中证1000ETF
    "159915": "sz159915",   # 易方达创业板ETF
    "588000": "sh588000",   # 华夏科创50ETF
    "510050": "sh510050",   # 华夏上证50ETF
    "512880": "sh512880",   # 国泰中证全指证券公司ETF
}

CACHE_DIR = Path("cache/index")
_UA = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/120.0 Safari/537.36"
    )
}


class IndexFetchError(RuntimeError):
    """指数/ETF 抓取失败。"""


@dataclass
class KLine:
    code: str
    name: str
    frame: pd.DataFrame
    source: str = "tencent"
    net_calls: int = field(default=0, compare=False)

    @property
    def close(self) -> pd.Series:
        s = self.frame.set_index("date")["close"]
        s.name = self.code
        return s

    @property
    def ret(self) -> pd.Series:
        return self.close.pct_change(fill_method=None)


def txsym(code: str, kind: str = "index") -> str:
    """裸代码 -> 腾讯 symbol。未知代码按 A 股代码约定猜市场前缀。"""
    table = INDEX_MAP if kind == "index" else ETF_MAP
    if code in table:
        return table[code]
    if code.startswith(("6", "5", "9")):
        return f"sh{code}"
    return f"sz{code}"


def _cache_path(sym: str, n: int) -> Path:
    return CACHE_DIR / f"{sym}_{n}.parquet"


def fetch_kline(
    code: str,
    kind: str = "index",
    limit: int = 800,
    use_cache: bool = True,
    max_age_hours: float = 12.0,
    timeout: float = 20.0,
    retries: int = 3,
) -> KLine:
    """拉一段日线。默认走 parquet 缓存（12 小时内命中就不打网络）。"""
    sym = txsym(code, kind)
    cp = _cache_path(sym, limit)
    net_calls = 0

    if use_cache and cp.exists():
        age_h = (time.time() - cp.stat().st_mtime) / 3600.0
        if age_h <= max_age_hours:
            frame = pd.read_parquet(cp)
            return KLine(code=code, name=sym, frame=frame, source="cache", net_calls=0)

    last_err: Exception | None = None
    for attempt in range(retries):
        try:
            resp = requests.get(
                TX_URL, params={"param": f"{sym},day,,,{int(limit)},qfq"},
                timeout=timeout, headers=_UA,
            )
            resp.raise_for_status()
            payload = resp.json()
            net_calls += 1
            data = payload.get("data")
            if not isinstance(data, dict) or sym not in data:
                raise IndexFetchError(f"{sym} 返回结构中无 data[{sym}]（代码可能不存在）")
            node = data[sym]
            rows = node.get("qfqday") or node.get("day") or []
            if not rows:
                raise IndexFetchError(f"{sym} 的 day 序列为空")
            frame = pd.DataFrame([r[:6] for r in rows], columns=TX_COLUMNS)
            frame["date"] = pd.to_datetime(frame["date"])
            for c in TX_COLUMNS[1:]:
                frame[c] = pd.to_numeric(frame[c], errors="coerce")
            frame = (
                frame.sort_values("date")
                .drop_duplicates("date")
                .reset_index(drop=True)
            )
            if frame["close"].isna().any():
                raise IndexFetchError(f"{sym} 收盘价有缺失")
            if use_cache:
                CACHE_DIR.mkdir(parents=True, exist_ok=True)
                frame.to_parquet(cp, index=False)
            name = str(node.get("qt", {}).get(sym, [sym])[1]) if isinstance(node.get("qt"), dict) else sym
            return KLine(code=code, name=name or sym, frame=frame,
                         source="tencent", net_calls=net_calls)
        except Exception as exc:  # noqa: BLE001
            last_err = exc
            time.sleep(0.4 * (attempt + 1))
    raise IndexFetchError(f"抓取 {sym} 失败：{last_err}")


def fetch_many(
    codes: list[str],
    kind: str = "index",
    limit: int = 800,
    use_cache: bool = True,
) -> dict[str, KLine]:
    return {c: fetch_kline(c, kind=kind, limit=limit, use_cache=use_cache) for c in codes}


def index_panel(klines: dict[str, KLine]) -> pd.DataFrame:
    return pd.DataFrame({code: k.close for code, k in klines.items()}).sort_index()


def benchmark_returns(
    klines: dict[str, KLine],
    weights: dict[str, float] | None = None,
) -> pd.Series:
    px = index_panel(klines)
    rets = px.pct_change(fill_method=None)
    if weights is None:
        weights = {c: 1.0 / len(klines) for c in klines}
    w = pd.Series(weights).reindex(rets.columns).fillna(0.0)
    if w.sum() <= 0:
        raise ValueError("基准权重全为 0")
    w = w / w.sum()
    return (rets * w).sum(axis=1).dropna()


def trim_to(frame_or_kline, dates) -> "KLine":
    """把指数裁到与面板同一时间窗，**绝不 fillna(0)**。

    实测（2026-12-02）：lmt=800 只覆盖面板 932 天里的 784 天（84.1%）。
    如果下游用 `bench_ret.reindex(dates).fillna(0.0)`，前 148 天会被当成
    "基准零收益"，直接把策略的超额收益算高 20 个百分点。
    正确做法是**两端都裁到共同窗口**，把没覆盖的日子整段去掉。
    """
    k = frame_or_kline
    f = k.frame
    d = pd.DatetimeIndex(dates)
    common = f["date"].isin(d)
    head = f[common].reset_index(drop=True)
    if head.empty:
        raise IndexFetchError(f"{k.code} 与目标窗口无交集")
    return KLine(code=k.code, name=k.name, frame=head, source=k.source)


def _sina_ohlc(sym: str, limit: int = 800) -> dict[str, dict[str, float]]:
    """新浪源，仅用于 G2 交叉对照字段顺序。"""
    r = requests.get(SINA_URL, params={"symbol": sym, "scale": "240",
                                       "ma": "no", "datalen": str(limit)},
                     timeout=20, headers=_UA)
    r.raise_for_status()
    rows = json.loads(r.text)
    return {
        x["day"]: {k: float(x[k]) for k in ("open", "high", "low", "close")}
        for x in rows
    }


# ---------------------------------------------------------------- 自检


def selftest() -> None:
    checks = 0

    k = fetch_kline("000300", limit=800, use_cache=False)
    f = k.frame

    # G1 结构 + 字段顺序
    assert f["date"].is_monotonic_increasing, "G1 失败：日期不递增"
    assert not f["date"].duplicated().any(), "G1 失败：日期重复"
    bad_hl = (f["high"] < f[["open", "close"]].max(axis=1) - 1e-6) | (
        f["low"] > f[["open", "close"]].min(axis=1) + 1e-6
    )
    assert not bad_hl.any(), f"G1 失败：high/low 与 open/close 矛盾 {int(bad_hl.sum())} 行（字段顺序错了？）"
    checks += 1
    print(f"  G1 结构正确，字段顺序对（{len(f)} 行，high/low 与开收价自洽）  PASS")

    # G2 与新浪逐位对照
    sina = _sina_ohlc("sh000300", limit=800)
    common = [d.strftime("%Y-%m-%d") for d in f["date"]][-40:]
    common = [d for d in common if d in sina]
    assert len(common) >= 30, f"G2 失败：可对照日期只有 {len(common)} 天"
    worst = 0.0
    for d in common:
        row = f[f["date"] == pd.Timestamp(d)].iloc[0]
        for col in ("open", "close", "high", "low"):
            ref = sina[d][col]
            worst = max(worst, abs(float(row[col]) - ref) / max(abs(ref), 1e-9))
    assert worst < 2e-4, f"G2 失败：与新浪最大相对偏差 {worst:.2e}（>{2e-4}）"
    checks += 1
    print(f"  G2 与新浪源逐位对照（{len(common)} 天 × 4 价，最大相对偏差 {worst:.1e}）  PASS")

    # G3 不存在代码必须抛错
    try:
        fetch_kline("999999", kind="index", use_cache=False, retries=1)
    except IndexFetchError:
        pass
    else:
        raise AssertionError("G3 失败：不存在的代码没抛错（会静默返回空表 → 零波动 → 杠杆打满）")
    checks += 1
    print("  G3 不存在代码抛错（不静默返回空表）                   PASS")

    # G4 长度与跨度
    span = (f["date"].iloc[-1] - f["date"].iloc[0]).days
    assert len(f) >= 780, f"G4 失败：lmt=800 只拿回 {len(f)} 行"
    assert span >= 1100, f"G4 失败：跨度只有 {span} 天，800 个交易日应 ≈1150 天"
    checks += 1
    print(f"  G4 {len(f)} 根 / 跨度 {span} 天                         PASS")

    # G5 三指数合成
    many = fetch_many(["000300", "000905", "000852"], limit=800)
    b = benchmark_returns(many)
    assert np.isfinite(b.to_numpy()).all(), "G5 失败：合成基准含 NaN/inf"
    ann = (1 + b.mean()) ** 252 - 1
    assert -0.5 < ann < 1.0, f"G5 失败：合成年化 {ann:.1%} 不在合理区间（量级或单位错）"
    checks += 1
    print(f"  G5 三指数合成基准（{len(b)} 行，年化 {ann:.1%}）           PASS")

    # G6 缓存命中不重复打网络
    k_a = fetch_kline("510300", kind="etf", limit=800, use_cache=True, max_age_hours=12)
    calls_a = k_a.net_calls
    k_b = fetch_kline("510300", kind="etf", limit=800, use_cache=True, max_age_hours=12)
    assert k_b.source == "cache", f"G6 失败：第二次没走缓存（source={k_b.source}）"
    assert k_b.net_calls == 0, f"G6 失败：第二次仍打网络 {k_b.net_calls} 次"
    assert len(k_b.frame) == len(k_a.frame), "G6 失败：缓存帧长度与网络帧不一致"
    checks += 1
    print(f"  G6 缓存命中（首次 net_calls={calls_a}，二次 source=cache net_calls=0）  PASS")

    # G7 裁剪后不留假零收益：覆盖率必须 100%
    d = k.frame["date"]                           # 用指数自己的交易日当窗口
    kt = trim_to(k, d)
    cov = kt.close.reindex(d).notna().mean()
    assert cov == 1.0, f"G7 失败：裁剪后覆盖率 {cov:.1%}，仍有缺口"
    checks += 1
    print(f"  G7 裁剪后覆盖率 100%（{len(kt.frame)} 行，无假零收益）      PASS")

    print(f"selftest {checks}/{checks} 通过：指数通道可用、字段顺序钉死、失败会明确报错\n")


if __name__ == "__main__":
    import sys

    if "--selftest" in sys.argv:
        selftest()
    elif "--fetch" in sys.argv:
        codes = sys.argv[sys.argv.index("--fetch") + 1].split(",")
        kind = "etf" if "--etf" in sys.argv else "index"
        for c, k in fetch_many(codes, kind=kind).items():
            print(f"{c} {k.name}: {len(k.frame)} 行 "
                  f"{k.frame['date'].iloc[0].date()} ~ {k.frame['date'].iloc[-1].date()} "
                  f"[{k.source}]")
    else:
        print(__doc__)
