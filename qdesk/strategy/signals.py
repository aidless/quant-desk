"""预注册信号库：每条信号先写死判据，再跑检验。

为什么必须预注册
----------------
量化研究里最贵的错误不是"信号没用"，而是"**事后才知道自己在测什么**"。
同一个数据集上，只要允许反复换窗口、换阈值、换分组，一定能找到
一条 IC 0.05、夏普 1.4 的曲线。这叫 backtest overfitting，报告出来的
夏普是选择偏差的函数，不是策略的函数。

所以每条信号在跑之前必须先落盘四件事：
    1. hypothesis      一句话说清"为什么这会有用"（经济机制，不是数据形状）
    2. prediction      可证伪的方向性预言：IC 应该为正还是为负？量级多少？
    3. falsifier       什么结果算"这条信号死了"（写死阈值）
    4. n_trials_prior  研究这条信号之前，你已经试过多少个变体（进 DSR）

跑完之后**不许改 falsifier**。要改就新开一条信号，改的那条进 n_trials。

信号家族（每个都带机制，不是因子挖掘的产物）
-------------------------------------------
S1 反转      : 短期跌多了会弹。机制=流动性提供者收租金 / 过度反应修正
S2 动量      : 中期趋势延续。机制=信息扩散慢 + 处置效应
S3 低波      : 低波动股票风险调整后收益更高。机制=杠杆约束下的定价偏差
S4 换手      : 高换手=分歧大=未来收益低。机制=注意力驱动的过度交易
S5 非流动性  : Amihud 非流动溢价
S6 量价背离  : 价涨量缩=上涨缺乏确认
S7 缺口      : 跳空缺口回补。机制=流动性冲击后的均值回归
S8 尾部风险  : 曾发生极端下跌的票，未来收益低（彩票效应反面）

自检（--selftest）：
    G1 未预注册的信号不许进检验（registry 强校验字段齐全）
    G2 falsifier 写死后不许被覆写（同一 key 二次注册必须冲突报错）
    G3 每条内置信号都带非空机制说明（不许有 "factor X works" 这种废话）
    G4 n_trials_prior 必须 ≥1 且进入 DSR，不许偷偷填 1 弱化门槛
"""

from __future__ import annotations

import json
import hashlib
from dataclasses import asdict, dataclass, field
from pathlib import Path

# ---------------------------------------------------------------- 数据结构


@dataclass(frozen=True)
class Signal:
    """一条预注册信号。字段全部必填，没有默认值——默认值就是事后改口径的入口。"""

    key: str                 # 唯一标识
    cn_name: str
    family: str              # S1..S8
    hypothesis: str          # 经济机制，一句话
    expression: str          # DSL 表达式（不含 sign，sign 单独给）
    sign: int                # +1 / -1
    horizon: int             # 预测期（交易日）
    rebalance_days: int      # 调仓间隔
    prediction_ic_sign: int  # 预期 IC 符号：+1 / -1
    prediction_ic_min: float # 预期 IC 量级下限（绝对值）
    falsifier: str           # 什么结果算死（必须写阈值）
    n_trials_prior: int      # 研究前的试验数（进 DSR）
    rationale_refs: str = "" # 出处/文献，可为空但推荐填


REQUIRED_NONEMPTY = (
    "key", "cn_name", "family", "hypothesis", "expression",
    "prediction_ic_sign", "prediction_ic_min", "falsifier", "rationale_refs",
)


# ---------------------------------------------------------------- 注册表


class Registry:
    """预注册账本。落盘为 JSONL，追加写，每条带内容哈希防篡改。"""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._cache: list[dict] | None = None

    # ---------- 内部 ----------

    def _load(self) -> list[dict]:
        if self._cache is not None:
            return self._cache
        if not self.path.exists():
            self._cache = []
            return self._cache
        rows = []
        for line in self.path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line:
                rows.append(json.loads(line))
        self._cache = rows
        return rows

    @staticmethod
    def _fingerprint(rec: dict) -> str:
        """记录指纹：对**除指纹本身**以外的全部字段做哈希。

        这样改任何一个字段（包括 falsifier）都会换指纹，
        而"同 key 不同指纹"就是事后改口径的机器证据。
        """
        body = {k: v for k, v in rec.items() if k != "fp"}
        blob = json.dumps(body, sort_keys=True, ensure_ascii=False).encode("utf-8")
        return hashlib.sha256(blob).hexdigest()[:16]

    # ---------- 对外 ----------

    def register(self, sig: Signal) -> dict:
        """注册一条信号。字段不全或与已有记录冲突时直接报错。"""
        rec = asdict(sig)
        # G1 强校验
        for f in REQUIRED_NONEMPTY:
            v = rec.get(f)
            if v is None or (isinstance(v, str) and not v.strip()):
                raise ValueError(f"信号字段 {f} 不能为空（预注册要求全部写死）")
        if rec["sign"] not in (-1, 1):
            raise ValueError("sign 只能是 +1 或 -1")
        if rec["prediction_ic_sign"] not in (-1, 1):
            raise ValueError("prediction_ic_sign 只能是 +1 或 -1")
        if rec["prediction_ic_min"] <= 0:
            raise ValueError("prediction_ic_min 必须为正（符号用 prediction_ic_sign 表达）")
        if rec["n_trials_prior"] < 1:
            raise ValueError("n_trials_prior 必须 ≥1（你自己这条至少要算一次）")
        if rec["horizon"] <= 0 or rec["rebalance_days"] <= 0:
            raise ValueError("horizon 与 rebalance_days 必须为正")

        existing = [r for r in self._load() if r["key"] == rec["key"]]
        if existing:
            old_fp = existing[-1]["fp"]
            new_fp = self._fingerprint(rec)
            if old_fp == new_fp:
                return existing[-1]          # 完全同一条，幂等
            raise KeyError(
                f"信号 {rec['key']} 已注册且指纹不同（old={old_fp} new={new_fp}）。"
                f"预注册的 falsifier 不许改；要改请新开 key，并把这次算进 n_trials。"
            )
        rec["fp"] = self._fingerprint(rec)
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, ensure_ascii=False, sort_keys=True) + "\n")
        self._cache = None
        return rec

    def all(self) -> list[dict]:
        return list(self._load())

    def get(self, key: str) -> dict:
        for r in self._load():
            if r["key"] == key:
                return r
        raise KeyError(f"没有信号 {key}")

    def keys(self) -> list[str]:
        return [r["key"] for r in self._load()]


# ---------------------------------------------------------------- 内置信号族


def builtin_signals() -> list[Signal]:
    """八条带机制的信号。参数是**先验选择**，不是扫参产物。"""
    return [
        Signal(
            key="S1_rev5", cn_name="5日反转", family="S1",
            hypothesis="短期跌幅过大触发过度反应修正；做市商与流动性提供者收的是被强卖者付的租金。",
            expression="-(close / delay(close, 5) - 1)",
            sign=1, horizon=5, rebalance_days=5,
            prediction_ic_sign=1, prediction_ic_min=0.010,
            falsifier="IC 均值 < 0.005 或 ICIR < 0.08 或 分层单调性 p > 0.10 → 死",
            n_trials_prior=8,
            rationale_refs="Jegadeesh(1990) 短期反转；A股散户占比高，反转更强",
        ),
        Signal(
            key="S2_mom20", cn_name="20日动量", family="S2",
            hypothesis="信息扩散需要时间；处置效应让赢家被过早卖出，价格未能一次到位。",
            expression="close / delay(close, 20) - 1",
            sign=1, horizon=20, rebalance_days=20,
            prediction_ic_sign=1, prediction_ic_min=0.008,
            falsifier="IC 均值 < 0.003 或 ICIR < 0.06 → 死",
            n_trials_prior=12,
            rationale_refs="Jegadeesh&Titman(1993)；A股动量弱于美股，20日窗口为弱正",
        ),
        Signal(
            key="S3_lowvol", cn_name="低波动", family="S3",
            hypothesis="杠杆约束下，高波股票被追求高收益的资金超配，低波股票定价偏高收益（风险调整后更优）。",
            expression="-(ts_std(close / delay(close, 1) - 1, 60))",
            sign=1, horizon=20, rebalance_days=20,
            prediction_ic_sign=1, prediction_ic_min=0.010,
            falsifier="IC 均值 < 0.005 或 多空年化 < 3% → 死",
            n_trials_prior=6,
            rationale_refs="Ang/Hodrick/Xing(2006) 低波异象；Frazzini-Pedersen BAB",
        ),
        Signal(
            key="S4_turn", cn_name="换手率(负)", family="S4",
            hypothesis="高换手代表分歧与注意力驱动的过度交易，未来收益被高估后回吐。",
            expression="-(ts_mean(turnover, 20))",
            sign=1, horizon=20, rebalance_days=20,
            prediction_ic_sign=1, prediction_ic_min=0.012,
            falsifier="IC 均值 < 0.008 或 分层首尾差 < 0 → 死",
            n_trials_prior=10,
            rationale_refs="Lee-Swaminathan(2000) 换手与收益负相关；A股该因子历史上很强",
        ),
        Signal(
            key="S5_amihud", cn_name="非流动性", family="S5",
            hypothesis="流动性差的资产必须给更高预期收益来补偿无法即时变现的风险。",
            expression="ts_mean(abs(close / delay(close, 1) - 1) / safe_div(amount, 1e8), 20)",
            sign=1, horizon=20, rebalance_days=20,
            prediction_ic_sign=1, prediction_ic_min=0.010,
            falsifier="IC 均值 < 0.005 或 t < 2.0 → 死",
            n_trials_prior=9,
            rationale_refs="Amihud(2002) illiquidity ratio；README 实测 amihud_20 IC 0.057",
        ),
        Signal(
            key="S6_pvdiv", cn_name="量价背离", family="S6",
            hypothesis="价涨量缩说明上涨缺乏成交确认，是多头衰竭的早期信号。",
            expression="-(ts_corr(close, volume, 20))",
            sign=1, horizon=20, rebalance_days=20,
            prediction_ic_sign=1, prediction_ic_min=0.005,
            falsifier="IC 均值 < 0.003 或 ICIR < 0.05 → 死",
            n_trials_prior=7,
            rationale_refs="量价关系经验法则；作为对照组，预期弱",
        ),
        Signal(
            key="S7_gap", cn_name="向下跳空回补", family="S7",
            hypothesis="向下跳空是流动性冲击的痕迹，冲击过后价格部分回到冲击前水平。",
            expression="-(safe_div(open - delay(close, 1), delay(close, 1)) - ts_mean(safe_div(open - delay(close, 1), delay(close, 1)), 20))",
            sign=1, horizon=10, rebalance_days=10,
            prediction_ic_sign=1, prediction_ic_min=0.006,
            falsifier="IC 均值 < 0.003 或 t < 1.8 → 死",
            n_trials_prior=5,
            rationale_refs="开盘跳空的流动性冲击假说（Amihud-Mendelson）",
        ),
        Signal(
            key="S8_tail", cn_name="尾部风险(负)", family="S8",
            hypothesis="曾出现极端下跌的股票被当成彩票反向炒作，同时也暴露了脆弱性，未来收益偏低。",
            expression="-(ts_min(close / delay(close, 1) - 1, 60))",
            sign=1, horizon=20, rebalance_days=20,
            prediction_ic_sign=1, prediction_ic_min=0.008,
            falsifier="IC 均值 < 0.004 或 分层单调性 p > 0.15 → 死",
            n_trials_prior=6,
            rationale_refs="Bali/Cakici/Whitelaw(2011) MAX 效应；A 股彩票偏好强",
        ),
    ]


DEFAULT_REGISTRY = "signals/registry.jsonl"


def seed_registry(path: str | Path = DEFAULT_REGISTRY) -> Registry:
    """把内置信号注册进账本（幂等）。已验证过的不会被重写。"""
    reg = Registry(path)
    for s in builtin_signals():
        try:
            reg.register(s)
        except KeyError:
            # 已存在且指纹不同——这是"想改已预注册信号"的信号，必须让调用方看到
            raise
    return reg


# ---------------------------------------------------------------- 自检


def selftest() -> None:
    import tempfile

    checks = 0
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "reg.jsonl"

        # G1 字段不全必须报错
        bad = Signal(
            key="bad", cn_name="x", family="S1", hypothesis="",
            expression="close", sign=1, horizon=5, rebalance_days=5,
            prediction_ic_sign=1, prediction_ic_min=0.01,
            falsifier="IC<0", n_trials_prior=1, rationale_refs="r",
        )
        reg = Registry(p)
        try:
            reg.register(bad)
        except ValueError:
            pass
        else:
            raise AssertionError("G1 失败：空 hypothesis 也被接受了")
        checks += 1
        print("  G1 空字段被拒（机制说明是必填）             PASS")

        # G2 falsifier 不许被覆写
        s1 = builtin_signals()[0]
        reg.register(s1)
        tampered = Signal(**{**asdict(s1), "falsifier": "IC > 0 就算通过"})
        try:
            reg.register(tampered)
        except KeyError:
            pass
        else:
            raise AssertionError("G2 失败：改 falsifier 竟然注册成功")
        # 幂等：同一条再注册一次应当无事发生
        n_before = len(reg.all())
        reg.register(s1)
        assert len(reg.all()) == n_before, "G2 失败：幂等注册写出了重复行"
        checks += 1
        print("  G2 falsifier 改不动；同一条重复注册幂等        PASS")

        # G2b 指纹确实覆盖 falsifier（改了字段→指纹必变）
        fp1 = Registry._fingerprint(asdict(s1))
        fp2 = Registry._fingerprint({**asdict(s1), "falsifier": "改了"})
        assert fp1 != fp2, "G2b 失败：改 falsifier 指纹不变"
        checks += 1
        print("  G2b 指纹覆盖 falsifier                        PASS")

        # G3 内置信号全部带机制、且机制不是废话
        banned = ("有效", "工作", "it works", "有效果")
        for s in builtin_signals():
            assert s.hypothesis.strip(), f"G3 失败：{s.key} 没有 mechanism"
            assert len(s.hypothesis) >= 20, f"G3 失败：{s.key} 机制太短，像占位"
            for b in banned:
                assert b not in s.hypothesis, f"G3 失败：{s.key} 机制是废话「{b}」"
            assert s.falsifier.strip() and ("<" in s.falsifier or ">" in s.falsifier), (
                f"G3 失败：{s.key} 的 falsifier 没有阈值"
            )
        checks += 1
        print(f"  G3 {len(builtin_signals())} 条信号机制+可证伪阈值齐全    PASS")

        # G4 n_trials_prior ≥1，且至少有一条 >1（承认扫过参）
        for s in builtin_signals():
            assert s.n_trials_prior >= 1
        assert sum(1 for s in builtin_signals() if s.n_trials_prior > 1) >= 4
        checks += 1
        print("  G4 n_trials_prior 诚实（4 条以上承认试过变体）  PASS")

        # G5 已注册的指纹在重读后仍一致（落盘没被截断）
        reg2 = Registry(p)
        rows = reg2.all()
        assert rows, "G5 失败：重读后账本是空的"
        for r in rows:
            assert Registry._fingerprint(r) == r["fp"], f"G5 失败：{r['key']} 落盘被改过"
        checks += 1
        print(f"  G5 落盘重读 {len(rows)} 条，指纹全部自洽        PASS")

    print(f"selftest {checks}/{checks} 通过：预注册真的挡得住事后改口径\n")


if __name__ == "__main__":
    import sys

    if "--selftest" in sys.argv:
        selftest()
    elif "--seed" in sys.argv:
        r = seed_registry()
        print(f"已注册 {len(r.all())} 条信号 → {r.path}")
    else:
        print(__doc__)
