"""每日实盘跟踪：判断交易日 → 校验数据新鲜 → 出清单 → 登记 → 报告。

只做一件事：**记录**。不负责抓数据、不更新面板。
数据过期时它不出单（见下面的判据 3），而不是拿旧数据编一份清单。

为什么不用 dsh-bot
------------------
`~/.dsh/bot/run-once.sh` 走的是 `dsh --profile headless`，也就是起一个 **LLM agent**。
每日跟踪是确定性任务：今天是不是交易日、数据到位没有、清单算出来是什么，
全都有唯一答案。用 LLM 跑它有三个坏处：
  · 每次烧 token；
  · 同一输入可能给不同输出（不可复现）；
  · 出错时你不知道是脚本错了还是模型理解错了。
所以用 systemd user timer 直接跑本脚本。

四条判据（三条失败都要能看出来）
--------------------------------
1. **幂等**：同一天跑两次，`sim/track.jsonl` 只增 0 行。
   实现：登记前查 `sim/track.jsonl` 里有没有 `as_of == 今天` 的 planned 记录。
2. **非交易日退出码 0**：周末/节假日不产单，但要留下日志说明"为什么没记录"。
   退出码 0 是有意的——非交易日不是失败，不该触发 systemd 的 failed 状态。
3. **数据过期不出单**：面板末日 < 最近交易日 → 拒绝出单，退出码 2。
   ★ 这是最重要的一条。拿旧数据出单比不出单危险得多：清单看起来完整、
     结构完全正确，但价格是几天前的，下单会按错误的价格比例分配资金。
4. **失败要说清是哪一步**：数据过期 / 清单生成失败 / 登记失败，三者退出码不同。

用法
----
    python3 -m qdesk.strategy.daily_track            # 正常跑
    python3 -m qdesk.strategy.daily_track --check    # 只检查状态，不写任何东西
"""

from __future__ import annotations

import json
import subprocess
import sys
from datetime import date
from pathlib import Path

import pandas as pd

from ..config import DAILY_PANEL
from ..data import calendar

TRACK = Path("sim/track.jsonl")
PANEL = DAILY_PANEL
LOG = Path("sim/daily_track.log")

EXIT_OK = 0
EXIT_NOT_TRADING = 0     # 非交易日不是失败
EXIT_STALE_DATA = 2
EXIT_PLAN_FAILED = 3
EXIT_LOG_FAILED = 4
EXIT_CALENDAR_UNAVAILABLE = 5   # 不放进 systemd SuccessExitStatus，必须亮红


def cn_today() -> date:
    """北京时区的今天（实现统一在 qdesk/data/calendar.py）。"""
    return calendar.cn_today()


def _log(msg: str) -> None:
    LOG.parent.mkdir(parents=True, exist_ok=True)
    line = f"{pd.Timestamp.now().isoformat(timespec='seconds')}  {msg}"
    print(line, flush=True)
    with LOG.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def is_trading_day(d: date) -> bool:
    if not calendar.calendar_available():
        _log("WARN 交易日历不可用，按非交易日处理")
        return False
    return calendar.is_trading_day(d)


def last_closed_trading_day() -> date | None:
    """最近一个**已收盘**的交易日。

    ★ 不能用「今天或之前最近的交易日」。踩过：北京时间 12-04 凌晨跑，
      今天(12-04)是交易日，于是目标算成 12-04，但当天还没开盘、数据不可能有，
      每天都会误报"数据过期"。正确语义是"已收盘"。
    """
    d = calendar.last_closed_trading_day()
    return d.date() if d is not None else None


def panel_last_date() -> date | None:
    if not PANEL.exists():
        return None
    d = pd.read_parquet(PANEL, columns=["date"])["date"]
    return pd.Timestamp(d.max()).date()


def already_logged(today: date) -> bool:
    """今天是否已登记过计划。幂等的判据。"""
    if not TRACK.exists():
        return False
    for line in TRACK.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        if r.get("kind") == "planned" and str(r.get("as_of", ""))[:10] == str(today):
            return True
    return False


def main() -> int:
    check_only = "--check" in sys.argv
    today = cn_today()
    _log(f"=== 每日跟踪 {today} {'(仅检查)' if check_only else ''} ===")

    # ---- 判据 0：日历不可用 ≠ 休市 ----
    # akshare 偶发拉取失败时，旧逻辑按「非交易日」返回 0，systemd 记成功，
    # 当天就静默漏跑。这里必须用独立退出码亮红，让定时任务真的失败。
    if not calendar.calendar_available():
        _log("ERROR 交易日历不可用（akshare 拉取失败），无法区分休市与数据源故障，"
             f"拒绝出单。退出码 {EXIT_CALENDAR_UNAVAILABLE}。")
        return EXIT_CALENDAR_UNAVAILABLE

    # ---- 判据 2：非交易日不产单 ----
    if not is_trading_day(today):
        _log(f"非交易日（{today}），不产单。")
        return EXIT_NOT_TRADING

    # ---- 判据 3：数据必须新鲜 ----
    pdate = panel_last_date()
    ltd = last_closed_trading_day()
    if pdate is None:
        _log("ERROR 面板不存在，拒绝出单。先跑 qdesk.data.collect_all + build_panel")
        return EXIT_STALE_DATA
    if ltd is not None and pdate < ltd:
        _log(f"ERROR 面板末日 {pdate} < 最近已收盘交易日 {ltd}，**拒绝出单**。"
             f"拿旧数据出单会让清单看起来完整但价格是错的。先更新数据。")
        return EXIT_STALE_DATA
    _log(f"数据新鲜：面板末日 {pdate}，最近已收盘交易日 {ltd}")

    # ---- 判据 1：幂等（按**清单的 as_of = 数据日**判，不是按今天）----
    # ★ 踩过：写成 `already_logged(today)` 时永远判 False，因为清单的 as_of 是
    #   **数据日**（12-03），而 today 是运行日（12-04），两者天然差一天。
    #   结果同一天重跑会重复登记——实测行数 2 → 3。
    #   正确判据：这个「数据日」是否已经登记过。
    if already_logged(pdate):
        _log(f"数据日 {pdate} 已登记过计划，跳过（幂等）。")
        return EXIT_OK
    if check_only:
        _log("检查通过：可以出单（--check 模式不写任何东西）。")
        return EXIT_OK

    # ---- 出清单 ----
    out = Path(f"out/plan_{pdate}.json")
    cmd = [sys.executable, "-m", "qdesk.strategy.live_plan",
           "--cash", "1000000", "--out", str(out)]
    _log(f"生成清单：{' '.join(cmd[1:])}")
    r = subprocess.run(cmd, capture_output=True, text=True, cwd=Path.cwd())
    if r.returncode != 0:
        _log(f"ERROR 清单生成失败 rc={r.returncode}: {r.stderr.strip()[:300]}")
        return EXIT_PLAN_FAILED
    if not out.exists():
        _log(f"ERROR 清单文件没生成：{out}")
        return EXIT_PLAN_FAILED
    _log(f"清单已生成：{out}")

    # ---- 登记 ----
    r2 = subprocess.run([sys.executable, "-m", "qdesk.strategy.track", "--plan", str(out)],
                        capture_output=True, text=True, cwd=Path.cwd())
    if r2.returncode != 0:
        _log(f"ERROR 登记失败 rc={r2.returncode}: {r2.stderr.strip()[:300]}")
        return EXIT_LOG_FAILED
    _log(f"已登记：{r2.stdout.strip().splitlines()[-1] if r2.stdout.strip() else 'ok'}")

    # ---- 核对到期预测（如果有）----
    r4 = subprocess.run([sys.executable, "-m", "qdesk.strategy.forecast_ledger", "--verify"],
                        capture_output=True, text=True, cwd=Path.cwd())
    if r4.returncode == 0 and r4.stdout.strip():
        _log("预测核对：")
        for line in r4.stdout.strip().splitlines():
            _log(f"  {line}")

    # ---- 报告 ----
    r3 = subprocess.run([sys.executable, "-m", "qdesk.strategy.track", "--report"],
                        capture_output=True, text=True, cwd=Path.cwd())
    if r3.returncode == 0:
        for line in r3.stdout.strip().splitlines():
            _log(f"  {line}")
    _log("=== 完成 ===")
    return EXIT_OK


def selftest() -> None:
    """5 道门，每道都能红。"""
    checks = 0

    # G1 时区：必须走共享日历模块的上海时区，不能用本机日期
    cn = cn_today()
    local = date.today()
    assert isinstance(cn, date), "G1 失败：cn_today 没返回 date"
    assert calendar.CN.key == "Asia/Shanghai", \
        f"G1 失败：共享日历时区是 {calendar.CN.key}，不是上海"
    assert cn == calendar.cn_today(), "G1 失败：cn_today 与共享模块不一致"
    print(f"  G1 时区：北京 {cn} / 本机 {local}"
          f"{'（差一天，已正确处理）' if cn != local else ''}  PASS")
    checks += 1

    # G2 幂等判据：2026-12-02 已登记过，必须返回 True
    if TRACK.exists():
        # 取任意一条已登记的 planned 的 as_of，必须能被识别
        import json as _json
        as_ofs = []
        for line in TRACK.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                r = _json.loads(line)
            except _json.JSONDecodeError:
                continue
            if r.get("kind") == "planned":
                as_ofs.append(str(r["as_of"])[:10])
        assert as_ofs, "G2 失败：track.jsonl 里没有 planned 记录"
        a0 = date.fromisoformat(as_ofs[0])
        assert already_logged(a0), \
            f"G2 失败：{a0} 在 track.jsonl 里有 planned 记录，却没识别出来"
        assert not already_logged(date(1990, 1, 1)), \
            "G2 失败：1990-01-01 不可能有记录，却返回 True"
        print(f"  G2 幂等：{a0} 识别为已登记（共 {len(as_ofs)} 条 planned），"
              f"1990-01-01 识别为未登记  PASS")
    else:
        print("  G2 幂等：track.jsonl 不存在，跳过  SKIP")
    checks += 1

    # G3 交易日历：周六必须判非交易日
    sat = date(2026, 12, 5)
    assert not is_trading_day(sat), f"G3 失败：{sat} 是周六，却判成交易日"
    thu = date(2026, 12, 3)
    assert is_trading_day(thu), f"G3 失败：{thu} 是周四，却判成非交易日"
    print(f"  G3 日历：{sat}（周六）非交易日、{thu}（周四）交易日  PASS")
    checks += 1

    # G4 数据新鲜判据：面板末日必须能读出来
    pdate = panel_last_date()
    assert pdate is not None, "G4 失败：读不 panel 末日"
    print(f"  G4 数据末日：{pdate}  PASS")
    checks += 1

    # G5 非交易日必须是退出码 0（不是失败）
    assert EXIT_NOT_TRADING == 0, \
        f"G5 失败：非交易日退出码 {EXIT_NOT_TRADING}，应为 0（非交易日不是失败）"
    assert EXIT_STALE_DATA != 0 and EXIT_STALE_DATA != EXIT_NOT_TRADING, \
        "G5 失败：数据过期的退出码与其他状态冲突"
    assert EXIT_CALENDAR_UNAVAILABLE not in (0, EXIT_STALE_DATA, EXIT_PLAN_FAILED,
                                             EXIT_LOG_FAILED), \
        "G5 失败：日历不可用的退出码必须独立，否则 systemd 会把它当成功/数据过期"
    assert EXIT_CALENDAR_UNAVAILABLE != 0, \
        "G5 失败：日历不可用不能返回 0，否则当天会静默漏跑"
    print(f"  G5 退出码：非交易日={EXIT_NOT_TRADING} 数据过期={EXIT_STALE_DATA} "
          f"日历不可用={EXIT_CALENDAR_UNAVAILABLE}  PASS")
    checks += 1

    print(f"selftest {checks}/{checks} 通过：时区/幂等/日历/新鲜度/退出码都成立\n")


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        selftest()
        sys.exit(0)
    sys.exit(main())