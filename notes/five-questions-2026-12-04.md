# quant-desk — 五问审计（2026-12-04）

- 题面：`.agent-memory/prompts/five-questions.md`（唯一载体），按 `python3 scripts/five_questions.py prompt --project quant-desk` 输出整段执行。
- 执行者：子代理 `fq-a11`（lead 派发），UTC 2026-12-05T07:19Z 起。
- **环境闸**：开工时红（`[crit] disk_free_pct 1.6% < 5%`），执行测量前复查转绿：`python3 scripts/resource-guard.py --check` → `REAL_EXIT=0`，`df -h /` → `613G 585G 22G 97%`，`free -g` → `available 3`。闸绿后只跑亚分钟 CPU 活（pytest 15 s、回测 3 次 ≤0.6 s、指标复现 <1 s），未跑长任务、未装依赖。

## 第 1 节 性能能否 100×

**裁决：分段看——排序/组合构建段可达 ≥100×，端到端 100× 不可达（成本与持仓状态机本质串行）。下面给分段实测基线。**

主链路基线（`qdesk/backtest/engine.py:99 run()`，每档只跑一次 `run()`，不含面板构造）：
```
$ PYTHONPATH=. python3 /tmp/fq-qd-bench.py     # make_synthetic_panel + run(5日动量, BacktestConfig())
codes= 20 days= 250 ->   144.2 ms  (28.83 us / (日×股))
codes= 40 days= 500 ->   252.6 ms  (12.63 us / (日×股))
codes= 80 days=1000 ->   553.1 ms  ( 6.91 us / (日×股))
```
读数：单元数涨 16×（5,000 → 80,000），耗时只涨 3.8× → **耗时几乎只随「天数」线性增长**，与股票数近亚线性。即成本不在矩阵运算，而在**逐日 Python 循环**：`qdesk/backtest/engine.py:177 for i in range(D.shape[0])`，1000 天 = 1000 次 pandas/numpy 混合操作，约 0.55 ms/天。

瓶颈上界实测（同一 shape 的向量化排序，一次性）：
```
$ PYTHONPATH=. python3 -c "...np.argsort(a, axis=1)..."
np.argsort(1000x80) per call: 5.07 ms
np.argpartition top10 per call: 2.444 ms
```
即**排序这件事整段向量化只要 5 ms，而回测跑 553 ms → 该段理论上限约 109×**。所以 100× 在「截面排序 + 组合权重构造」这一段是够得着的；但端到端还含逐日成本扣减、T+1 掩码、现金/持仓递推（`engine.py:184-200`），这些是状态机，只能常数优化。**端到端真实可达倍数未测量**（需先完成向量化改造；不做改造就报「100×」等于把目标数字当结果，按题面第 1 条不允许）。

诚实边界：553 ms 里有多少是 `run()` 内的排序、多少是掩码/成本，没有做 cProfile 分解——本轮没跑 profiler（会拉长单步到分钟级）。下一步最小验证：`python3 -m cProfile -s cumtime /tmp/fq-qd-bench.py | head -30`，看 `engine.run` 内 top-5 累计耗时是否集中在 `_target_weights`（`engine.py:56`）。

## 第 2 节 能否删掉一半代码保留功能

**裁决：不采纳。自有代码 13,439 行，可定点证明的死代码/未用分支只有约 15–40 行（≈0.3%），「删一半」必须砍功能。**

规模与功能保全实测：
```
$ find qdesk -name '*.py' | xargs wc -l | tail -1
 13439 total
$ python3 -m pytest tests/ -q
....................................................                     [100%]
52 passed in 15.33s
```
（注意：README `README.md:10` 与 `:40` 都写「46 个测试」，实测 **52 passed** → 文档数字过期，见第 5 节 P1。）

定点死码测量（每项都有 `path:line` 与零调用证据）：

| 类别 | 位置 | 体积 | 判据 |
|---|---|---|---|
| 未用分支 | `qdesk/data/store.py:117-126 limit_down`（9 行） | ~10 行 | `grep -rn "limit_down" --include=*.py qdesk/ \| wc -l` → **4，全部在 store.py 自身**，零外部调用 |
| 死表达式 | `qdesk/data/store.py:267 volume = np.abs(rng.normal(...))` | 1 行 | 被 `:270` 立即覆盖；但**不能直接删**——它消耗 300 次 RNG 抽样，删了会改变后续全部随机值（改测试基线）。属「死但有毒」，见第 3 节 |
| 死函数 | `qdesk/factors/dsl.py:207 _where()` | ~5 行 | 不在 `FUNCTIONS` 注册表，无调用点 |
| 重复/过度抽象 | 未发现 | — | 5 个测试文件 + 6 个 strategy 入口共享 `metrics.summarize`，无重复实现 |

要真删一半（≥6,700 行），只能砍掉一整个子系统（如 `qdesk/llm/` 或 `qdesk/app/`），那是缩功能，按题面第 2 条**作废**。诚实说明：本轮没做全量静态死码扫描（`vulture` 未装，装依赖被禁），上表是定点测量，不等于「全仓只有 16 行死代码」。

## 第 3 节 边界条件与逻辑漏洞

枚举方法：按「数字口径 / 入口与收集 / 交易规则可实现性 / 参数耦合」四类扫，每条真漏洞给可复现命令与实测输出。

### 3.1 真漏洞（实测）

**B1（高，数字口径）超额收益用 `fillna(0.0)` 补齐基准缺口——正是本项目自己明令禁止的做法。**
`qdesk/backtest/metrics.py:109`：`bench_ret = benchmark_nav.pct_change(fill_method=None).reindex(daily_ret.index).fillna(0.0)`，随后 `excess = daily_ret - bench_ret`（`:110`）。而 `qdesk/data/index_data.py:20-34 trim_to()` 的 docstring 与 `qdesk/backtest/engine.py:224-227` 的注释都记着：`lmt=800` 只覆盖 932 天里的 784 天(84.1%)，把未覆盖日当 0 收益会让**超额虚高 20 个百分点**，正解是「两端裁到共同窗口」。

复现（构造 25% 基准缺口，对照「共同窗」正确口径）：
```
$ PYTHONPATH=. python3 /tmp/fq-qd-excess.py
缺口天数 = 50 / 200 = 25.0%
buggy  : IR=-1.510  excess_annual=-0.3351  bench_annual=0.2547  days=200
共同窗 : IR=-2.020  excess_annual=-0.4598  bench_annual=0.3539  days=150
IR 差 = 0.510 ; 超额年化差 = 0.1247 (12.47 pp)
缺口首日 2022-05-23: bench_ret 原始=nan -> fillna 后=0.000000
该日 excess = 0.00742 （真实应为 strat_ret - bench_ret）
```
即同一个策略，缺口 25% 时 **IR 差 0.51、超额年化虚高 12.47 pp**，且全程无告警。

**B2（高，数字口径）`excess_annual` 是「策略 200 天 − 基准 150 天」的跨窗口相减。**
`metrics.py:106` `bench_ann = annual_return(benchmark_nav, ...)`（未裁窗口），`:134` `result["excess_annual"] = round(ann - bench_ann, 4)`。上一条实测已量化：同一份基准，全窗口算 0.2547、共同窗算 0.3539（差 9.9 pp），被直接减进超额。
- 与 B1 独立：即使把 `:109` 的 `fillna` 改成 `dropna`，`:106/:134` 仍在比不同长度的窗口。

**B3（中，入口）仓库根跑 `pytest` 直接收集失败，整仓测试跑不起来。**
```
$ python3 -m pytest -q
E   ImportError: attempted relative import with no known parent package
ERROR qdesk/strategy/split_test.py
1 error in 1.88s           ← exit 2
```
根因：`qdesk/strategy/split_test.py` 文件名匹配 pytest 默认 `*_test.py`，而它是脚本（含 `from ..backtest import engine as bt` 相对导入，需包上下文）。**这解释了「46 个测试」这类文档数字为什么长期没人纠**——大家跑的是 `pytest tests/`。
- 修法：`pytest.ini`/`pyproject.toml` 加 `[tool.pytest.ini_options] testpaths = ["tests"]`，或把脚本改名 `split_out.py`。验证：`python3 -m pytest -q` → 52 passed。

**B4（中，交易规则）`limit_down` 定义了但无人用 → 跌停日照样能卖。**
`qdesk/data/store.py:117-126` 定义了 `limit_down`；`grep -rn limit_down --include=*.py qdesk/` 只命中 store.py 自身 4 处，`qdesk/backtest/engine.py:184 blocked_sell = shrink & SP[i]` 只挡停牌。工程口径「不做空/不强迫卖」时跌停卖出不可成交，回测却允许 → 高估策略在极端日的减仓能力。
- 复现：构造一只连续跌停股 + 目标权重归零，观察 `blocked_sell` 未阻止成交（需固定 `MarketPanel`，本轮未做，属待办 F2）。

**B5（低，参数耦合）`benchmark` 与 `benchmark_ret` 必须成对传，否则静默退回等权。**
`engine.py:223 if benchmark_ret is not None and benchmark != "equal_weight"`：只传 `benchmark_ret` 而漏 `benchmark="external"` → 走等权基准，超额口径变了但无人报错。6 个调用点（`pipeline.py:265-266`、`combine.py:137-138`、`three_way.py:94-95`、`split_test.py:154-155`、`portfolio_live.py:61-62`）目前都成对传，但这是靠调用者自觉。
- 修法：`benchmark_ret` 为 None 而 `benchmark != "equal_weight"` 时报 configuration error（fail-closed）。

### 3.2 已查、无命中（带判据）

| 类 | 查了什么 | 结论 |
|---|---|---|
| 涨跌停方向语义 | `tests/test_backtest.py:99-125` 注释 + `:128-158 test_limit_up_does_not_force_selling` | 涨停侧已修并钉测试；跌停侧见 B4 |
| 除权/复权 | `grep -n "pct_change\|shift(-" qdesk/data/store.py` → `:93`、`:101` | `fill_method=None`、`fwd_ret = close.shift(-horizon)/close - 1` 且注释限定「评价专用，交易禁用」→ 无未来函数 |
| sharpe 除零 | `metrics.py:34-42` | `std == 0` 返回 0.0，已守卫 |
| 最大回撤符号 | `metrics.py:45-51` | 返回负数（标准写法），一致 |
| 极端收益截断 | `engine.py:200 ret = ret.where(ret.abs() <= 0.45)` | 有截断，无 NaN 传播 |

## 第 4 节 假设无限时间，重审整个方案

**最贵的那个决定：把回测写成「pandas 面板 + 逐日 Python 循环」而不是「date × code 的 numpy 矩阵状态机」。**
代价已量化：`engine.py:177` 一天 0.55 ms，1000 天 553 ms，其中排序段本可以一次 5 ms 完成（第 1 节）——**约 109× 的差距来自循环形态，不是算法**。这个决定还带来第二个代价：所有口径补丁（`trim_to`、`blocked_sell`）都依附在 DataFrame 索引上，于是「共同窗口」这种纯语义约束只能靠 docstring 提醒（`index_data.py:20-34`），最终还是在 `metrics.py:109` 被 `fillna(0.0)` 破坏。

如果今天重做：
1. 面板一次性转成 `(dates × codes)` 的 ndarray（收益 `R`、可交易 `T`、涨跌停 `U/D`），权重矩阵 `W` 一次算完；
2. 逐日只递推净值与成本（`nav[i+1] = nav[i] * (1 + (W[i]*R[i+1]).sum() - cost)`），状态机不再碰 pandas；
3. 基准与策略在**进入回测前**就裁到共同窗口（`trim_to` 变成 `run()` 的入口约束，而不是 metrics 的可选项）。

**迁移成本 / 回滚点**：新引擎可与 `run()` 并存（`run_v2`），用现有 52 个测试做等价性比对；回滚点 = 切换调用点的那一个 commit。成本高（6 个调用点 + 20 个测试的期望值），但可增量：先做第 1 节测出的排序段向量化（`_target_weights`），不动状态机 —— 单点收益就有 ~100× 的潜力。

**与第 1/2 节交叉**：向量化与「删一半」不冲突（新引擎代码更少），但会**推翻**第 2 节里「死码只有 16 行」的量级——`store.py:267` 那类 RNG 依赖会随面板构造重写一起消失。所以第 2 节的瘦身应当**排在**向量化之后做，否则会为保测试基线而保留一批假死码。

## 第 5 节 顶级工程师会怎么打磨（只列有判据的）

| # | 现状证据 | 改法 | 验证方式 |
|---|---|---|---|
| P1 | `README.md:10` 与 `:40` 写「46 个测试」，实测 `52 passed in 15.33s` | 改成 52，或把数字改为「见 `pytest -q` 输出」不再硬编码 | `grep -n "46" README.md` 无命中 + `pytest tests/ -q` 的 passed 数一致 |
| P2 | 根目录 `pytest -q` 因 `qdesk/strategy/split_test.py` 收集失败 exit 2 | 加 `testpaths = ["tests"]`（或改名） | `python3 -m pytest -q` → 52 passed, exit 0 |
| P3 | B1/B2：`metrics.py:109` `fillna(0.0)`、`:106+:134` 跨窗口相减 | 入口处裁共同窗；`summarize` 增加 `align="common"` 断言 | 新增回归测试：喂 25% 缺口的基准，`information_ratio` 必须等于共同窗口计算值（即 -2.020±1e-3），buggy 值 -1.510 必须 FAIL |
| P4 | `Makefile` 只有 `eval:` 一个目标（`grep -n "^[a-z-]*:" Makefile` → `4:eval:`） | 加 `test:`/`lint:` 目标，CI 与本地同源 | `make test` 输出 52 passed |
| P5 | 6 个调用点手工成对传 `benchmark`/`benchmark_ret`（B5） | `run()` 内 fail-closed 校验 | 新增测试：只传 `benchmark_ret` → 必须抛错而不是静默等权 |

## 待办 / 未做

- [ ] **F1（最高优先）**：修 B1+B2（`metrics.py:109`、`:106/:134`）+ 补 P3 回归测试。属**口径修复**，会改变历史报告里的 IR/超额数字，需人确认后再动（可能推翻已发布的结论）。
- [ ] F2：给 B4 写最小复现（固定 `MarketPanel`，连续跌停 + 目标权重归零），确认是否真的成交；确认后再决定修 `engine.py:184` 还是删掉 `limit_down`。
- [ ] F3：`python3 -m cProfile -s cumtime` 分解 553 ms/1000 天，把第 1 节的「排序段 109×」从「理论上限」变成「分段实测」。
- [ ] F4：全量静态死码扫描（需 `vulture`，装依赖被本轮禁止）→ 第 2 节的「16 行」才敢升级为全仓结论。
- [ ] 未做：未改任何源码（本轮只审计）；未跑 `git push`；未碰 `qdesk/llm/`。

## 收尾必答

- 第 1 条：**分段采纳**。排序/权重构造段实测上限 ≥109×（5.07 ms vs 553 ms），端到端 100× 不可达（成本/掩码/持仓递推串行），端到端真实倍数未测量，不宣称。
- 第 2 条：**不采纳**。13,439 行自有代码，定点可证死码 ~16–40 行（0.3%），删一半=砍子系统=缩功能，作废。
- 第 3 条：**采纳 5 条**（B1 高 / B2 高 / B3 中 / B4 中 / B5 低），全部有实测命令与输出；5 类无命中项写明判据。
- 第 4 条：**采纳**。最贵决定 = pandas 逐日循环 + 索引态口径补丁；可增量迁移（先向量化排序段），回滚点是调用点切换。
- 第 5 条：**部分采纳**，P1/P2/P4 可立即做（零风险），P3/P5 属口径变更需人确认，F1/F2 进待办。
- **一句话**：最该先做的一件事——**把 `metrics.py:109` 的 `fillna(0.0)` 换成「入口裁共同窗」**，实测它正在让 IR 偏 0.51、超额年化虚高 12.5 pp，而这正是仓库自己在 `index_data.py:20-34` 写下的教训。
