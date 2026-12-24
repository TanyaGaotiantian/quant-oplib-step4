---
name: quant-oplib-step4
description: Compute financial factors with numerically stable registered operators, enforce point-in-time data availability, and export three-column Excel results.
---

# 量化环节四算子库

1. 从输入识别数据列、单位、观测日期及最早可得时点。根据金融口径和[算子手册](docs/03_算子手册.md)构造 DSL，给出参数、观测频率与缺失规则。保留原始十进制文本或 Excel 数值。
2. 使用 `validate_formula` 或 `quant-opl validate` 校验公式。使用 `generate_formula_tree` 或 `quant-opl tree` 查看逐点运算、窗口、排序、矩阵与递推结构。235 个注册算子均有结构化规则。使用 `quant-opl rewrite-rules` 查看规则的适用条件。
3. 使用 `evaluate_formula`、`evaluate_many` 或 `quant-opl eval` 求值。回测传入 `purpose="backtest"`、`available_at` 与 `decision_at`。带符号的双向滞后结果仍对应原观测日，等搜索所需观测齐备后才可使用。只使用状态为 `OK` 的回测值。
4. Excel 输入每个变量对应一张包含「日期、数据、可得时点」的工作表。用 `evaluate_excel` 或 `quant-opl excel` 导出原三列格式及包含公式树、逐行状态的 JSON。数据未齐、定义域无解或晚于决策时点的行，数据列留空。选择 `text_storage=True` 可将结果保留为十进制文本。

修改算子时运行[开发验证](docs/09_数值精度认证.md)。当前覆盖范围见[数值稳定引擎验收](docs/12_数值稳定引擎验收.md)。

## 统一回测模块（固定数学定义与可执行 AST）

环节一确认的交易制度/基准/评价口径以结构化 JSON 传入，禁止由模型在回测时重新推导公式或临时决定制度：

- 配置字段固定为 `regime`（`position/execution/rebalance/cost/cash/end`）、`benchmark`、`evaluation`（必填 `A`）、`metrics`（固定 16 项指标 ID，或 `"all"`）、`data`。别名映射见 `oplib/src/backtest/schema.mjs`。配置不完整时返回 `detail.missingFields` 清单，由上游补齐；不要猜测缺失制度或参数。
- 调用 `validateBacktestConfig` / `compileBacktestConfig` / `executeBacktest` / `runBacktest`（JS）或 `validate_backtest_config` / `compile_backtest_config` / `run_backtest`（Python），或 CLI `quant-opl backtest --input payload.json [--validate|--compile]`。生产指标只由编译后 AST 经确定性引擎计算；基础算子复用本库 `resolveOperator`/`OPS`、`stats.mjs`、`dates.mjs`。
- 未确认业务口径（U01–U14，见 `docs/12_回测模块算子手册.md` 第 5 节）未经用户在 `evaluation.confirmedBusinessRules` 逐条确认前，不得宣称结果正式生产可用；结果会返回 `productionReady=false` 与 `unresolvedConfirmations`，缺失时间戳或存在未来数据时 `certification.passed=false`（严格模式抛 `E_LOOKAHEAD`）。
- 回测数学定义与手册由 `oplib/scripts/generate-backtest-definitions.mjs` 从唯一定义库生成；修改定义后运行 `node oplib/scripts/generate-backtest-definitions.mjs` 并运行 `npm --prefix oplib run test:backtest`。详见[源码审查与设计](docs/11_回测模块源码审查与设计.md)与[集成验证报告](docs/14_回测模块集成与验证报告.md)。

规则、验证与时点保护见[结构化展开与稳定重写](docs/13_结构化展开与稳定重写.md)。
