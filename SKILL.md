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

规则、验证与时点保护见[结构化展开与稳定重写](docs/13_结构化展开与稳定重写.md)。
