---
name: quant-oplib-step4
description: Certify financial time-series formulas with quant-oplib, check input availability and numerical error, and deliver verified three-column Excel factor outputs.
---

# 量化环节四精度认证

从用户给的表格中识别列、单位、日期和可得时点。生成项目 DSL 公式和参数，并明确每条公式的金融定义及决策时点。对于不同业务口径会改变结果的情形，先请用户确认。保留来源的十进制文本或 Excel 数值 XML，避免用格式化显示值重建原始输入。

- 从注册表生成的[算子手册](docs/03_算子手册.md)读取定义和参数范围。普通研究用 `evaluate_formula`，精度诊断用 `inspect_formula_precision`，需要发布时使用 [认证 API](docs/09_数值精度认证.md) 的 `certified_evaluate_formula`、`certified_evaluate_many` 或 `quant-opl certify`。公式和数据到结果之间的计算、可得时点计算、误差比较及放行由确定性代码进行。
- 只有结果中 `certified=true` 且 `status=PASS` 的因子可以进入发布流程。按行保留预热、输入缺失和待数据状态。先查看失败行的区间、分支、时间依赖和恢复记录，再向用户解释原因。候选 API `evaluate_formula`、`evaluate_many` 和 `quant-opl eval` 用于调试与对照。
- Excel 输入每个变量对应一张列顺序为「日期、数据、可得时点」的工作表。通过 `certified_evaluate_excel` 完成同结构的输出、回读、信号复验和独立审计。确认 `published=true` 后交付工作簿，附带审计 JSON。以超过 Excel 数值保存精度的阈值处理输出时，可按用户接受的交付口径选择十进制文本。
- 结合 [算子手册](docs/03_算子手册.md) 选择公式。对病态矩阵、区间相交、同日尚不可得的双向滞后结果和资源预算不足，保留诊断与阻断状态。

- 回测显式传入 `purpose="backtest"`、观测可得时点和决策时点。双向滞后结果在所需观测齐备后可用。可通过 `generate_formula_tree` 查验结构化展开，对应的可执行范围见[整改验收报告](docs/11_算子库整改验收报告.md)。
