# Step4 输入面板约定

`runs/roundXX_<ID>/step3/panel.parquet` 列示例：

| 列 | 类型 | 说明 |
|---|---|---|
| date | string | 交易日 `YYYY-MM-DD`，升序，唯一 |
| open/high/low/close | float | 交易所日线（期货主连/ETF等，口径需在环节一锁定） |
| volume | float | 成交量 |
| oi | float | 持仓量；无则全 NaN |
| us_real10 / cn_pmi / ... | float | 指标列，列名必须与公式符号一致，且已按 PIT 对齐 |
| *_avail / *_src_date | string | 可选审计列，Step4 计算忽略 |

公式示例：`ts_zscore(ts_slope(us_real10, 60), 120)` 需要列 `us_real10`；`safe_div(close, us_dxy)` 需要 `close` 与 `us_dxy`。
