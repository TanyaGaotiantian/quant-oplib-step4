# 《量化1218》环节四提示词更新稿：统一算子库与AST计算协议

> 本文件是对原《量化1218》环节四（挖掘单因子）的增补与替换条款。除本节明确替换的条款外，原环节四其余规定继续有效。本稿作为更新版docx正文的依据。

## 正式认证执行

正式因子计算调用 `certified_evaluate_formula`、`certified_evaluate_many` 或 `quant-opl certify`。为每列传原始十进制、日期及可得时点，并按任务传递决策时点、输入不确定度与精度预算。只有 `status=PASS` 且 `certified=true` 的因子才进入后续信号、回测和发布。原有 `eval` 命令及下列普通求值示例用于候选计算和对照。

Excel 使用 `certified_evaluate_excel` 写入并回读「日期、数据、可得时点」三列，验证 `published=true` 后附审计 JSON 交付。模型负责说明金融口径、构建 DSL 和解读审计，精度、可得时点、重算及输出准入判定由代码执行。详见[正式认证说明](09_数值精度认证.md)。

## 4.0 强制算子库与AST计算协议（新增，优先级最高）

### 4.0.1 唯一计算通道
自本版本起，环节四中**所有因子相关计算**——包括但不限于因子值构造、滚动统计、分位数、标准化、缩尾、相关性、回归残差、波动率、偏度峰度、经典技术指标、组合/条件化、离散化、信号的T1/T2计算、闸门中的参数邻域重算与回测收益指标——**必须通过本产线统一的量化算子库 `quant-oplib`（mathjs 15.3.0 AST引擎）完成**。禁止AI或人类在因子构造代码中手写 NumPy/Pandas 公式来替代算子库计算。

分工固定如下：
1. **AI负责“遍历决策与公式”**：根据环节二定价链条与环节三指标表，确定基础量A、B–F维度组合、每个维度内部选项、具体算法与窗口/结构参数，并输出调用算子库的数学表达式（DSL字符串）以及经济假设、预期方向、信号规则。
2. **算子库负责“解析与计算”**：`quant-oplib` 使用 mathjs `parse()` 将表达式解析为AST，做静态安全与参数校验（禁止赋值/代码/未知符号/未知算子/非法窗口/非有限常量），按注册表调度算子完成逐日计算，返回逐日因子值、AST结构、使用算子清单、数据形状与错误信息。
3. **编写因子代码时**：只能编写“组装公式、调用算子库、执行回测/闸门/产物写出”的代码；任何数学变换都必须写成算子库函数调用，不得在Python侧用`rolling().mean()`等自行重算。

### 4.0.2 算子库获取、安装与调用方式
- **仓库地址**：`<YOUR_GITHUB_REPO_URL>`。将仓库克隆到工作区根目录，保持仓库内的 `oplib/` 目录结构不变；仓库不包含行情数据、文献内容与密钥，请使用自己的数据源与 skills（如 `market-data-hub`、`alphaengine`）。
- **固定版本**：`v1.0.0`（或明确 commit hash）。不得自动升级到未验证版本；如升级版本，须重新运行自检与回归测试。
- **首次使用前必须安装并自检**：
```bash
git clone --depth 1 --branch v1.0.0 <YOUR_GITHUB_REPO_URL> .
cd oplib && npm ci && cd ..
node oplib/bin/quant-opl.mjs version    # 应显示 operatorCount: 235
node oplib/bin/quant-opl.mjs catalog
bash oplib/test/run_all.sh              # 独立Oracle、边界、因果审计全部通过
```
- **环境要求**：Node.js >= 22、npm；Python >= 3.10，以及 numpy、pandas、scipy、pyarrow、openpyxl、python-docx、matplotlib（见 `requirements.txt`）；DuckDB 仅 `query.py --sql` 模式需要，可选。
- **依赖/网络失败处理**：若无法访问 GitHub、缺少 Node/npm/Python 依赖、自检失败，必须停止并明确报告缺失项；不得改用其他库或手写 NumPy/Pandas 公式替代算子库。
- **路径约定**：默认所有命令从工作区根目录执行，算子库位于 `oplib/`；如仓库位于其他位置，设置环境变量 `QUANT_OPLIB_DIR` 指向 `oplib/`。
- **命令行**：`node oplib/bin/quant-opl.mjs validate --formula "<公式>" --symbols a,b --windows 5,10,...`；`node oplib/bin/quant-opl.mjs catalog`；`node oplib/bin/quant-opl.mjs eval --input payload.json --output result.json`。
- **Python桥接**：`import quant_oplib as qlop`，`qlop.validate_formula(expr, symbols, allowed_windows)`、`qlop.evaluate_formula(expr, columns, dates=..., allowed_windows=...)`、`qlop.evaluate_many(formulas, columns, dates=..., allowed_windows=...)`。
- **调用记录**：每个算子调用必须有元数据可审计；所有公式必须记录：DSL表达式、AST JSON、使用到的算子列表、窗口参数列表、算子库版本（`1.0.0`）与mathjs版本（`15.3.0`）。

### 4.0.3 表达式DSL与安全规则
1. **数据列**：`close, open, high, low, volume, oi` 以及环节三登记的指标列名（必须与数据面板列名完全一致）。
2. **允许语法**：数字常量；数据列；`+ - * / ^`；一元负号；比较 `> >= < <= == !=`；逻辑 `and/or/not`；条件表达式 `cond ? a : b` 或 `ifelse(cond,a,b)`；算子库注册函数调用（可嵌套）。
3. **禁止语法**：赋值、代码块、变量定义、函数定义、数组/对象字面量、字符串、索引/属性访问、循环、随机数、任何未注册函数或列名。
4. **窗口与滞后**：时间窗口参数必须是数字字面量，且必须属于固定集合 `{5,10,20,30,50,60,100,120,200,252}`；滞后/阶数参数（如`diff`的lag=1、`ts_autocorr`的lag、`false_breakout`的k）必须是非负整数；不得把窗口写成数据列或以未来数据推导。
5. **有限性**：输入数据允许NaN（表示缺失），但不得含±Infinity；算子输出中的±Infinity一律转为NaN；报错必须显式记录，不得把NaN静默替换为0或前值。
6. **禁止未来函数**：算子库只提供尾随窗口与因果递归算子；禁止使用全样本统计量、居中窗口、全样本回归/估值/缩尾边界、全样本PCA、全样本分位数。所有“滚动/滚动拟合”算子均只使用截至t日（含t日窗口内）的过去信息。信号生成规则T1的252日分位窗口固定为`F_{t-252}..F_{t-1}`（不含当日），属于T1规则本身，不是算子窗口。

### 4.0.4 统一数值与边界语义（算子库强制，AI不得另行约定）
1. 滚动窗口统一为尾随窗口 `[t-w+1, t]`（含t）；窗口内任一NaN→输出NaN；不满窗口→NaN。
2. 除0→NaN；`log(x)`要求x>0、`log1p(x)`要求x>-1、`sqrt(x)`要求x≥0；负底数非整数幂→NaN；不产生复数/Inf。
3. 标准差/方差/协方差/OLS/Bollinger默认样本口径`ddof=1`（与环节五20日波动率口径一致）；偏度/峰度为样本调整口径（等价scipy bias=False）；分位数为线性插值（type 7）。
4. 退化情形固定：`ts_rank`全相等=0.5；`ts_range_position`区间为0=0.5；`ts_zscore`方差0=NaN；`rolling_corr`零方差=NaN；`RSI`无涨跌=50；`CMO`无变动=0；`stoch_k`高低相等=50；`williams_r`=-50；`MFI`无资金流=50；`boll_percent_b`通道宽0=0.5；`ts_r2`常数序列=0。
5. 日历算子（`cal_lag/cal_diff/cal_pct_change/cal_yoy`）按自然月回退并在面板日期中取≤目标的最近交易日，用于月度宏观同比等；日频窗口算子按交易日计数，二者不得混用。
6. 只要公式调用未注册算子、窗口不在集合、参数个数错误、列名不存在、AST含禁止节点，校验必须失败并返回错误码（E_*）；该候选记为“执行失败”，不得私自改写公式绕过。
7. 详细算子定义与235个算子清单见《量化金融算子手册》（`docs/03_算子手册.md` 与 `oplib` 的 `quant-opl catalog`）。

### 4.0.5 算子目录（按功能族）
- **基础逐元素**：`abs, sign, floor, ceil, round, exp, log, log10, log2, log1p, sqrt, cbrt, tanh, sinh, cosh, sigmoid, relu, softplus, clip, pow, min, max, div/safe_div, >,>=,<,<=,==,!=, and/or/not, ifelse, threshold, sign_amplitude, isnan, isfinite, nan_to_num`等。
- **时序演化与平滑**：`delay, diff, pct_change/roc, diff2, yoy/yoy_of_yoy, cagr, total_return, sma/ts_mean, ts_sum, ema, ewma, ema_halflife, wma, ma_diff, ma_ratio, ts_highpass, ts_lowpass, ts_hp_trend, ts_hp_cycle, ts_seasonal_adjust, ts_kalman, ts_holt, ts_streak/ts_run_length, ts_direction_consistency, ts_up_ratio, ts_down_ratio, ts_win_rate, ts_autocorr`等。
- **滚动统计与分布阶数**：`ts_std, ts_variance, ts_median, ts_min, ts_max, ts_range, ts_mad, ts_mean_abs_dev, ts_quantile, ts_rank/ts_percentile, ts_zscore, ts_robust_z, ts_deviation, ts_deviation_pct, ts_drawdown, ts_max_drawdown, ts_range_position, ts_dist_high_pct, ts_dist_low_pct, ts_time_since_high/low, ts_slope, ts_r2, ts_slope_pct, ts_trend, ts_cycle, ts_residual, ts_skew, ts_kurt, ts_cvar/ts_var, ts_hist_var, ts_tail_contrib, ts_jump_fraction, ts_upside_std, ts_downside_std, ts_cv, ts_vol_of_vol, ts_minmax, ts_demean, winsorize_ts, winsorize_mad_ts, ts_normal_score, ts_bin`等。
- **关系、回归与参照系**：`rolling_corr, rolling_cov, rolling_beta, rolling_alpha, rolling_resid, rolling_rank_corr, corr_change, conditional_corr, lead_lag_best_lag, lead_lag_best_corr, orthogonality_resid, pca_score, cal_lag, cal_diff, cal_pct_change, cal_yoy`等。
- **横截面算子**（当Step3存在同侪/行业面板时使用）：`cs_mean, cs_sum, cs_median, cs_min, cs_max, cs_range, cs_quantile, cs_std, cs_rank, cs_pct, cs_demean, cs_zscore, cs_dispersion, cs_iqr, cs_high_low_spread, cs_concentration, cs_breadth, cs_top_contribution/cs_tail_contribution, cs_group_demean, cs_group_zscore, cs_rank_corr, cs_resid, cs_resid2, winsorize_cs, winsorize_mad_cs`等。
- **尺度与分布变换**：`log1p, signed_log, box_cox, yeo_johnson, zscore_fixed, bin_equal_width, normal_score, probit, norm_cdf, cross_above, cross_below`等。
- **组合与条件化**：`weighted_sum, mean_multi, sum_multi, mean_z, pca_score, ifelse, threshold, clip, tanh, sigmoid, ts_mean_if, ts_sum_if, ts_count_if`等。
- **经典技术指标**：`rsi, rsi_sma, cmo, stoch_k, stoch_d, williams_r, cci, atr, atr_sma, true_range, hist_vol, parkinson_vol, garman_klass_vol, boll_mid/std/upper/lower/bandwidth/percent_b, keltner_mid/upper/lower, vol_squeeze, obv, ad_line, cmf, mfi, vwap_rolling, volume_oscillator, price_volume_corr, price_oi_corr, oi_change, oi_pct_change, macd_line/signal/hist, ma_cross_up/down, ma_bull_stack, trix, tsi, momentum, mom_accel, donchian_high/low/mid/position, breakout_up/down, false_breakout_up/down, bearish/bullish_divergence, adx, plus_di, minus_di, aroon_up/down`等。

### 4.0.6 公式示例（必须原样通过 `quant-oplib` 校验）
- 实际利率趋势的滚动标准分：`ts_zscore(ts_slope(us_real10, 60), 120)`
- 铜价与美元指数的滚动比值变化：`ts_slope(safe_div(close, us_dxy), 50)`
- 均线差与波动率比值：`safe_div(ma_diff(close, 20, 60), ts_std(returns(close), 20))`
- 价量背离（确定性数学定义）：`bearish_divergence(close, momentum(close, 20), 20)`
- 多变量主成分合成：`pca_score(100, safe_div(close, us_dxy), us_real10)`
- 条件化与分段：`ifelse(close > sma(close, 200), ts_rank(us_vix, 20), 0)`
- 外盘/内盘比价的波动调整：`safe_div(rolling_corr(close, volume, 20), ts_std(returns(close), 20))`

### 4.0.7 调用失败与异常处理
1. `validate`失败（语法/未知算子/未知列/窗口越界/禁用节点）：记录错误码与原文，禁止执行；可修正公式后重新校验，不得自行绕过算子库。
2. 计算成功但输出全为NaN或有效样本不足：保留记录并标注原因（如对数域不适用、窗口过长、数据缺失）；不得把全NaN伪装成有效因子。
3. 公式计算结果必须保存 `values`（逐日因子值）与 `functions`（算子调用清单）与 `astJson`；缺失任何一项视为构造未完成。
4. 窗口邻域重算必须复用同一算子库（仅替换窗口参数），不得用其他实现计算邻域结果。

### 4.0.8 对4.1.2、4.1.3、4.1.5、4.4.3的替换/补充
- **4.1.2 第二层/第三层/第四层**：每一条遍历生成的“选项组合+算法+参数”都必须转换为一条`quant-oplib` DSL公式；公式必须能通过 `validate_formula`；窗口参数必须来自规定集合；不适用组合的记录包括（维度组合、选项、算法、参数、失败原因、错误码），不得跳过未测试组合。
- **4.1.3 经典技术构造分支**：每个经典构造必须先给出“经典思想→完整数学定义→算子库公式”；优先调用算子库已实现的 `technical` 族；缺失算子记录“算法库缺失”，不得在未确认时手写实现；每个参数窗口同样走遍历与校验。
- **4.1.5 交付格式**：第2项“完整数学表达式或可执行伪代码”升级为：**DSL公式、AST JSON、使用算子列表、窗口/结构参数、算子库版本**；公式必须由算子库验证通过；第5项备选构造对照需列明被放弃公式及其失败/不稳健证据。
- **4.4.3 代码文件规范**：达标因子代码必须 `import quant_oplib` 并调用其完成因子值计算；结构参数常量、拟合参数逐期估计、信号生成、自检入口均需包含；自检必须核对因子值、信号与表内数值一致，并检查无决策时点之后数据。
- **4.4.2 factor_registry 最小字段增补**：`dsl_formula, ast_json, operators_used, window_params, oplib_version, mathjs_version, validation_status, validation_error, formula_sha256`。
- **4.4.4 完整性要求**：每个候选公式必须能追溯到DSL与算子调用清单；任何计算失败必须可在factor_registry中定位错误码；达标因子必须给出可重跑的算子库调用与自检脚本。
