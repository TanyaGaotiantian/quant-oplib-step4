# quant-oplib-step4

量化金融算子库 + 最小基础算子公式树 + 数值精度认证层。

本文档按以下顺序说明：

1. 起点：大模型如何确定因子构造方程；
2. 29个最小基础算子逐个说明（算什么、怎么实现、边界情况）；
3. 基础算子的误差如何由 Python 独立代码库计算；
4. 累积误差如何一步步从基础算子累加出来；
5. 公式树如何拆（直接调用 mathjs 解析）；
6. 拆完之后如何完成计算；
7. 当前验证通过率与边界。

> 仓库不包含行情缓存、运行数据、研报内容和密钥；`examples/I039_monthly_original.csv` 仅用于精度认证演示。

---

## 1. 起点：大模型确定因子构造方程

### 1.1 大模型交付的“方程”是什么

大模型根据金融逻辑确定因子公式，并给出所需数据口径。公式必须写成 `quant-oplib` DSL，例如：

```text
threshold(diff(I039, 1), 0)
```

或：

```text
ts_cv(log1p(ts_zscore(ts_direction_consistency(I082, 5), 5)), 5)
```

大模型要确定的是：

1. **公式**：因子数学定义；
2. **符号与数据列**：如 `I039`、`close`、`volume`、`oi`、`open/high/low` 等；
3. **口径**：窗口集合、滞后、日期列、可得时点、单位与缺失标记。

### 1.2 一个真实因子方程：I039

- 公式：`threshold(diff(I039, 1), 0)`；
- 含义：短期国债占未偿债务比例（I039）的一阶差分是否大于0；
- 原始计算：
  1. `I039 = 短期国债余额 / 国债总额 × 100`；
  2. 月度观测按 PIT 规则阶梯保持到首个可用交易日；
  3. 一阶差分 `I039(t)-I039(t-1)`；
  4. 阈值：`diff > 0 ? 1 : 0`。

### 1.3 统一调用入口

```python
import sys
sys.path.insert(0, "oplib/python")
import quant_oplib as q

res = q.evaluate_formula(
    "threshold(diff(I039, 1), 0)",
    {"I039": i039_values},
)
print(res["values_array"])
```

```js
import { evaluateFormula } from "./oplib/src/index.mjs";
const out = evaluateFormula("threshold(diff(I039, 1), 0)", { I039: i039Values });
```

---

## 2. 基础算子逐一说明

经过最小基组重构，公式树只允许出现 **29个基础算子**（定义在 `oplib/src/minimal-basis.mjs`）：

- **逐点基础算子 15个**：`+`、`-`、`*`、`/`、`exp`、`ln`、`log1p`、`pow`、`round`、`if`、`<`、`sin`、`cos`、`floor`、`isnan`
- **记忆/控制基础算子 14个**：`lag`、`cal_lag`、`row_index`、`roll_sum`、`roll_var`、`roll_quantile`、`roll_rank`、`roll_cov`、`rec_ema`、`window_apply`、`state_apply`、`panel_apply`、`linear_apply`、`special_apply`

每个算子按统一模板说明：
- **算什么**：数学含义；
- **怎么实现**：公式树中的构造与求值方式；
- **边界情况**：NaN、定义域、窗口、并列、形状等处理。

### 2.1 逐点基础算子（15个）

#### 1）`+`
- **算什么**：逐元素加法 `z = x + y`，用于序列/矩阵中对应位置相加。
- **怎么实现**：mathjs AST 的 `+` 直接映射为树节点 `op:'+'`；求值器对每个元素执行 binary64 加法；标量、向量、矩阵按广播规则对齐。
- **边界情况**：任一输入非有限→输出 `NaN`；输出溢出/非有限统一转 `NaN`；输入 `±Inf` 在数据入口拒绝。

#### 2）`-`
- **算什么**：逐元素减法 `z = x - y`；一元负号 `-x` 等价于 `0 - x`，用于差分、偏差和比较展开。
- **怎么实现**：语法中的二元 `-` 直接映射 `op:'-'`；`unaryMinus` 在拆树时构造为 `0 - arg`；求值逐元素执行。
- **边界情况**：任一输入非有限→`NaN`；非有限结果转 `NaN`；标量/数组/矩阵广播。

#### 3）`*`
- **算什么**：逐元素乘法 `z = x * y`，用于缩放、权重和逻辑与展开。
- **怎么实现**：直接映射 `op:'*'`；逐元素 binary64 乘法；`and(a,b)` 展开为 `truth(a)*truth(b)`。
- **边界情况**：非有限输入/输出→`NaN`；广播形状校验失败报 `E_BAD_SHAPE/E_BAD_DATA`。

#### 4）`/`
- **算什么**：安全除法 `z = x / y`，分母为0时结果不确定，按 `NaN` 处理。
- **怎么实现**：DSL 的 `/`、`div`、`safe_div` 都归一为 `op:'/'`；逐元素计算；只返回有限实数。
- **边界情况**：`y=0`→`NaN`；任一输入非有限→`NaN`；结果溢出→`NaN`；不产生 Inf 或复数；`pct_change` 等宏也依赖它。

#### 5）`exp`
- **算什么**：自然指数 `e^x`。
- **怎么实现**：直接映射 `op:'exp'`；逐元素执行 `Math.exp`，输出经有限性归一化；`sigmoid/softplus/sinh/cosh/tanh` 等由它构造。
- **边界情况**：输入非有限→`NaN`；上溢（如 `x>709`）输出非有限→`NaN`；不下溢报错，极小结果按 binary64 规则。

#### 6）`ln`
- **算什么**：自然对数 `ln(x)`。
- **怎么实现**：DSL 的 `log(x)` 归一为 `ln(x)`；逐元素 `Math.log`；`log10=ln(x)/ln(10)`、`log2=ln(x)/ln(2)`、`sqrt/cbrt/pow` 由它和 `pow` 构造。
- **边界情况**：定义域严格 `x>0`；`x=0` 或 `x<0`→`NaN`；输入非有限→`NaN`。

#### 7）`log1p`
- **算什么**：`ln(1+x)`，用于保留接近0的微小增量。
- **怎么实现**：直接映射 `op:'log1p'`；逐元素执行 `Math.log1p`，避免 `ln(1+x)` 在 `x≈1e-12` 时的相消误差。
- **边界情况**：定义域 `x>-1`；`x<=-1`→`NaN`；输入非有限→`NaN`；基础算子认证中专门包含 `1e-12` 用例。

#### 8）`pow`
- **算什么**：实数幂 `x^y`（仅实数分支）。
- **怎么实现**：DSL 的 `^` 归一为 `op:'pow'`；`sqrt(x)=pow(x,0.5)`、`cbrt` 用分支 `if(x<0, 0-pow(0-x,1/3), pow(x,1/3))`；求值逐元素执行。
- **边界情况**：任一输入非有限→`NaN`；`0^0=1`；`0^负数`→`NaN`；负底数且指数非整数→`NaN`；输出非有限→`NaN`。

#### 9）`round`
- **算什么**：`round(x,n)`，保留 `n` 位小数，中点按远离0方向舍入（如 `-2.345→-2.35`）。
- **怎么实现**：树节点格式为 `op:'round', args:[x, n]`；缺省 `n=0`；实现上 `p=10^n`，执行 `Math.round((x+EPS*sign(x))*p)/p`，`Math.round` 对负数按向正无穷取整并通过 `EPS*sign` 处理中点。
- **边界情况**：输入非有限→`NaN`；输出非有限→`NaN`；`n` 过大导致 `p` 溢出时结果按有限性规则变 `NaN`；认证参考用精确分数按“中点远离0”核对。

#### 10）`if`
- **算什么**：条件选择 `if(cond, a, b)`：条件非0取 `a`，否则取 `b`。
- **怎么实现**：DSL `ifelse` 归一为 `if`；mathjs 三元表达式也映射为 `if`；求值逐元素执行；`a`/`b` 可为标量或数组并按广播对齐。
- **边界情况**：`cond` 为 `NaN`/非有限→整体 `NaN`；`cond=0` 取假分支、非0取真分支；所有比较/逻辑展开都依赖它。

#### 11）`<`
- **算什么**：严格小于比较 `x<y`，成立输出1，否则0。
- **怎么实现**：DSL 的 `<`/`lt` 归一为 `<`；`> >= <= == !=` 和逻辑运算由 `< + if + 算术` 展开，例如 `a>b → b<a`，`not(a) → if(a,0,1)`；逐元素求值。
- **边界情况**：任一输入非有限→`NaN`；等于时返回0；布尔展开保持 `NaN` 传播。

#### 12）`sin`
- **算什么**：弧度制正弦 `sin(x)`。
- **怎么实现**：直接映射 `op:'sin'`；逐元素 `Math.sin`，输出有限性归一化。
- **边界情况**：输入/输出非有限→`NaN`；属于 J 分支保留的通用数学原语，当前235个金融算子不使用它，但公式树测试覆盖。

#### 13）`cos`
- **算什么**：弧度制余弦 `cos(x)`。
- **怎么实现**：直接映射 `op:'cos'`；逐元素 `Math.cos`。
- **边界情况**：同 `sin`；当前金融算子不使用。

#### 14）`floor`
- **算什么**：向下取整 `floor(x)`，返回不大于 `x` 的最大整数。
- **怎么实现**：直接映射 `op:'floor'`；逐元素 `Math.floor`；`ceil(x)` 展开为 `0 - floor(0 - x)`。
- **边界情况**：输入非有限→`NaN`；负数/整数按 IEEE `floor` 语义；输出为有限整数。

#### 15）`isnan`
- **算什么**：缺失判断，`x` 为 `NaN` 返回1，否则返回0。
- **怎么实现**：直接映射 `op:'isnan'`；逐元素 `Number.isNaN`；`isfinite(x)` 展开为 `if(isnan(x),0,1)`，`nan_to_num(x,v)` 展开为 `if(isnan(x),v,x)`。
- **边界情况**：只有真正 `NaN` 返回1；有限数返回0；输入层拒绝 `±Inf`；`isnan` 自身不会返回 `NaN`。

### 2.2 记忆/控制基础算子（14个）

#### 1）`lag`
- **算什么**：取历史值 `y_t = x_{t-k}`（对应 DSL `delay`）。
- **怎么实现**：树节点 `lag(x,k)`；求值直接调用 `delay` 的实现；`diff(x,k)` 展开为 `x - lag(x,k)`；`pct_change(x,k)` 展开为 `x / lag(x,k) - 1`。
- **边界情况**：`k` 必须是非负整数；`k=0` 返回原序列副本；`t<k`→`NaN`；历史位置非有限→`NaN`；窗口/滞后参数必须是字面量（或由宏生成的常量）。

#### 2）`cal_lag`
- **算什么**：按交易日历/日历规则取历史同位置值，用于 `cal_diff/cal_pct_change/cal_yoy`。
- **怎么实现**：树节点 `cal_lag`；求值调用注册表 `cal_lag` 实现，需要传入长度等于 `T` 的 `dates` 上下文；按日期匹配目标历史日期。
- **边界情况**：缺少目标日历日期→`NaN`；日期长度不等于 `T` 报 `E_BAD_DATA`；参数须为整数常量。

#### 3）`row_index`
- **算什么**：生成时间下标序列 `[0,1,...,T-1]`，用于把时间趋势放进滚动回归/斜率/周期分解。
- **怎么实现**：求值器根据 `ctx.T` 生成数组；不依赖数据列。
- **边界情况**：`T` 来自数据/上下文；空序列返回空数组；结果是精确整数，无浮点舍入。

#### 4）`roll_sum`
- **算什么**：尾随窗口求和 `sum(x[t-w+1..t])`，严格窗口口径。
- **怎么实现**：树节点 `roll_sum(x,w)`；调用 `ts_sum` 实现；窗口内采用补偿求和（Neumaier）；矩阵输入逐列执行；`sma(x,w)`、`ts_mean(x,w)` 宏展开为 `roll_sum(x,w)/w`；`ts_zscore/ts_cv/ts_deviation/ma_diff/ma_ratio` 等都使用它。
- **边界情况**：`w` 必须为正整数；窗口不完整（`t<w-1`）→`NaN`；窗口内任一值非有限→`NaN`；输出非有限→`NaN`；矩阵形状需一致。

#### 5）`roll_var`
- **算什么**：尾随窗口样本方差（`ddof=1` 为默认，支持 `ddof=0`）。
- **怎么实现**：树节点 `roll_var(x,w[,ddof])`；调用 `ts_variance` 实现；两遍中心化+补偿求和；逐列执行；`ts_variance`、`ts_var` 直接映射；`ts_std/ts_zscore/ts_cv` 由它开方/组合。
- **边界情况**：窗口不完整或含非有限值→`NaN`；`n-ddof<=0`→`NaN`；极小负方差截为0；常数窗口方差为0。

#### 6）`roll_quantile`
- **算什么**：窗口分位数（type 7线性插值），`q∈[0,1]`。
- **怎么实现**：树节点 `roll_quantile(x,w,q)`；调用 `ts_quantile`；窗口内先检查全部有限，再排序插值；`ts_min`→`q=0`，`ts_max`→`q=1`，`ts_median`→`q=0.5`，`ts_range`、`ts_range_position`、`ts_dist_high_pct/low_pct` 等由其构造。
- **边界情况**：`q` 超出 `[0,1]` 报 `E_BAD_ARG`；窗口含NaN/不完整→`NaN`；`q=0/1` 精确取端点；窗口常数时 min=max。

#### 7）`roll_rank`
- **算什么**：当前值在窗口内的经验分位/相对排名。
- **怎么实现**：树节点 `roll_rank(x,w)`；调用 `ts_rank`；公式为 `(less + 0.5*eq)/w`（并列取中位排名）；`ts_rank/ts_percentile` 映射到这里；`ts_normal_score` 等后续结合分布变换。
- **边界情况**：窗口不完整或任一分量非有限→`NaN`；并列值按 `0.5` 权重处理；排名范围 `[0,1]`。

#### 8）`roll_cov`
- **算什么**：尾随窗口协方差 `cov(x,y,w)`。
- **怎么实现**：树节点 `roll_cov(x,y,w)`；调用 `rolling_cov`；两遍中心化；用于 `rolling_cov` 以及后续相关系数/回归类指标的基础；矩阵按列对齐。
- **边界情况**：窗口不完整或任一列非有限→`NaN`；`w<2`/分母0→`NaN`；两列长度/形状不一致报形状错误。

#### 9）`rec_ema`
- **算什么**：递归指数平滑，`alpha=2/(w+1)`。
- **怎么实现**：树节点 `rec_ema(x,w)`；调用 `ema` 实现：前 `w` 个有限值用简单均值作为种子，之后按 `m_t=alpha*x_t+(1-alpha)*m_{t-1}` 递推；对应 DSL `ema`。
- **边界情况**：前 `w` 个位置输出 `NaN`；种子窗口内出现 `NaN` 会使后续全部污染为 `NaN`；种子完成后遇到 `NaN` 停止输出（之后为 `NaN`）；`w<=0` 报错/不合法。

#### 10）`window_apply(rule, ...)`
- **算什么**：控制层原语，用于承载无法用简单 `roll_*` 宏展开的窗口型时序/技术算子；本身由 `rule` 决定具体金融含义。
- **怎么实现**：公式树节点只写 `op:'window_apply'`，并把原算子名放进 `rule` 字段，例如 `rsi(close,5)` → `window_apply(rule='rsi', args=[close,5])`；求值器先递归求值参数，再用 `OPS.get(rule).fn(args, ctx)` 调用已验证实现；同样可通过 `window_apply` 调度 `ts_kurt/ts_skew/rolling_corr/...` 等。
- **边界情况**：`rule` 必须是注册表中非 `base` 类别的合法算子；参数个数、窗口字面量、滞后整数合法性在拆树时按注册表元数据校验；具体NaN/窗口/定义域边界由该规则实现统一处理。

#### 11）`state_apply(rule, ...)`
- **算什么**：递归/路径依赖控制层原语，承载 EMA类、RSI类、MACD、ADX、ATR、Kalman、Holt、HP等状态型规则。
- **怎么实现**：节点 `state_apply(rule=..., args=...)`；按时间顺序递推，子表达式先求值；如 `rsi/macd_*/adx/plus_di/minus_di/trix/tsi/atr/ts_kalman/ts_holt/ts_hp_trend/ts_hp_cycle` 等落入此层。
- **边界情况**：严格保留历史顺序、预热期和缺失冻结规则；窗口/参数合法性在拆树时校验；矩阵输入按列分别递推；状态型规则不允许未来信息影响历史（因果性测试覆盖）。

#### 12）`panel_apply(rule, ...)`
- **算什么**：横截面/分布/尺度/组合控制层原语，对 `T×N` 面板的同一时刻行方向做统计或变换。
- **怎么实现**：节点 `panel_apply(rule=..., args=...)`；调用注册表对应横截面/分布/尺度/组合实现；例如 `cs_rank/cs_mean/cs_zscore/cs_group_demean/winsorize_ts/box_cox/weighted_sum` 等。
- **边界情况**：横截面聚合按行忽略 `NaN`（按算子手册口径）；非矩阵输入/形状不匹配报错；分组规则要求分组列合法；窗口/参数校验沿用注册表元数据。

#### 13）`linear_apply(rule, ...)`
- **算什么**：线性代数/回归控制层原语，计算滚动斜率、R²、残差、Beta/Alpha、PCA、横截面回归等。
- **怎么实现**：节点 `linear_apply(rule=..., args=...)`；调用对应实现，内部使用窗口中心化/协方差/矩阵分解等算法；例如 `ts_slope/ts_r2/rolling_beta/rolling_alpha/rolling_resid/pca_score/orthogonality_resid`。
- **边界情况**：窗口不完整/非有限→`NaN`；近奇异/零方差/特征值不可分离时有精度测试覆盖（病态回归、PCA检验）；输入形状不一致报错。

#### 14）`special_apply(rule, ...)`
- **算什么**：专用函数控制层原语，承载正态分布分位/分布函数、领先滞后最优等特殊规则。
- **怎么实现**：节点 `special_apply(rule=..., args=...)`；调用 `norm_ppf/norm_cdf/probit/normal_score/lead_lag_best_lag/lead_lag_best_corr` 等注册实现。
- **边界情况**：`norm_ppf` 定义域 `(0,1)` 边界按实现返回 `NaN/极值规则`；`lead_lag` 限制最大滞后且未来数据泄漏已有因果测试覆盖；参数窗口/滞后校验沿用注册表。

### 2.3 常见复合算子如何由基础算子构造

| DSL 算子 | 构造方式 |
|---|---|
| `abs(x)` | `if(x < 0, 0 - x, x)` |
| `sign(x)` | `(0 < x) - (x < 0)` |
| `min(a,b)`/`max(a,b)` | `if(a < b, a, b)` / `if(a < b, b, a)` |
| `threshold(x,0)` | `0 < x` |
| `clip(x,lo,hi)` | `min(hi, max(lo, x))` |
| `ceil(x)`/`log10(x)`/`log2(x)` | `0 - floor(0 - x)` / `ln(x)/ln(10)` / `ln(x)/ln(2)` |
| `sqrt(x)`/`cbrt(x)` | `pow(x,0.5)` / `if(x<0, 0-pow(0-x,1/3), pow(x,1/3))` |
| `sigmoid(x)`/`softplus(x)`/`tanh(x)` | 由 `exp/if/log1p` 分段构造 |
| `diff(x,k)` | `x - lag(x,k)` |
| `pct_change(x,k)`/`roc`/`returns` | `x / lag(x,k) - 1` |
| `diff2(x,k)` | `diff(diff(x,k),k)` |
| `yoy(x)`/`yoy_of_yoy(x)` | `pct_change(x,12)` / `pct_change(pct_change(x,12),12)` |
| `sma(x,w)`/`ts_mean(x,w)` | `roll_sum(x,w)/w` |
| `ts_min/ts_max/ts_median(x,w)` | `roll_quantile(x,w,0/1/0.5)` |
| `ts_range(x,w)` | `roll_quantile(x,w,1)-roll_quantile(x,w,0)` |
| `ts_zscore(x,w)` | `(x-roll_sum(x,w)/w)/pow(roll_var(x,w),0.5)` |
| `ts_cv(x,w)` | `pow(roll_var(x,w),0.5)/abs(roll_sum(x,w)/w)` |
| `ts_range_position(x,w)` | `if(hi==lo, 0.5, (x-lo)/(hi-lo))`，`lo=roll_quantile(x,w,0)`,`hi=roll_quantile(x,w,1)` |
| `rsi(x,w)` | `state_apply(rule='rsi', x, w)`（控制层规则） |
| `pca_score(w,x,y)` | `linear_apply(rule='pca_score', w, x, y)` |

---

## 3. 基础算子的误差如何计算

### 3.1 统一认证代码库

基础算子误差**不是人工填写**，而是由 Python 独立参考代码库统一计算：

- `oplib/python/quant_oplib/precision_controls.py`
  - 十进制输入用 `fractions.Fraction` 精确解析，保留原始十进制语义；
  - 超越函数/开方/幂用 `mpmath 1.3.0` 80位高精度独立参考；
  - 定义误差预算：
    ```text
    B(y) = atol + rtol * |y|，默认 atol=1e-12, rtol=1e-10
    ```
  - 定义区间判定、阈值翻转、定义域状态等。
- `oplib/python/quant_oplib/certification.py`
  - 候选值由 Node/mathjs 兼容的 `quant-oplib` 引擎计算；
  - 对39个基础算子（每个3个十进制用例）计算候选值、参考值/区间、绝对误差、相对误差、预算和状态；
  - 对 I039 链路计算逐步累计误差。
- 测试：`oplib/test/precision_certification.py`。

运行：
```bash
PYTHONPATH=oplib/python python3 - <<'PY'
from quant_oplib.certification import certify_base_operators, trace_i039_steps
print(len(certify_base_operators()))
print(len(trace_i039_steps("examples/I039_monthly_original.csv")))
PY
```

输出：
- `docs/certification/base_operator_precision.csv` / `.json`
- `docs/certification/trace_I039_steps.csv` / `.json`
- `docs/09_数值精度认证系统融合报告.md`

### 3.2 基础算子误差结果

对39个基础算子各取3个十进制用例：
- **39/39 PASS**
- 最大绝对误差：`4.44e-16`
- 最大相对误差：`1.93e-16`
- 用 `div/safe_div`、`exp/log/log1p/sqrt/pow/round/floor/ceil/...`、`ifelse/gt/ge/lt/le/eq/ne/and/or/not/isnan/isfinite/nan_to_num/threshold/sign_amplitude` 等全部覆盖出表。

### 3.3 认证边界（哪些已算、哪些未算）

- **已有独立 Python 误差结果**：39个金融基础算子（逐点原语通过对应基础算子覆盖；算术 `+/-/*//` 的候选计算遵循同一 binary64 与 Fraction 参考路径；`sin/cos` 是通用数学原语，不在39个金融算子表中）。
- **已有逐步累计误差结果**：I039 链路中的比值、PIT复制、差分、阈值四步。
- **尚未单独生成独立Python误差表的**：`roll_sum/roll_var/roll_quantile/roll_rank/roll_cov/rec_ema` 和5个控制层 `rule`；它们目前通过 oracle、边界、因果和与完整DSL引擎的一致性测试验证，但按文档原则仍标记 `UNVERIFIED`，不虚报为已认证。

---

## 4. 累积误差怎么算、怎么从基础算子累加出来

### 4.1 基本思想：每个节点保存“候选值 + 误差界/参考区间”

候选轨：实际使用的 binary64 引擎逐节点计算，每个基础算子节点产生一个候选值 `ŷ`。  
参考轨：Python 独立计算真实数学值或区间 `[L,U]`。  
每个节点记录：

```text
候选值 ŷ、参考值/区间 [L,U]、本步误差、累计误差上界、状态
```

若节点输入误差为 `e_i`，节点局部舍入误差上界为 `ρ`，那么节点输出误差不是凭空拍一个“1e-12”，而是根据该基础算子的数学敏感度从子节点误差累加得到。

### 4.2 逐点基础算子的误差传播公式

设子节点误差上界为 `e_x, e_y`，`z` 为当前节点候选结果。

| 基础算子 | 一阶/保守误差传播（用于误差上界累加） | 说明与特殊边界 |
|---|---|---|
| `+` / `-` | `e_z ≤ e_x + e_y + ρ_z` | 相减也会把两个输入误差相加；相消不会自动减少输入误差，反而相对误差可能放大 |
| `*` | `e_z ≤ |x|·e_y + |y|·e_x + e_x·e_y + ρ_z` | 忽略二阶小量时可写为 `|x|e_y+|y|e_x+ρ_z` |
| `/` | `e_z ≤ (e_y + |z|·e_x)/|y| + ρ_z` | 要求分母参考区间远离0；若分母区间跨0则不能给出有限误差界，标 `DOMAIN_UNCERTAIN`/`DOMAIN_ERROR` |
| `exp` | `e_z ≤ max_{x∈区间} exp(x) · e_x + ρ_z` | 区间单调；上溢时输出非有限→`NaN`，定义域失败 |
| `ln` | `e_z ≤ e_x / min_{x∈区间} x + ρ_z` | 要求参考区间严格 `x>0`；若跨0标定义域不确定/错误 |
| `log1p` | `e_z ≤ e_x / (1+x_min) + ρ_z` | 定义域 `x>-1`，防止 `ln(1+x)` 相消 |
| `pow` | 按 `∂(x^y)/∂x = y·x^(y-1)`、`∂/∂y = x^y·ln x` 传播；不满足定义域→`NaN` | 负底数仅整数指数、`0^0=1`、`0^负数=NaN` |
| `floor` / `round` | 离散跳变；检查输入参考区间是否跨整数/中点边界；未跨界时输出无新误差；跨界时结果不确定/翻转 | `round` 需处理十进制中点规则 |
| `<` / 比较 | 离散判定；若参考区间确保 `x<y` 则输出确定；若跨边界则 `THRESHOLD_UNCERTAIN` | 候选与参考不一致→`THRESHOLD_FLIP` |
| `if` | 先验证条件区间；条件确定后选择分支并继承该分支误差；条件跨越0→不确定 | 条件为 `NaN` 时输出 `NaN` |
| `isnan` | 离散精确判定；不引入浮点误差 | 只对真正 `NaN` 返回1 |
| `sin`/`cos` | 需检查区间内极值和周期项；当前金融因子未使用 | 不能简单用端点差代替 |

其中 `ρ_z` 是该基础算子一次 binary64 运算的局部舍入上界（通常取约 `0.5 ulp(z)`，保守时可放大）。

### 4.3 记忆/窗口基础算子的误差如何累加

| 基础算子 | 累积误差计算 | 注意 |
|---|---|---|
| `lag(x,k)` | `e_out(t) = e_x(t-k)`；历史复制本身不产生新增舍入 | 前k步NaN不参与计算 |
| `roll_sum(x,w)` | `e_out(t) ≤ Σ_{i=t-w+1..t} e_x(i) + ρ_sum` | 窗口内任一输入NaN则整窗NaN；实现用Neumaier补偿求和降低求和局部舍入；误差界随窗口长度w累加 |
| `roll_var(x,w)` | 先算窗口均值误差，再按两遍中心化差值的线性组合传播；并加两遍求和/除法局部舍入 | 近常数窗口会相消放大；分母/方差下溢与负零做修正 |
| `roll_quantile(x,w,q)` | 排序统计对输入误差敏感：只有当输入参考区间排序能确定分位时才给出确定误差；否则需区间顺序检查/标不确定 | 并列/跨分位边界要检查顺序变化 |
| `roll_rank(x,w)` | 输入误差可能导致“小于/等于”关系翻转；需要检查比较区间；输出排名可能发生离散跳变 | 与阈值翻转同理 |
| `roll_cov(x,y,w)` | 按协方差的双线性展开累加两列输入误差及乘积/中心化局部舍入；分母接近0时放大 | 需检查两列区间形状和零方差 |
| `rec_ema(x,w)` | 递推式 `m_t=αx_t+(1-α)m_{t-1}`；设输入误差上界`η_t`、单步局部舍入`ρ_t`，则 `E_t ≤ (1-α)E_{t-1} + αη_t + ρ_t` | 从初始种子开始逐期推进；记录峰值误差；初始种子误差也计入 |
| 控制层 `window_apply/state_apply/...` | 先把其参数子树的误差求出来，再按该规则的数学公式用同样方法传播；复杂规则需独立参考内核 | 逐规则独立误差认证目前待补；统一框架相同 |

### 4.4 通用算法：从基础算子树累加到根

对任意一棵生成树，后序遍历：

```text
对节点 n：
  1. 先递归计算所有子节点，得到每个子节点的候选值和误差界/参考区间；
  2. 根据节点类型查上面的传播规则；
  3. 计算节点候选值（binary64）和局部舍入界 ρ；
  4. 合并子节点误差界 + 局部舍入界，得到节点累计误差上界；
  5. 若节点是离散判定（<、if、threshold、rank、floor/round等），
     用参考区间检查是否可能翻转；
  6. 记录该节点的 trace：候选值、参考区间、局部误差、累计误差界、状态。
```

若树是DAG/有共享子表达式：同一个子节点只计算一次并缓存，其误差界被所有父节点共享；若按树复制节点（如当前公式树），同一子表达式会在不同路径各自贡献误差，需按路径累加或做公共子表达式合并。对时间序列/状态节点，误差还要沿 `t=0..T-1` 逐期推进，记录峰值与首次超预算位置。

最终根节点的判定按文档规则：

```text
准确参考值：e_abs=|ŷ-y|，B=atol+rtol·|y|；
             若 e_abs≤B 且定义域/阈值/时点等均通过→PASS，否则→PRECISION_FAIL
参考区间[L,U]：e_max=max(|ŷ-L|,|ŷ-U|)，e_min=max(0,L-ŷ,ŷ-U)
             B_min=atol+rtol·max(0,L,-U)，B_max=atol+rtol·max(|L|,|U|)
             e_max≤B_min→PASS；e_min>B_max→PRECISION_FAIL；否则→UNVERIFIED
```

### 4.5 用 I039 实际演示累积误差怎么从基础算子加出来

输入：`examples/I039_monthly_original.csv`；公式：`threshold(diff(I039,1),0)`。  
每一行对应一个基础算子步骤；完整664行在 `docs/certification/trace_I039_steps.csv`。

#### 步骤1：计算比值 `I039 = 短期国债余额 / 国债总额 × 100`
- 基础算子：`/`、`*`（常数100）；
- 候选：`fl(fl(bills)/fl(debt)) * 100`（binary64，按顺序算）；
- 参考：`ref_ratio = Fraction(bills_exact) / Fraction(debt_exact) * 100`（精确分数）；
- 本步误差：`e1 = |Fraction.from_float(cand_ratio) - ref_ratio|`（直接拿binary64值和精确分数比，而不是把参考也转成double，避免参考被量化）；
- 累计误差上界：`E1 = e1`；
- 预算：`B1 = atol + rtol * |ref_ratio|`；
- 样例第一条（2013-01-31）：
  - 候选 `9.784400427342641`；
  - 参考 `3215896000/328675837 ≈ 9.78440042734264...`；
  - 本步误差 `6.96e-16`，预算约 `9.79e-10`，`PASS`。

#### 步骤2：日频 PIT 阶梯保持
- 基础算子：无算术（复制/对齐）；
- 本步误差 `0`；累计误差 `E2 = E1`（误差不增加）。

#### 步骤3：一阶差分 `diff(I039,1)` → 展开为 `I039 - lag(I039,1)`
- 基础算子：`lag`（延迟1期，无误差新增） + `-`（减法）；
- 对每个观测t：
  - 参考差值 `ref_diff = ref_ratio_t - ref_ratio_{t-1}`（精确分数）；
  - 候选差值 `cand_diff = cand_ratio_t - cand_ratio_{t-1}`（binary64）；
  - 本步实测误差 `e3 = |Fraction.from_float(cand_diff) - ref_diff|`；
  - 局部舍入界 `ρ` = 减法结果的 `0.5 ulp`（结果非0时；结果0取最小次正规数保守界）；
  - 累计误差上界：
    ```text
    E3 = E1(t) + E1(t-1) + ρ
    ```
    含义：当前期比值误差 + 前一期比值误差（减法导数为1和-1，误差相加） + 减法本身的一次局部舍入上界；
  - 检查 `e3 ≤ E3`，满足即 `PASS`。
- 样例第二条（2013-02-28）：
  - 当期比值误差 `1.47e-15` + 上期 `6.96e-16` + 局部 `ρ` → `E3 ≈ 2.225e-15`；
  - 实际差分误差 `7.77e-16 ≤ E3`，`PASS`。

#### 步骤4：阈值 `threshold(diff,0)` → 展开为 `0 < diff`
- 基础算子：`<`（离散比较）；
- 参考区间：`[ref_diff - E3, ref_diff + E3]`；
- 判定规则：
  - 若区间下界 `>0`：所有可能值都判1；候选必须为1；
  - 若区间上界 `≤0`：所有可能值都判0；候选必须为0；
  - 若 `L ≤ 0 < U`：跨越阈值，返回 `THRESHOLD_UNCERTAIN`；
  - 候选与确定结果不一致→`THRESHOLD_FLIP`；
- 该步骤不新增浮点误差；累计误差仍是 `E3`；
- 整个I039链路166条观测×4步=664行全部 `PASS`，最大累计误差上界 `7.24e-15`，无阈值翻转。

这一例完整展示了：**基础算子（`/`、`*`、`-`、`lag`、`<`）的局部误差 → 每一步按公式累加 → 得到每个节点的累计误差上界 → 再对离散阈值做区间翻转检查**。

---

## 5. 公式树如何拆开（直接调用 mathjs）

### 5.1 mathjs负责什么

`oplib/src/ast.mjs` 中的 `parseFormula(expr)` **直接调用 `mathjs@15.3.0` 的 `parse`**：

- 解析公式字符串、运算优先级、括号、三元表达式、函数调用；
- 构建 mathjs AST；
- **只负责语法解析，不负责求值**；金融算子语义由本库实现。

### 5.2 拆树流程

在 `oplib/src/formula-tree.mjs`：
1. 检查 AST 白名单节点、有限数值常量、未知符号、参数个数、窗口/滞后字面量；
2. 逐点复合算子展开为15个逐点原语；
3. 时间/记忆算子展开为 `lag/roll_*` + 逐点运算（如 `diff/pct_change/sma/ts_mean/ts_zscore/ts_cv/ts_range_position/...`）；
4. 无法简单宏展开的复杂算子落到控制层原语 `window_apply/state_apply/panel_apply/linear_apply/special_apply` 并把规则名写入 `rule`；
5. 输出统一树 `{expr, tree, symbols, functions, nodes}`；所有节点 `op` 必须属于29个原语集合；限制节点数10000/深度256。

### 5.3 I039 转树示例

```text
threshold(diff(I039,1), 0)
   → 0 < diff(I039,1)
   → 0 < (I039 - lag(I039,1))
```

最终树：
```json
{
  "type": "operator",
  "op": "<",
  "args": [
    {"type": "constant", "value": 0},
    {
      "type": "operator",
      "op": "-",
      "args": [
        {"type": "symbol", "name": "I039"},
        {
          "type": "operator",
          "op": "lag",
          "args": [
            {"type": "symbol", "name": "I039"},
            {"type": "constant", "value": 1}
          ]
        }
      ]
    }
  ]
}
```

---

## 6. 拆完之后如何完成计算

### 6.1 总体流程

```text
数据面板 + 日期/口径
        │
        ├─ 输入校验：列名、长度、T/N形状、NaN/Inf、日期
        │
        ├─ mathjs.parse(expr) → AST
        │
        ├─ formula-tree.lower() → 只含29个基础原语的生成树
        │
        ├─ evaluateFormulaTree(tree, data, {dates, T, N})
        │     后序遍历：
        │       逐点原语：逐元素计算 + NaN/域规则 + 广播
        │       记忆原语：按时间轴滚动/递推
        │       控制原语：先求值子参数，再按 rule 调注册实现
        │
        ├─ 输出归一化：标量扩展为长度T；形状校验；非有限→NaN
        │
        └─ 精度认证：独立Python参考、误差预算、逐步trace、阈值检查
```

### 6.2 求值器逐步规则

`oplib/src/formula-tree-eval.mjs`：
1. **常量**→有限数值标量；
2. **符号**→数据列（标量/长度T向量/T×N矩阵）；
3. **逐点原语**：
   - `+ - * / exp ln log1p pow round if < sin cos floor isnan`；
   - 任一输入非有限→`NaN`（`isnan` 除外）；
   - 除零→`NaN`；`ln/log1p` 定义域外→`NaN`；`pow` 负数非整数指数→`NaN`；`if` 条件NaN→`NaN`；
   - 标量与数组/矩阵自动广播；
4. **记忆/窗口原语**：
   - `lag/cal_lag/roll_sum/roll_var/roll_quantile/roll_rank/roll_cov/rec_ema`；
   - 一维按时间 `t=0..T-1`；二维矩阵逐列执行；
   - 严格尾随窗口/预热/缺失规则；
5. **控制层原语**：
   - 先递归求值参数子树；
   - 再调用 `OPS.get(rule).fn(evaluatedArgs, ctx)`，`ctx` 含 `T/N/dates`；
   - 例：`window_apply(rule='rsi', close, 5)` 调 `OPS.get('rsi').fn([close,5], ctx)`；
6. **根节点**：
   - 标量扩展成长度 `T` 的序列；
   - 矩阵校验 `T×N`；
   - 所有非有限输出归一为 `NaN`；
   - 返回 `{values, shape, T, N, symbols, functions, nodes}`。

### 6.3 I039 从树到值的具体计算

树：`0 < (I039 - lag(I039,1))`  
数据：`I039 = [9.784400427..., 10.438783563..., ...]`

后序遍历：
1. `I039` → `[9.7844..., 10.4388..., ...]`；
2. `lag(I039,1)` → `[NaN, 9.7844..., ...]`；
3. `-` → `[NaN, 0.654383..., ...]`；
4. `<`（与0比较）→ `[NaN, 1, ...]`；
5. 输出长度T的0/1因子序列；与 `evaluateFormula('threshold(diff(I039,1),0)')` 一致。

### 6.4 复杂公式的计算示例

```text
ts_cv(log1p(ts_zscore(ts_direction_consistency(I082,5),5)),5)
```

展开层次：
1. `ts_direction_consistency(I082,5)` → `window_apply/state_apply` 控制层规则；
2. `ts_zscore(...,5)` → `(x - roll_sum(x,5)/5) / pow(roll_var(x,5), 0.5)`；
3. `log1p(...)` → 逐点 `log1p`；
4. `ts_cv(...,5)` → `pow(roll_var(z,5),0.5) / abs(roll_sum(z,5)/5)`；
5. 逐日输出。

### 6.5 为什么能和完整DSL引擎一致

- 逐点/宏展开保持原算子数学定义与NaN/定义域规则；
- 控制层规则复用同已验证实现；
- `formula_tree_eval.mjs` 测试与 `evaluateFormula` 逐值比对；
- Step4去重1,904条公式在T=320合成数据上树求值 vs 完整DSL逐值一致（NaN模式一致，相对误差阈值1e-9内）；
- 另有 Python 独立参考误差认证，防止“候选引擎自己对自己”。

---

## 7. 当前验证通过率

| 检查项 | 结果 | 通过率 |
|---|---|---:|
| 基础算子独立参考误差（39个基础算子×3十进制用例，Fraction+mpmath 80位） | 39/39 PASS；最大绝对误差4.44e-16；最大相对误差1.93e-16 | 100% |
| I039逐步累计误差链路（166观测×4步） | 664/664 PASS；最大累计上界7.24e-15；无阈值翻转 | 100% |
| Step4公式转树覆盖（唯一公式1904条） | 1904/1904；树节点只含29个基础原语 | 100% |
| 最小基组树 vs 完整DSL引擎一致性（T=320） | 1904/1904一致（NaN模式一致，相对误差<1e-9） | 100% |
| causality公式 | 127/127通过 | 100% |
| edge cases | 37/37通过 | 100% |
| precision_cases（边界数值回归） | 17/17通过 | 100% |
| precision_certification | 通过 | 100% |
| native parity（既有记录） | 600/600一致，最大误差≈3.5e-14 | 100% |

> **边界声明**：以上为当前测试/认证范围内的工程通过率，不是对所有可能输入的数学证明。记忆/窗口/横截面/线性代数原语与控制层每个 `rule` 的独立Python参考误差表尚未全部完成，仍标记 `UNVERIFIED`；Excel回读/时点/精度升级恢复亦待补。未补齐前不应宣称“全量235算子已认证通过”。

---

## 8. 安装、自检与文档索引

```bash
cd oplib && npm ci && cd ..
pip install -r requirements.txt
node oplib/bin/quant-opl.mjs version
bash oplib/test/run_all.sh
python3 oplib/test/precision_certification.py
```

文档：
- `docs/02_算子库架构与API.md`
- `docs/03_算子手册.md`（235算子口径）
- `docs/08_J分支融合与公式树覆盖评估.md`
- `docs/09_数值精度认证系统融合报告.md`
- `docs/10_最小基础算子基组重构报告.md`

许可与声明：代码 MIT；主要依赖 mathjs 15.3.0、mpmath、numpy等；本仓库是研究/验证工具，不构成投资建议。
