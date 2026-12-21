# quant-oplib-step4

量化金融算子库、最小基础算子公式树与数值精度认证工程。

> 本仓库不包含行情缓存、运行数据、研报内容或密钥。`examples/I039_monthly_original.csv` 仅用于可复现的精度认证演示。

---

## 1. 起点：大模型确定因子构造的方程

整个系统从“大模型确定因子构造方程”开始，而不是从某个写死的 Python 脚本开始。

### 1.1 输入是什么

大模型需要给出三类信息：

1. **因子公式（数学方程）**：必须写成 `quant-oplib` 支持的 DSL，例如：
   ```text
   threshold(diff(I039, 1), 0)
   ```
   或：
   ```text
   ts_cv(log1p(ts_zscore(ts_direction_consistency(I082, 5), 5)), 5)
   ```
2. **原始数据面板**：列名必须与公式里的符号一致，例如 `I039`、`close`、`volume`、`open`、`high`、`low`、`oi` 等。
3. **时间与口径信息**：日期列、可得时点、窗口长度集合（如 `{5,10,20,30,50,60,100,120,200,252}`）、滞后参数、数据单位等。

### 1.2 大模型要确定的“方程”长什么样

例如 10年美债期货 Step4 中唯一通过闸门的因子：

- 含义：短期国债占未偿债务比例（I039）的一阶差分是否大于 0；
- 公式：`threshold(diff(I039, 1), 0)`；
- 输入：I039 的日频 PIT 对齐序列；
- 数据计算：
  1. 月度原始比值：`I039 = 短期国债余额 / 国债总额 × 100`；
  2. 日频 PIT 阶梯保持到首个可用交易日；
  3. 一阶差分：`I039(t) - I039(t-1)`；
  4. 阈值：`diff > 0 ? 1 : 0`。

大模型负责把金融逻辑写成这样的 DSL 方程；**方程如何拆树、如何计算、如何检验误差，由下面的确定性代码完成**。

### 1.3 入口调用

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

Node 侧：

```js
import { evaluateFormula } from "./oplib/src/index.mjs";
const out = evaluateFormula("threshold(diff(I039, 1), 0)", { I039: i039Values });
```

---

## 2. 基础算子：每一个是怎么构造的、误差怎么算

### 2.1 最小基础算子基组总览

经过重构，公式树只允许出现以下 **29个最小基础算子原语**（定义在 `oplib/src/minimal-basis.mjs`）：

- **逐点基础算子（15个）**：`+`、`-`、`*`、`/`、`exp`、`ln`、`log1p`、`pow`、`round`、`if`、`<`、`sin`、`cos`、`floor`、`isnan`
- **记忆/控制基础算子（14个）**：`lag`、`cal_lag`、`row_index`、`roll_sum`、`roll_var`、`roll_quantile`、`roll_rank`、`roll_cov`、`rec_ema`、`window_apply`、`state_apply`、`panel_apply`、`linear_apply`、`special_apply`

所有其他算子（235个注册算子中的绝大多数）都不再作为公式树节点出现，而是：

- 能在本基组内精确表达的，展开成**基础算子组合**；
- 需要时间/状态/面板/线性代数控制的，作为控制层原语的 `rule` 参数进入树中。

### 2.2 逐点基础算子（15个）逐一说明

以下逐点算子都作用于标量或数组逐元素；`NaN` 传播、非有限输出转 `NaN`、定义域错误返回 `NaN`。

#### 1）`+`：逐元素加法
- **语义**：`(x + y)_i = x_i + y_i`；任一输入非有限则结果 `NaN`。
- **树中构造**：mathjs AST 中的 `+` 节点直接映射为 `op: '+'`。
- **在公式中的用途**：所有加法、复合公式的求和部分、逻辑展开的中间步骤。
- **误差**：候选为 IEEE binary64 加法，参考为 Python `Fraction` 精确十进制加法路径（纳入基础算子认证代码库的四则测试路径）。

#### 2）`-`：逐元素减法
- **语义**：`(x - y)_i = x_i - y_i`；一元负号展开为 `0 - x`。
- **树中构造**：`OperationNode '-'` 直接映射；`unaryMinus` 由 `0 - arg` 构造。
- **用途**：差分、偏差、收益率差、所有比较展开的中间量。
- **误差**：binary64 减法，参考为精确有理数差；I039链路第3步专门对该步骤做了逐步累计误差认证。

#### 3）`*`：逐元素乘法
- **语义**：`(x * y)_i = x_i * y_i`。
- **树中构造**：直接映射 `op: '*'`。
- **用途**：缩放、权重、逻辑与展开 `truth(a)*truth(b)`、乘积交互。
- **误差**：binary64 乘法；参考为精确有理数乘法路径。

#### 4）`/`：安全除法
- **语义**：`x / y`，但 `y = 0` 或任一输入非有限时返回 `NaN`，不产生 Inf。
- **树中构造**：DSL 的 `/`、`div`、`safe_div` 都归一为 `op: '/'`；`pct_change` 等宏也由它构造。
- **用途**：除法、收益率、标准化、相对量。
- **误差**：基础算子表中 `div` 与 `safe_div` 均由 Python 参考认证，状态 PASS；I039 第1步“原始比值计算”对除以国债总额做了逐步误差认证。

#### 5）`exp`：指数函数
- **语义**：`exp(x)`；输入非有限返回 `NaN`；输出溢出非有限也转 `NaN`。
- **树中构造**：mathjs `exp(x)` 直接映射 `op: 'exp'`；`sigmoid/softplus/sinh/cosh/tanh` 等由它构造。
- **用途**：指数平滑、逻辑变换、稳定化分支。
- **误差**：Python 参考用 `mpmath` 80位 `mp.exp` 与候选 binary64 对比；基础算子表中 `exp` 状态 PASS，绝对值误差在预算 `atol=1e-12, rtol=1e-10` 内。

#### 6）`ln`：自然对数
- **语义**：`ln(x)`，定义域 `x > 0`；`x <= 0` 返回 `NaN`。
- **树中构造**：DSL 的 `log(x)` 归一为 `ln(x)`；`log10/log2/sqrt/cbrt/pow` 等由其构造。
- **误差**：Python 参考用 `mpmath` 80位 `mp.log`；`log` 在基础算子表中 PASS，测试输入包含 `0.1/2.5/9.0`。

#### 7）`log1p`：`ln(1+x)`
- **语义**：`ln(1+x)`，定义域 `x > -1`；保留此原语是为了避免 `x` 极小时 `ln(1+x)` 的相消误差。
- **树中构造**：直接映射 `op: 'log1p'`；`log1p(1e-12)` 精度样例由它直接计算。
- **误差**：Python 参考用 `mpmath` 80位 `log1p`；基础算子表中 `log1p` PASS（含 `1e-12` 微小输入用例）。

#### 8）`pow`：实数幂
- **语义**：`x^y`；负底数且非整数指数→`NaN`；`0^0=1`；`0^负指数`→`NaN`。
- **树中构造**：DSL 的 `^` 归一为 `op: 'pow'`；`sqrt(x)` 展开为 `pow(x,0.5)`，`cbrt` 展开为分支 `x<0 ? -pow(-x,1/3) : pow(x,1/3)`。
- **误差**：Python 参考对可精确整数幂用 `Fraction`，一般幂用 `mpmath`；基础算子表中 `pow` PASS。

#### 9）`round`：十进制四舍五入
- **语义**：`round(x,n)`；中点按远离0方向舍入（如 `-2.345` 保留2位→`-2.35`），先乘 `10^n` 后使用候选库相同的 EPS 处理。
- **树中构造**：`round(x)` 默认 `n=0`，树中为 `op: 'round'` 带两个参数 `(x, n)`。
- **误差**：Python 参考用精确有理数乘 `10^n` 后按“中点远离0”取整；`round` 在基础算子表中 PASS，3个用例全部与参考一致（这是本库中专门发现并修正过参考实现规则的一个算子）。

#### 10）`if`：条件选择
- **语义**：`if(cond, a, b)`；`cond` 非有限→`NaN`；`cond != 0` 选 `a`，否则选 `b`。
- **树中构造**：DSL `ifelse` 归一为 `if`，mathjs 三元表达式 `cond ? a : b` 也映射为 `if`；所有比较/逻辑的展开依赖它。
- **误差**：Python 参考对条件做精确判定；基础算子表中 `ifelse` PASS。

#### 11）`<`：严格小于
- **语义**：`x < y` 返回1，否则0；任一输入非有限返回 `NaN`。
- **树中构造**：`<`、`lt` 归一为 `<`；`> >= <= == !=` 及 `and/or/not` 均由 `< + if + 算术` 展开：
  - `a > b` → `b < a`
  - `a >= b` → `if(a < b, 0, 1)`
  - `a == b` → `1 - ((a<b)+(b<a))`（通过 `if` 构造）
  - `not(a)` → `if(a, 0, 1)`
- **误差**：基础算子表中 `lt/gt/ge/le/eq/ne` 全部用精确 Fraction 比较并 PASS。

#### 12）`sin`：正弦
- **语义**：弧度制 `Math.sin(x)`；非有限→`NaN`。
- **树中构造**：保留自 J 分支的通用三角函数，直接映射 `op: 'sin'`。
- **用途**：当前235个金融算子未使用；仅用于通用数学表达式和公式树兼容性测试。
- **误差**：公式树逐点语义测试覆盖；未单独列入39个金融基础算子误差表（属于通用数学原语，不是金融 DSL 算子）。

#### 13）`cos`：余弦
- **语义**：弧度制 `Math.cos(x)`；非有限→`NaN`。
- **树中构造**：直接映射 `op: 'cos'`。
- **误差**：同 `sin`。

#### 14）`floor`：向下取整
- **语义**：`floor(x)`；非有限→`NaN`。
- **树中构造**：直接映射 `op: 'floor'`；`ceil(x)` 展开为 `0 - floor(0 - x)`。
- **误差**：Python 参考用精确有理数 `math.floor`；基础算子表中 `floor`、`ceil` 均 PASS。

#### 15）`isnan`：缺失判断
- **语义**：`isnan(x)` 返回1当且仅当 `x` 是 NaN，否则0。
- **树中构造**：直接映射 `op: 'isnan'`；`isfinite(x)` 展开为 `if(isnan(x),0,1)`；`nan_to_num(x,v)` 展开为 `if(isnan(x),v,x)`。
- **误差**：Python 参考对 NaN/非NaN 精确判定；基础算子表中 `isnan/isfinite/nan_to_num` 均 PASS。

### 2.3 记忆/控制基础算子（14个）逐一说明

#### 1）`lag(x,k)`：历史取值
- **构造/语义**：`y_t = x_{t-k}`；`k` 必须为非负整数；前 `k` 个位置为 `NaN`；若 `x_{t-k}` 非有限则 `NaN`。对应 DSL 的 `delay(x,k)`；`diff(x,k)` 宏展开为 `x - lag(x,k)`，`pct_change(x,k)` 宏展开为 `x / lag(x,k) - 1`。
- **误差认证**：I039 逐步累计误差链路第3步“一阶差分”用 exact Fraction 作为参考，验证了 lag/差分路径；全链664行 PASS。单独的 lag 原语未再做独立浮点误差表（复制不前不产生新舍入）。

#### 2）`cal_lag(x,k)`：按交易日历偏移。
- **构造/语义**：按日期字段/日历规则取去年同位置或窗口偏移值，对应 DSL `cal_lag`；用于 `cal_diff/cal_pct_change/cal_yoy`。`k` 为整数日历偏移，缺失日期按规则返回 `NaN`。
- **误差认证**：当前未列入独立 Python 误差表（标 `UNVERIFIED`）；通过oracle/一致性测试。

#### 3）`row_index()`：时间下标
- **构造/语义**：返回长度为 `T` 的序列 `[0,1,...,T-1]`；用于把时间趋势放进滚动回归/斜率计算。
- **误差认证**：整数精确构造，无浮点算术误差。

#### 4）`roll_sum(x,w)`：严格窗口求和
- **构造/语义**：尾随窗口 `[t-w+1, t]`；窗口不完整或窗口内任一值非有限→`NaN`；使用补偿求和（Neumaier）求和。`sma`/`ts_mean` 宏展开为 `roll_sum(x,w)/w`；`ts_zscore`、`ts_cv` 等宏也复用该原语。
- **误差认证**：当前未单独代入39个基础算子误差表（标 `UNVERIFIED`）；通过oracle数值测试和与完整DSL引擎的逐值一致性测试。

#### 5）`roll_var(x,w,ddof)`：严格窗口方差
- **构造/语义**：尾随窗口内要求全部有限；采用两遍中心化+补偿求和；默认 `ddof=1`，支持 `ddof=0`；结果下溢负零修正为0。`ts_variance/ts_var` 直接映射本原语；`ts_std` 等由它开方。
- **误差认证**：同 `roll_sum`（未独立列入39基础算子表，标 `UNVERIFIED`；有oracle与一致性测试）。

#### 6）`roll_quantile(x,w,q)`：窗口分位数
- **构造/语义**：窗口内全部有限时对窗口排序，按 type 7 线性插值取分位 `q∈[0,1]`；`q=0` 为最小值，`q=1` 为最大值，`q=0.5` 为中位数。用于 `ts_min/ts_max/ts_median/ts_range/ts_quantile` 等宏。
- **误差认证**：未独立列入39表（`UNVERIFIED`）；通过oracle/一致性测试。

#### 7）`roll_rank(x,w)`：窗口经验分位/排名
- **构造/语义**：计算当前值在窗口中的相对位置；并列采用显式规则；用于 `ts_rank/ts_percentile/ts_normal_score` 等。
- **误差认证**：未独立列入39表（`UNVERIFIED`）；通过oracle/一致性测试。

#### 8）`roll_cov(x,y,w)`：窗口协方差
- **构造/语义**：尾随窗口内两列都有限；用窗口均值做两遍中心化后求协方差；用于 `rolling_cov` 及后续相关系数/回归类算子。
- **误差认证**：未独立列入39表（`UNVERIFIED`）；通过oracle/一致性测试。

#### 9）`rec_ema(x,w)`：递归指数平滑
- **构造/语义**：按窗口 `w` 定义 `alpha = 2/(w+1)`，按时间顺序递推 `m_t = alpha*x_t + (1-alpha)*m_{t-1}`，严格保持缺失/预热规则；对应 DSL `ema`。
- **误差认证**：未独立列入39表（`UNVERIFIED`）；已有边界/精度回归测试覆盖 `ema` 递推、未来扰动和长序列误差。

#### 10）`window_apply(rule, ...)`：窗口/技术指标控制层原语
- **构造/语义**：不是某个具体金融算子，而是“控制层执行器”：按 `rule` 指定的已注册时序/技术算子实现执行，参数已递归求值；树的节点名只允许 `window_apply`，具体规则放在节点 `rule` 字段。例如 `rsi(close,5)` 在树中变为 `window_apply(rule='rsi', close, 5)`；`sma`/`ts_mean`/`ts_min`/`ts_zscore` 等可直接展开的算子则不会落到这里。
- **误差认证**：控制规则复用已通过oracle/边界/一致性测试的实现；逐规则的独立Python误差认证尚未全部完成，当前在精度认证口径下标 `UNVERIFIED`。

#### 11）`state_apply(rule, ...)`：递归状态控制层原语
- **构造/语义**：承载需要递归状态/路径依赖的规则（如 `rsi`、`macd_*`、`adx`、`atr`、`ts_kalman`、`ts_holt`、`ts_hp_trend/cycle` 等）；子表达式先求值，再按规则的时间顺序递推。
- **误差认证**：同控制层说明，逐规则独立参考待补（`UNVERIFIED`）。

#### 12）`panel_apply(rule, ...)`：横截面/分布/尺度/组合控制层原语
- **构造/语义**：对矩阵面板行方向（同一时刻跨实体）执行横截面统计，或执行分布变换/尺度变换/多变量组合；用于 `cs_*`、`winsorize_*`、`box_cox`、`weighted_sum` 等规则。
- **误差认证**：逐规则独立参考待补（`UNVERIFIED`）；通过oracle/一致性测试。

#### 13）`linear_apply(rule, ...)`：线性代数/回归控制层原语
- **构造/语义**：用于滚动回归、斜率、R²、残差、PCA、横截面回归等规则；保留精确的窗口中心化/协方差/特征分解语义。
- **误差认证**：逐规则独立参考待补（`UNVERIFIED`）；已有精度测试覆盖病态回归/PCA部分样例。

#### 14）`special_apply(rule, ...)`：专用函数控制层原语
- **构造/语义**：承载正态分布分位/分布函数、领先滞后最优等专用规则（如 `norm_ppf`、`norm_cdf`、`probit`、`normal_score`、`lead_lag_best_lag/corr`）。
- **误差认证**：逐规则独立参考待补（`UNVERIFIED`）；当前 `precision_controls.py` 已提供相关高精度工具函数，但尚未逐规则全部接入出表。

### 2.4 常见派生算子如何由基础算子构造（举例）

| DSL 算子 | 最小基组展开/构造 |
|---|---|
| `abs(x)` | `if(x < 0, 0 - x, x)` |
| `sign(x)` | `(0 < x) - (x < 0)` |
| `min(a,b)` / `max(a,b)` | `if(a < b, a, b)` / `if(a < b, b, a)` |
| `threshold(x,0)` | `0 < x` |
| `clip(x,lo,hi)` | `min(hi, max(lo, x))` |
| `ceil(x)` | `0 - floor(0 - x)` |
| `log10(x)` / `log2(x)` | `ln(x) / ln(10)` / `ln(x) / ln(2)` |
| `sqrt(x)` | `pow(x, 0.5)` |
| `cbrt(x)` | `if(x < 0, 0 - pow(0 - x, 1/3), pow(x, 1/3))` |
| `sigmoid(x)` | `if(x < 0, exp(x)/(1+exp(x)), 1/(1+exp(-x)))` |
| `softplus(x)` | `if(x > 30, x, if(x < -30, exp(x), log1p(exp(x))))` |
| `diff(x,k)` | `x - lag(x,k)` |
| `pct_change(x,k)` / `roc` / `returns` | `x / lag(x,k) - 1` |
| `diff2(x,k)` | `diff(diff(x,k),k)` |
| `yoy(x)` / `yoy_of_yoy(x)` | `pct_change(x,12)` / `pct_change(pct_change(x,12),12)` |
| `sma(x,w)` / `ts_mean(x,w)` | `roll_sum(x,w) / w` |
| `ts_min/ts_max/ts_median(x,w)` | `roll_quantile(x,w,0/1/0.5)` |
| `ts_range(x,w)` | `roll_quantile(x,w,1) - roll_quantile(x,w,0)` |
| `ts_zscore(x,w)` | `(x - roll_sum(x,w)/w) / pow(roll_var(x,w), 0.5)` |
| `ts_cv(x,w)` | `pow(roll_var(x,w),0.5) / abs(roll_sum(x,w)/w)` |
| `ts_deviation(x,w)` | `x - roll_sum(x,w)/w` |
| `ts_range_position(x,w)` | `if(hi==lo, 0.5, (x-lo)/(hi-lo))`，其中 `lo=roll_quantile(x,w,0)`, `hi=roll_quantile(x,w,1)` |
| `rsi(x,w)` | `state_apply(rule='rsi', x, w)`（控制层规则） |
| `pca_score(w,x,y)` | `linear_apply(rule='pca_score', w, x, y)`（线性代数规则） |

### 2.5 基础算子的误差：统一由 Python 独立认证代码库计算

仓库里的误差不是手填的，而是由以下代码库统一计算：

- `oplib/python/quant_oplib/precision_controls.py`
  - 原始十进制输入用 `fractions.Fraction` 精确保留；
  - 超越函数/开方/幂用 `mpmath 1.3.0` 80位高精度独立参考；
  - 实现误差预算 `budget = atol + rtol * |y|`、区间判定、定义域及阈值翻转状态。
- `oplib/python/quant_oplib/certification.py`
  - 生成39个基础算子的误差表；
  - 生成 I039 逐步累计误差审计。
- `oplib/python/quant_oplib/__init__.py` / 持久 Node worker
  - 候选轨由 Node/mathjs 兼容引擎执行。

运行方式：
```bash
PYTHONPATH=oplib/python python3 - <<'PY'
from quant_oplib.certification import certify_base_operators, trace_i039_steps
rows = certify_base_operators()
print(len(rows))
trace = trace_i039_steps("examples/I039_monthly_original.csv")
print(len(trace))
PY
```

输出文件：
- `docs/certification/base_operator_precision.csv` / `.json`
- `docs/certification/trace_I039_steps.csv` / `.json`
- 报告：`docs/09_数值精度认证系统融合报告.md`

**认证边界（如实说明）**：
- **39个金融基础算子**：全部由上述 Python 认证代码库算出误差，39/39 PASS，最大绝对误差 `4.44e-16`，最大相对误差 `1.93e-16`（默认 `atol=1e-12, rtol=1e-10`）。
- **逐点原语15个**：除了 `sin/cos`（通用数学原语，不参与金融算子表）外，其余均通过展开/对应到上述基础算子认证；算术 `+/-/*//` 的候选计算也遵循同一binary64与精确Fraction参考路径。
- **记忆/控制原语**：`lag`/`diff`/`threshold` 路径在 I039 校验中做了逐步累计误差认证；`roll_*`、`rec_ema` 和各控制层 `rule` 目前主要通过 oracle/边界/一致性测试验证，**尚未全部生成独立的 Python 误差表**，因此未把它们虚报为已认证；补齐时仍用同一个 `certification.py` 框架。

### 2.6 I039真实计算链路的一步一步累计误差

输入：`examples/I039_monthly_original.csv`；公式：`threshold(diff(I039,1),0)`。

1. **步骤1 原始比值**：`I039 = 短期国债余额 / 国债总额 × 100`
   - 候选：binary64 除法乘100；
   - 参考：精确 `Fraction` 比值；
   - 记录本步绝对误差与累计上界。
2. **步骤2 日频PIT阶梯保持**：对齐到首个可用交易日，无算术，误差不变。
3. **步骤3 一阶差分**：`I039(t) - I039(t-1)`
   - 候选：binary64 差；
   - 参考：精确分数差；
   - 累计上界 = 当期比值误差 + 前期比值误差 + 0.5 ulp 局部舍入。
4. **步骤4 阈值**：`diff > 0 ? 1 : 0`
   - 参考区间：`ref_diff ± cumulative_bound`；
   - 若区间跨0则 `THRESHOLD_UNCERTAIN`；
   - 与候选0/1比较，若不一致则 `THRESHOLD_FLIP`。

结果：
- 166条观测 × 4步 = **664行审计记录全部 PASS**；
- 最大累计误差上界：`7.24e-15`；
- 实测每步误差均不超过累计上界；
- 阈值信号无翻转。

字段示例（完整表见 `docs/certification/trace_I039_steps.csv`）：
```text
step, step_name, obs_date, trade_date, candidate, ref_lo, ref_hi,
local_error, error_budget, cumulative_error_bound, status
1, 原始比值计算, ...
2, 日频PIT阶梯保持, ...
3, 一阶差分 diff(I039,1), ...
4, 阈值 threshold(diff,0), ...
```

---

## 3. 树怎么拆开（直接调用 mathjs）

### 3.1 mathjs负责什么

`oplib/src/ast.mjs` 中的 `parseFormula(expr)` **直接调用 `mathjs@15.3.0` 的 `parse(expr)`**：

- 完成公式字符串词法、语法解析；
- 处理运算优先级、括号、三元表达式、函数调用；
- 生成 mathjs AST；
- **mathjs只做语法解析，不做求值**；金融算子语义由 `quant-oplib` 自己定义和实现。

### 3.2 拆树步骤

在 `oplib/src/formula-tree.mjs` 中：

1. **符号与参数校验**：
   - 只允许白名单 AST 节点；
   - 只允许有限数值常量；
   - 检查未知符号、函数参数个数；
   - 窗口参数必须是数字字面量；滞后参数必须是非负整数字面量；可校验 `allowedWindows`；
2. **逐点算子展开**：
   - 例如 `abs(x)` → `if(x < 0, 0 - x, x)`；
   - `threshold(x,0)` → `0 < x`；
   - `sqrt(x)` → `pow(x, 0.5)`；
   - `log10(x)` → `ln(x)/ln(10)`；
3. **时间/记忆/控制算子展开**：
   - `diff(x,k)` → `x - lag(x,k)`；
   - `sma(x,w)`/`ts_mean(x,w)` → `roll_sum(x,w)/w`；
   - `ts_zscore`、`ts_cv`、`ts_range_position`、`ma_diff/ma_ratio` 等展开为 `roll_*` + 逐点运算；
   - 无法简单展开的复杂算子落入 `window_apply/state_apply/panel_apply/linear_apply/special_apply` 控制层原语，具体规则写入节点 `rule` 字段；
4. **输出统一生成树**：
   - 所有节点 `op` 必须属于 `PRIMITIVE_SET`（29个基础原语）；
   - 限制最大节点数10000、最大深度256；
   - 返回 `{expr, tree, symbols, functions, nodes}`。

### 3.3 I039转树示例

输入：
```text
threshold(diff(I039, 1), 0)
```

拆树过程：

```text
threshold(diff(I039,1), 0)
  → 0 < diff(I039,1)
  → 0 < (I039 - lag(I039,1))
```

最终树（简化表示）：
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

命令：
```bash
node oplib/bin/quant-opl.mjs tree --text "threshold(diff(I039, 1), 0)"
```

### 3.4 复杂公式转树示例

```text
ts_cv(log1p(ts_zscore(ts_direction_consistency(I082,5),5)),5)
```

树中节点只会出现：
- 逐点基础原语；
- `roll_sum/roll_var/...`；
- `window_apply/state_apply/...` 控制层原语及其 `rule`。

不会出现 `ts_cv`、`ts_zscore`、`log1p` 之外的未展开高阶节点名；所有高阶金融算子都被展开或收敛到控制层原语。

---

## 4. 拆完之后如何完成计算（完整思路）

### 4.1 总体流程图

```text
原始数据（Decimal文本/数值表）+ 公式字符串
        │
        ├─ Python/Node输入校验：列名、长度、形状、NaN/Inf、日期
        │
        ├─ mathjs.parse(expr) → mathjs AST
        │
        ├─ formula-tree.lower()：
        │     逐点算子 → 展开为逐点基础原语
        │     时间算子 → 宏展开为 lag/roll_* 原语
        │     复杂算子 → 控制层原语 + rule 参数
        │
        ├─ 统一生成树（只含29个基础原语）
        │
        ├─ evaluateFormulaTree(tree, data, dates)
        │     后序遍历每个节点：
        │       · 逐点原语：标量/数组/矩阵逐元素运算
        │       · 记忆原语：按时间轴滚动/递推
        │       · 控制原语：先算子节点，再按rule调用实现
        │     输出 T长序列 或 T×N矩阵
        │
        ├─ 结果后处理：NaN/非有限→NaN、形状校验、输出值
        │
        └─ 精度审计：候选值 + Python高精度参考 + 逐节点/逐期误差
```

### 4.2 数据准备与输入口径

1. **符号对齐**：公式中的每个符号必须能在数据面板中找到同名列；
2. **形状**：每个数据列可以是：
   - 标量（长度1，自动广播）；
   - 长度 `T` 的数组（单序列）；
   - `T × N` 的矩阵（面板，时间 × 实体）；
3. **缺失与有限性**：
   - `null`/`null`/`None` 在输入归一化时转为 `NaN`；
   - 输入中不允许存在 `±Inf`，会报错；
   - `NaN` 合法，表示缺失，按算子规则严格传播；
4. **日期与窗口**：
   - `cal_*` 算子和交易日历相关规则需要 `dates`，其长度必须等于 `T`；
   - 窗口参数必须是字面量（遍历模式下只允许配置的窗口集合）；
   - 滞后参数必须是非负整数。

### 4.3 逐步计算：节点求值规则

`oplib/src/formula-tree-eval.mjs` 的 `evaluateFormulaTree` 采用递归后序遍历：

1. **常量节点**：返回有限数值标量；
2. **符号节点**：从数据面板取对应列；
3. **逐点原语节点**：
   - 对每个元素分别应用函数；
   - 遵循统一规则：
     - 输入非有限→输出 `NaN`（`isnan` 除外）；
     - 除零→`NaN`；
     - `ln/log1p` 超出定义域→`NaN`；
     - `pow` 按负底数/零底数规则处理；
     - `if` 条件为 `NaN`→输出 `NaN`；
   - 标量遇到数组自动广播；
4. **记忆/窗口原语节点**：
   - 对一维序列按时间 `t=0..T-1` 计算；
   - 对二维矩阵逐列执行时间序列计算；
   - 严格尾随窗口 `[t-w+1, t]`；
   - 窗口不完整或窗口内存在 `NaN` → 输出 `NaN`（按算子注册规则）；
5. **控制层原语节点**：
   - 先递归计算所有子参数；
   - 再按节点 `rule` 调用对应注册表实现（带 `ctx={T,N,dates}`）；
   - 例如 `window_apply(rule='rsi', close, 5)` 最终调用 `OPS.get('rsi').fn([close,5], ctx)`；
6. **根节点**：
   - 若结果为标量，扩展成长度 `T` 的序列；
   - 若结果为矩阵，校验 `T × N` 形状；
   - 将所有非有限输出归一为 `NaN`。

### 4.4 用 I039 走一遍“从树到值”

生成树：
```text
0 < (I039 - lag(I039, 1))
```

数据：`I039 = [9.784400427..., 10.438783563..., ...]`

后序遍历：
1. 叶节点 `I039` → 取整列；
2. `lag(I039,1)` → `[NaN, 9.784400427..., ...]`；
3. `-` 节点 → `[NaN, 0.654383135..., ...]`；
4. `<` 节点：`0 < diff` → `[NaN, 1, ...]`（0/1逐日因子值）；
5. 输出级归一化，与完整DSL引擎 `evaluateFormula('threshold(diff(I039,1),0)')` 结果一致。

注意：`threshold`、`diff` 都已经不在最终树中，它们分别被展开为 `<` 与 `- + lag`，最终只由基础原语完成计算。

### 4.5 用复杂公式走一遍

公式：
```text
ts_cv(log1p(ts_zscore(ts_direction_consistency(I082,5),5)),5)
```

拆树后大致结构：
```text
roll_sum? / roll_var? 的逐点组合：
  · ts_direction_consistency(...) → state_apply/window_apply 规则
  · ts_zscore(...,5) → (x - roll_sum(x,5)/5) / pow(roll_var(x,5), 0.5)
  · log1p(...) → log1p 逐点原语
  · ts_cv(...,5) → pow(roll_var(z,5),0.5) / abs(roll_sum(z,5)/5)
```

求值顺序：
1. 先对 I082 做方向一致性规则计算，得到中间序列；
2. 用 `roll_sum/roll_var` 做 5日 zscore；
3. 逐点 `log1p`；
4. 再用 `roll_sum/roll_var` 和逐点运算算 5日 CV；
5. 输出逐日序列。

该条公式已在 Step4 1,904条公式一致性测试中与完整DSL引擎逐值一致。

### 4.6 为什么能保证结果一致

- 所有逐点/宏展开都保持与原算子的数学定义和 NaN/定义域规则一致；
- 控制层原语直接复用已验证的库内实现；
- 公式树测试 `oplib/test/formula_tree_eval.mjs` 对逐点公式、记忆公式和复杂公式做与 `evaluateFormula` 的逐值一致性校验；
- Step4全量 1,904 条公式在 T=320 合成数据上的树求值与完整DSL引擎逐值比对通过；
- 数值精度层用 Python `Fraction + mpmath` 独立参考对39个基础算子和 I039链路做误差审计，不依赖候选引擎自证。

### 4.7 输出格式与Python桥接

- Node `evaluateFormulaTree` 返回 `{values, shape, T, N, symbols, functions, nodes}`；
- Python `quant_oplib.evaluate_formula` / `evaluate_many` 返回 `values_array`、AST/函数列表等；
- 输出只有 `[T]` 或 `[T,N]`，不产生 Inf/复数，非有限统一转 `NaN`；
- `oplib/python/quant_oplib/native_backend.py` 提供 Numba 加速镜像（主工作区既有 parity 600/600）。

---

## 5. 目前检验的正确率/通过率

| 检查项 | 结果 | 通过率 |
|---|---|---:|
| 基础算子独立参考误差认证（39个基础算子 × 3十进制用例，Fraction + mpmath 80位） | 39/39 PASS，最大绝对值误差4.44e-16，最大相对误差1.93e-16 | 100% |
| I039逐步累计误差链路（166观测 × 4步） | 664/664 PASS，最大累计上界7.24e-15，无阈值翻转 | 100% |
| Step4公式转树覆盖（去重1904条公式） | 1904/1904 成功，树节点只含29个基础原语 | 100% |
| 最小基组树 vs 完整DSL引擎一致性（T=320逐值比对） | 1904/1904 一致（NaN模式一致，相对误差阈值1e-9内） | 100% |
| causality公式 | 127/127通过 | 100% |
| edge cases | 37/37通过 | 100% |
| precision_cases（边界/数值回归） | 17/17通过 | 100% |
| precision_certification | 通过 | 100% |
| native parity（既有记录） | 600/600一致，最大误差≈3.5e-14 | 100% |

> **边界声明**：以上通过率是当前测试/认证范围内的工程通过率，不是对所有可能输入的数学证明。记忆/窗口/横截面/线性代数算子以及控制层每个 `rule` 的独立Python参考误差、Excel回读/时点/精度升级恢复等尚未全部完成，仍按文档原则标为 `UNVERIFIED`；在补齐前不能宣称“235个算子全部数学认证通过”。

---

## 6. 安装与自检

```bash
cd oplib && npm ci && cd ..
pip install -r requirements.txt

node oplib/bin/quant-opl.mjs version
bash oplib/test/run_all.sh
python3 oplib/test/precision_certification.py
```

## 7. 文档索引

- `docs/02_算子库架构与API.md`：架构、AST、生成树、求值API
- `docs/03_算子手册.md`：235算子定义与口径
- `docs/08_J分支融合与公式树覆盖评估.md`：J分支融合、生成树演进
- `docs/09_数值精度认证系统融合报告.md`：基础算子误差表、I039累计误差、认证系统融合
- `docs/10_最小基础算子基组重构报告.md`：最小基组29原语、树覆盖与一致性检查

## 8. 资产与许可

- 代码许可：MIT。
- 主要依赖：mathjs 15.3.0（Apache-2.0）、mpmath（BSD）、numpy等。
- 本仓库是研究与验证工具，不构成投资建议。
