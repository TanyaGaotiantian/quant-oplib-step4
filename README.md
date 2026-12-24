# quant-oplib-step4

量化金融算子库、结构化公式树和数值稳定计算引擎。项目登记 235 个算子，并提供带可得时点管理的三列 Excel 输入输出。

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


算子注册表位于 `oplib/src/ops/registry.mjs`。它登记规范名称、别名、参数约束、形状、时间依赖、初始化、缺失值、数值内核，以及展开规则。CLI 的算子目录与算子手册从注册表生成。

基础运算包括 `+`、`-`、`*`、`/`、`exp`、`ln`、`if`、`<`、`sin`、`cos`，并保留具有独立数值语义的 `pow`、`log1p`、舍入与缺失判断。结构化展开另外使用历史索引、窗口、排序、面板、有界迭代和递推状态。逐算子的展开状态及剩余限制见[数值稳定引擎验收](docs/12_数值稳定引擎验收.md)。

每个算子按统一模板说明：
1. **算什么**：这个算子的数学意义，配数字例子；
2. **为什么需要它**：为什么它是基础能力；
3. **怎么实现**：代码中逐步怎么做；
4. **边界情况**：哪些输入会得到 `NaN`、报错或特殊处理。

### 2.-1 最直白的理解：逐点算子“只看自己”，时间算子“翻旧账”

把数据想成一张表：每一行是**一天**，每一列是**一个指标/一只股票**。

```text
日期       I039     I082
1月31日    9.78     0.50
2月28日   10.43     0.62
3月31日    9.60     0.55
```

#### 逐点算子：每个格子只看自己
逐点算子就像“对表格里每个格子各自做同一件小事”，**不需要知道前一天、后一天、也不需要看别的列**。

例：`I039 > 10` 就是把 I039 这一列的每个格子分别和10比：

```text
9.78 > 10  → 0
10.43 > 10 → 1
9.60 > 10  → 0
结果：[0, 1, 0]
```

例：`I039 * 2 + 1` 就是每个格子自己乘2加1：

```text
9.78  → 20.56
10.43 → 21.86
9.60  → 20.20
结果：[20.56, 21.86, 20.20]
```

`abs`、`exp`、`ln`、`round`、`if`、`<` 等都属于这一类。**“逐点”就是“一个点对一个点、一行的一格只看这一格”。**

#### 时间算子：要算当前格子，必须去翻它上面/前面的格子
时间算子像“回头看历史记录”。假设同一列 `x = [10, 12, 11, 15, 14]`：


以下的 `t` 是当前观测行号。`k` 表示回退的观测行数，`w` 表示尾随窗口包含的观测行数。日期轴间隔可以不同。例如周一紧接着上一行的周五，周一的 `delay(x,1)` 取周五。输入中实际存在的缺失行仍然占一个位置。

**1）取过去的值**
```text
delay(x,1) = [NaN, 10, 12, 11, 15]
diff(x,1)  = [NaN, 2, -1, 4, -1]
```

**2）取最近 w 条观测（含当前行）**

以 `w=3` 为例，完整窗口依次为 `[10,12,11]`、`[12,11,15]`、`[11,15,14]`。

- `ts_sum(x,3)` 输出 `[NaN,NaN,33,38,40]`。
- `ts_mean(x,3)` 输出 `[NaN,NaN,11,12.67,13.33]`（四舍五入展示）。
- `ts_median(x,3)` 输出 `[NaN,NaN,11,12,14]`。
- `ts_rank` 给出当前观测在窗口内的排名分位，`ts_variance` 计算窗口方差，`rolling_cov` 计算对齐窗口内的协方差。

**3）递推上一步状态**

`ema(x,3)` 在第 3 条观测用前三条的均值 11 建立种子。随后以 0.5 和 0.5 加权当前观测与上一状态，输出 `[NaN, NaN, 11, 13, 13.5]`。

#### 三种“看数方向”的区别
- **逐点**：只看当前格子（同一行同一列的那个数）；
- **时间算子**：看**同一列、前面若干行**（历史窗口/过去值/上一步状态）；
- **横截面算子**：看**同一行、其他列**（同一天其他股票/其他指标）；
- **线性代数/特殊函数**：在窗口或横截面上做拟合、矩阵分解、搜索等更复杂计算。

这样再看后面的“怎么实现”就不会乱：逐点算子就是“循环每个格子套公式”；时间算子就是“沿时间从上往下，带着过去窗口或状态算”。

### 2.0 先看懂实现里的通用规则（看懂后面所有算子）

#### 1）数据有哪几种形状
- **标量**：一个数，如 `3`；
- **向量**：长度 `T` 的时间序列，如 `[10, 12, 11, 15, 14]`；
- **矩阵/面板**：`T × N`，`T` 是日期数，`N` 是同时刻的标的数；如 3 个日期 × 2 个标的：
  ```text
  [[1, 2],
   [3, 4],
   [5, 6]]
  ```

#### 2）逐点算子的通用实现 `mapUnary / mapBinary / mapTernary`
逐点算子（`+ - * / exp ln ...`）不是自己重新写整个数组遍历，而是共用工具函数：

```text
mapUnary(x, f):
    如果 x 是标量: 计算 f(x)，再经 numOut 处理
    如果 x 是向量: 对每个元素计算 f(x[i])，返回同长度向量
    如果 x 是矩阵: 对每个元素计算 f(x[t][j])，返回同形状矩阵

mapBinary(x, y, f):
    标量可以和标量/向量/矩阵配对（自动广播成对应形状）；
    两个向量/矩阵必须形状一致，否则抛形状错误；
    对每个位置计算 f(x_i, y_i)；
    返回与最大形状一致的结果

mapTernary(c, a, b, f):
    三个输入按同样广播规则对齐后逐元素计算 f(c_i,a_i,b_i)
```

其中：
- `normalizeInput`：`null/undefined` 转成 `NaN`；
- 输入数据中的 `±Inf` 在入口校验时报错（`E_BAD_DATA`），不进入算术；
- `numOut(v)`：如果结果是 `NaN`、`Infinity`、`-Infinity`，一律变成 `NaN`；所以本库输出永远没有 Inf；
- 所有算术使用 JavaScript 的 binary64 浮点数（和 Node 一致）。

#### 3）时间算子的通用实现 `applyTS1 / applyTS2`
时间算子对一条序列按时间循环，对矩阵则按列拆分、逐列执行、再拼回矩阵：

```text
applyTS1(x, ctx, 计算函数calc):
    如果 x 是标量: 先广播成长度 T 的常数列（ctx.T 已知）
    如果 x 是向量: 直接得到单列
    如果 x 是矩阵 T×N: 拆成 N 列，每列单独调用 calc，最后按原 T×N 拼回

对于滚动统计算子的每列 v[0..T-1]：
    从 t=w-1 开始计算窗口 [t-w+1 .. t]（含当前行）
    t < w-1 的位置保留 NaN（预热期）
    严格口径下，只要窗口里出现一个非有限值（NaN），该窗口结果就是 NaN
```

#### 4）统一的缺失、定义域、输出规则
- **NaN传播**：普通算术/函数输入有 NaN，输出 NaN（`isnan` 例外，它专门判断 NaN）；
- **定义域错误**：`ln(0)`、`sqrt(-1)`、`pow(-2,0.5)` 等返回 `NaN`，不抛异常、不产生复数；
- **不产生 Inf**：溢出结果经 `numOut` 转成 `NaN`；
- **时间窗口不完整**：`t < w-1` 返回 `NaN`；
- **矩阵规则**：时间算子逐列算，横截面算子逐行算（见控制层）；
- **错误码**：未知符号→`E_UNKNOWN_SYMBOL`；参数个数错→`E_ARITY`；窗口不是字面量→`E_WINDOW_NOT_CONSTANT`；滞后非法→`E_BAD_LAG`；形状不一致可报 `E_SHAPE_MISMATCH` 或 `E_BAD_DATA`。

---

### 2.1 逐点生成函数与常用 DSL 算子

#### 1）`+`
- **算什么**：对应位置相加。例：`[1, 2, NaN] + [3, 4, 5] = [4, 6, NaN]`。
- **为什么需要它**：所有求和、加权、复合公式展开的底层运算。
- **怎么实现**：
  1. 两个输入经归一化（`null→NaN`，Inf输入报错）；
  2. 按形状广播：标量可与任意形状配对；两个数组必须同形状；
  3. 每个位置执行 `numOut(a[i] + b[i])`；
  4. 返回同形状结果。
- **边界情况**：
  - `[1, NaN] + [2,3] → [3, NaN]`（NaN严格传播）；
  - 形状不一致（长度2向量+长度3向量）→报错，不自动截断/补0；
  - `1e308 + 1e308` 溢出→`NaN`；
  - 标量 `1 + [1,2] → [2,3]`（广播）。

#### 2）`-`
- **算什么**：对应位置相减。`[10,12,15] - [1,2,3] = [9,10,12]`；`-x` 转成 `0 - x`。
- **为什么需要它**：差分、偏差、收益变化、比较展开。
- **怎么实现**：
  1. `OperationNode '-'` 映射为 `op:'-'`；
  2. 一元负号在拆树时先构造常量 `0`，再生成 `0 - arg`；
  3. 逐元素调用 `mapBinary(a,b,(x,y)=>numOut(x-y))`。
- **边界情况**：
  - 有 NaN→对应位置NaN；
  - 两个相近数相减会相消，数值本身没错，但相对误差可能很大（例如大数差一点）；
  - 溢出→NaN；
  - 广播规则同 `+`。

#### 3）`*`
- **算什么**：对应位置相乘。`[1,2] * [3,4] = [3,8]`。
- **为什么需要它**：缩放、权重、逻辑与展开（`truth(a)*truth(b)`）、交互项。
- **怎么实现**：`mapBinary(a,b,(x,y)=>numOut(x*y))`；标量广播，数组逐元素；`and(a,b)` 在拆树时变成 `truth(a)*truth(b)`。
- **边界情况**：
  - 任一输入NaN→NaN；
  - 形状不一致→报错；
  - `1e200*1e200` 溢出→NaN；
  - `0 * NaN` 仍为 NaN（不做“0乘NaN等于0”的特殊豁免）。

#### 4）`/`
- **算什么**：对应位置相除，但分母为0时给 `NaN`。`[1,2]/[0,2]=[NaN,1]`。
- **为什么需要它**：收益率、标准差标准化、比值因子、公式 `pct_change` 的底层。
- **怎么实现**：
  1. `/`、`div`、`safe_div` 统一为 `op:'/'`；
  2. 逐元素：若 `x`、`y` 都有限且 `y != 0`，返回 `numOut(x / y)`；否则返回 `NaN`；
  3. 标量/向量/矩阵按相同规则广播。
- **边界情况**：
  - `1/0`、`0/0`、`-1/0` → 全部 `NaN`（不是Inf）；
  - 分母为 `NaN`→`NaN`；
  - 接近零的分母会放大输入和舍入误差；
  - `[1,2]/0`（分母标量0）→ `[NaN, NaN]`。

#### 5）`exp`
- **算什么**：指数函数 `e^x`。`exp(0)=1`，`exp(1)≈2.71828`。
- **为什么需要它**：指数衰减/增长、sigmoid/softplus、稳定化非线性变换。
- **怎么实现**：
  1. 映射为 `op:'exp'`；
  2. `mapUnary(x, v => Number.isFinite(v) ? Math.exp(v) : NaN)`；
  3. 输出再经 `numOut`（若 `exp(1000)` 溢出为 Inf，会转 NaN）。
- **边界情况**：
  - 输入NaN/Inf→NaN；
  - `x>709.78` 左右溢出→NaN；
  - `x=-1000` 下溢为0（有限，保留0）；
  - `exp` 只处理逐点，不涉及形状变化。

#### 6）`ln`
- **算什么**：自然对数 `ln(x)`；DSL里写 `log(x)`。`ln(1)=0`，`ln(e)=1`。
- **为什么需要它**：对数缩放、幂/根号、`log10/log2`、幂变换。
- **怎么实现**：
  1. DSL 的 `log` 归一为 `op:'ln'`；
  2. `mapUnary(x, v => (Number.isFinite(v) && v > 0) ? Math.log(v) : NaN)`；
  3. DSL 的 `log10` 与 `log2` 分别调用 `Math.log10` 和 `Math.log2`。
- **边界情况**：
  - `x=0`→NaN；`x<0`→NaN；
  - 输入NaN→NaN；
  - 极小正数（如 `1e-300`）得到有限负对数约 `-690.77`；
  - 不会返回复数。

#### 7）`log1p`
- **算什么**：`ln(1+x)` 的稳定版本。`log1p(1e-12) ≈ 1e-12`。
- **为什么需要它**：当x极小时，直接 `1+x` 会把 `x` 舍入掉（如 `1+1e-17` 在binary64里还是1），导致 `ln(1+x)=0` 丢失变化；`log1p` 专门保护微小增量。
- **怎么实现**：
  1. DSL 从注册表调用 `log1p`；
  2. `mapUnary(x, v => (Number.isFinite(v) && v > -1) ? numOut(Math.log1p(v)) : NaN)`；`Math.log1p` 内部使用稳定算法；
  3. 不做 `ln(1+x)` 的展开，避免精度损失。
- **边界情况**：
  - `x=-1`→NaN；`x<-1`→NaN；
  - 输入NaN→NaN；
  - 微小输入 `1e-12` 由离线回归测试覆盖；
  - 输出非有限→NaN。

#### 8）`pow`
- **算什么**：实数幂 `x^y`。`2^3=8`，`4^0.5=2`。
- **为什么需要它**：`sqrt`、`cbrt`、`sign_amplitude`、幂变换；集中处理负数/零底数边界。
- **怎么实现**：
  1. DSL 的 `^` 归一为 `op:'pow'`；
  2. 逐元素规则：
     - 任一输入非有限→NaN；
     - `0^0 = 1`；
     - `0^负数 → NaN`；
     - 负底数且指数不是整数→NaN；
     - 否则 `numOut(Math.pow(a,b))`；
  3. DSL 的 `sqrt` 与 `cbrt` 分别调用 `Math.sqrt` 和 `Math.cbrt`。
- **边界情况**：
  - `(-2)^2=4`；`(-2)^0.5→NaN`；
  - `0^0=1`；`0^-1→NaN`；
  - `2^10000` 溢出→NaN；
  - `1^NaN→NaN`（NaN不被特殊当作1）。

#### 9）`round`
- **算什么**：保留n位小数，中点按远离0方向舍入。`round(2.345,2)=2.35`，`round(-2.345,2)=-2.35`。
- **为什么需要它**：需要统一十进制舍入口径，避免不同语言/默认舍入规则不一致。
- **怎么实现**：
  1. DSL 默认 `n=0`。
  2. 在整数小数位数的常用范围内，候选将数字的十进制表示转成整数位，检查余数是否至少为一半，再恢复符号和小数点位置。
  3. 离线参考用精确分数判定原始十进制中点，并核对输入转换误差。
- **边界情况**：
  - 正/负中点都远离0：`2.345→2.35`，`-2.345→-2.35`；
  - 输入NaN→NaN；
  - `n` 过大使 `10^n` 溢出→NaN；
  - Python 离线参考用精确分数实现中点远离零。

#### 10）`if`
- **算什么**：条件选择：`cond` 非0取A，否则取B。例：`if(x>12, 1, 0)` 把 `[10,12,15]` 变成 `[0,0,1]`。
- **为什么需要它**：阈值信号、分段公式、条件分支、比较和逻辑展开的最终选择器。
- **怎么实现**：
  1. `ifelse(cond,a,b)` 归一为 `op:'if'`；三元 `cond ? a : b` 也映射为 `if`；
  2. `mapTernary(cond, a, b, (c,aa,bb) => Number.isFinite(c) ? (c!==0 ? aa : bb) : NaN)`；
  3. 三个参数按标量广播规则对齐；A/B可以是标量/数组/矩阵。
- **边界情况**：
  - `cond` 为NaN→输出NaN（不会擅自选假分支）；
  - `cond=0` 取B，`cond!=0` 取A（包括负数、非整数）；
  - A/B中不用的那个分支如果含NaN不影响结果；被选中的分支含NaN则传播；
  - 形状不一致的A/B/cond会报广播形状错误。

#### 11）`<`
- **算什么**：严格小于判断：`x<y` 成立输出1，否则0。`[10,12,15] < 12 = [1,0,0]`。
- **为什么需要它**：阈值、排序、条件逻辑的起点；其他比较都由它构造。
- **怎么实现**：
  1. `<`/`lt` 直接映射 `<`；
  2. 逐元素：若两者都有限，返回 `x<y ? 1 : 0`；否则返回 `NaN`；
  3. 其他比较在拆树时展开：
     - `a>b → b<a`
     - `a>=b → if(a<b,0,1)`
     - `a<=b → if(b<a,0,1)`
     - `a==b → if((a<b)+(b<a),0,1)`
     - `a!=b → (a<b)+(b<a)`
     - `not(a) → if(a,0,1)`
- **边界情况**：
  - 任一输入NaN→NaN（不是0也不是1）；
  - 相等时输出0；
  - 输出是数值0/1，不是mathjs的布尔值，便于后续算术/逻辑。

#### 12）`sin`
- **算什么**：弧度制正弦 `sin(x)`。
- **入口**：公式树与生产 DSL 均支持 `sin`。
- **怎么实现**：`mapUnary(x, v => Number.isFinite(v) ? numOut(Math.sin(v)) : NaN)`。
- **边界情况**：输入NaN→NaN；输出非有限→NaN；大数按binary64三角函数规则；不产生Inf。

#### 13）`cos`
- **算什么**：弧度制余弦 `cos(x)`。
- **为什么需要它**：同`sin`，通用数学原语。
- **怎么实现**：`mapUnary(x, v => Number.isFinite(v) ? numOut(Math.cos(v)) : NaN)`。
- **边界情况**：同`sin`。

#### 14）`floor`
- **算什么**：向下取整：`floor(1.3)=1`，`floor(-1.3)=-2`。
- **为什么需要它**：`ceil`可由它构造（`0 - floor(0-x)`）；取整、分箱、离散化。
- **怎么实现**：
  1. 直接映射 `op:'floor'`；
  2. `mapUnary(x, v => Number.isFinite(v) ? Math.floor(v) : NaN)`；
  3. `ceil(x)` 在数学上等于 `0-floor(0-x)`，DSL 实现直接调用 `Math.ceil`。
- **边界情况**：
  - 输入NaN→NaN；
  - 负小数按向下取整：`-1.3→-2`（不是-1）；
  - 整数保持不变；输出有限整数；
  - 输出不会出现Inf。

#### 15）`isnan`
- **算什么**：判断是否为NaN：是返回1，否则0。`[1,NaN,-2]→[0,1,0]`。
- **为什么需要它**：缺失值判断；`isfinite(x)=if(isnan(x),0,1)`、`nan_to_num(x,v)=if(isnan(x),v,x)`由它构造。
- **怎么实现**：
  1. 直接映射 `op:'isnan'`；
  2. `mapUnary(x, v => Number.isNaN(v) ? 1 : 0)`；
  3. 它不会把输出转成NaN，因为它返回离散0/1。
- **边界情况**：
  - 只有真正NaN返回1；`0`、`-0`、有限数返回0；
  - 数据入口已经拒绝±Inf，所以输入层不会出现Inf；如果中间结果溢出，中间结果在`numOut`时已变NaN，因此`isnan`返回1；
  - 向量/矩阵逐元素判断。

---


### 2.2 时间与记忆算子

| 公式推导记号 | 可调用的 DSL |
|---|---|
| `lag(x,k)` | `delay(x,k)` |
| `cal_lag(x,months)` | `cal_lag(x,months)` |
| `row_index()` | 由各内核使用时间索引 `t` |
| `roll_sum(x,w)` | `ts_sum(x,w)` |
| `roll_var(x,w,ddof)` | `ts_variance(x,w,ddof)` |
| `roll_quantile(x,w,q)` | `ts_quantile(x,w,q)` |
| `roll_rank(x,w)` | `ts_rank(x,w)` |
| `roll_cov(x,y,w,ddof)` | `rolling_cov(x,y,w,ddof)` |
| `rec_ema(x,w)` | `ema(x,w)` |

#### 1）`delay(x,k)` 取前 k 条观测

`y[t]=x[t-k]`。例如 `x=[10,12,11,15,14]` 时，`delay(x,2)=[NaN,NaN,10,12,11]`。`k` 为非负整数常量，默认 1。历史索引越界或对应行缺失时输出 `NaN`，`k=0` 返回序列副本。矩阵逐列计算。差分用 `x[t]-x[t-k]`，变化率用 `x[t]/x[t-k]-1` 并检查分母。

#### 2）`cal_lag(x,months)` 按自然月对齐

`months` 为正整数。当前日期是自然月最后一天时，目标日期取回退后月份的最后一天。例如 `2024-02-29 → 2024-01-31`，`2024-03-31 → 2024-02-29`。其他日期优先保留日号，超过目标月天数时截到目标月末。

从升序的 ISO 日期轴中取不晚于目标日期的最后一条观测。目标日没有记录时向前查找；选中行的值缺失时输出 `NaN`。日期轴必须与数据长度一致并严格递增，非法或重复日期会报错，历史范围不足输出 `NaN`。矩阵各列共用同一组历史行索引。

`cal_diff` 用当前值减去对应历史值，`cal_pct_change` 用当前值除以对应历史值再减 1，`cal_yoy(x,12)` 固定回退 12 个自然月。


#### 3）时间下标 `t`

每列从 0 开始编号。滚动斜率、回归和趋势等内核在窗口中使用等步长行下标；矩阵各列共用相同的时间轴。

#### 4）`ts_sum(x,w)` 对最近 w 条观测求和
- **算什么**：`x=[10,12,11,15,14]`，`w=3`：
  `roll_sum(x,3)=[NaN,NaN,33,38,40]`（33=10+12+11，38=12+11+15，40=11+15+14）。
- **为什么需要它**：均值=`roll_sum/w`，方差/标准化/均线差/均线比都先要窗口求和。
- **怎么实现**：
  1. 对每列`v`创建长度T结果数组，先填NaN；
  2. 对每个`t`从`w-1`到`T-1`：
     - 设置`sum=0`、`comp=0`（Neumaier补偿项）、`ok=true`；
     - 循环`i=t-w+1..t`（含当前行）：
       - 若 `!Number.isFinite(v[i])`，窗口结果为 `NaN`；
       - 否则用Neumaier补偿累加：`neumaierAdd(sum,comp,v[i])`；
     - 若`ok`，输出`numOut(sum+comp)`；否则保持NaN；
  3. 矩阵逐列执行；标量输入广播。
- **边界情况**：
  - `w`必须是正整数常量；
  - `t<w-1`（窗口不足）→NaN；
  - 窗口内任意NaN→NaN（不跳过缺失、不部分求平均）；
  - 输出溢出→NaN；
  - 窗口常数时正常求和；
  - `w=1`时`roll_sum(x,1)=x`（逐元素copy）。
- 例：`roll_sum([10,12,NaN,15],2)` → `[NaN,22,NaN,NaN]`（后两个完整窗口都含 NaN）。

#### 5）`ts_variance(x,w,ddof)` 计算最近 w 条观测的方差
- **算什么**：衡量窗口内离均值有多散。`x=[10,12,11,15,14]`，`w=3`，ddof=1：
  - t=2窗口`[10,12,11]`，均值11，偏差`[-1,1,0]`，平方和=2，方差=`2/(3-1)=1`；
  - t=3窗口`[12,11,15]`，均值12.6667，方差≈4.3333；
  - 输出`[NaN,NaN,1,4.3333,4.3333]`。
- **为什么需要它**：波动率、zscore、CV、通道宽度、风险调整因子；两遍算法避免一次公式相消误差。
- **怎么实现**：
  1. 调用`ts_variance`；对每列每窗口`[t-w+1..t]`：
     - 检查窗口全部有限；否则NaN；
     - 若`w-ddof<=0` → NaN；
     - 先平移到窗口首值，再按二的幂缩放并补偿求均值。
     - 中心化后对平方项做补偿求和。
     - 除以 `w-ddof` 并恢复原尺度。
     - 输出`numOut(var)`；
  2. `ts_std` 在归一化尺度开平方后再恢复尺度。`ts_zscore` 使用样本标准差，方差为零时输出 `NaN`。
- **边界情况**：
  - `w` 至少为 2，`ddof` 取 0 或 1，默认 1；
  - 窗口不完整/含NaN→NaN；
  - 常数窗口→方差0；
  - 两遍中心化可保留近常数输入的可表示差异。
  - 输出溢出→NaN；矩阵逐列。

#### 6）`ts_quantile(x,w,q)` 计算最近 w 条观测的分位数
- **算什么**：排序后取分位。`x=[10,12,11,15,14]`，`w=3`：
  - q=0：`[NaN,NaN,10,11,11]`（窗口最小值）
  - q=0.5：`[NaN,NaN,11,12,14]`（中位数）
  - q=1：`[NaN,NaN,12,15,15]`（最大值）
  - q=0.25时用线性插值：排序后按位置 `h=(w-1)*q` 取左右两个数加权。
- **为什么需要它**：中位数、分位数、极值、滚动通道、缩尾、分箱；排序信息无法由均值/方差代替。
- **怎么实现**：
  1. 对每个窗口收集`[t-w+1..t]`的w个值；
  2. 任一值非有限→NaN（strict口径）；
  3. 复制到新数组，按数值升序排序；
  4. type 7 线性插值：
     - `h=(w-1)*q`；
     - `lo=Math.floor(h)`，`hi=Math.ceil(h)`，`frac=h-lo`；
     - 在两个值之间做线性混合，并规避对相反符号极值求差导致的中间溢出。
  5. `numOut`归一化；
  6. `ts_min`、`ts_max`、`ts_median` 和 `ts_range` 的数学定义可与分位数对应，DSL 中各有自己的实现。
- **边界情况**：
  - `q`必须满足`0<=q<=1`，否则`E_BAD_ARG`；
  - 窗口不完整/含NaN→NaN；
  - q=0/1取到精确最小/最大；
  - 并列值排序后保留重复，所以中位数/分位按重复个数计入；
  - 窗口全相等时所有q都等于该常数；`ts_range_position`在min=max时返回0.5（宏里显式处理）。

#### 7）`ts_rank(x,w)` 计算当前值在窗口内的排名分位
- **算什么**：`x=[10,12,11]`在t=2：当前11，窗口内10<11、11=11，排名`(1+0.5*1)/3=0.5`；`x=[12,11,15]`当前15：比它小的有2个、相等1个，排名`(2+0.5*1)/3≈0.8333`；输出0到1。
- **为什么需要它**：判断“今天处于历史高位还是低位”；历史分位因子、`ts_percentile`、`ts_normal_score`、分箱等。
- **怎么实现**：
  1. 对每个窗口`[t-w+1..t]`：
     - 先检查窗口所有值的有限性；有非有限→NaN；
     - 取当前值`cur=v[t]`；
     - 循环窗口每个`v[k]`：
       - `v[k] < cur` → `less++`；
       - `v[k] === cur` → `eq++`；
     - 输出 `out[t] = (less + 0.5*eq) / w`；
  2. 矩阵逐列。
- **边界情况**：
  - 窗口不完整/含NaN→NaN；
  - 并列值（包括当前值和窗口中其它相同值）计0.5权重，所以全部相同=0.5；
  - 当前值本身总在窗口内，所以排名严格大于 0、小于 1；
  - 输出范围为[0,1]；w必须是正整数常量。

#### 8）`rolling_cov(x,y,w,ddof)` 计算最近 w 对观测的协方差
- **算什么**：衡量两列同向变化程度。`x=[10,12,11]`, `y=[1,2,3]`, `w=3`, ddof=1：
  均值x=11,y=2；偏差x=`[-1,1,0]`, y=`[-1,0,1]`；中心化乘积和为 `(-1)*(-1)+1*0+0*1=1`。样本协方差为 `1/(3-1)=0.5`，总体协方差为 `1/3`。
- **为什么需要它**：相关性、Beta、回归截距/斜率、残差、PCA、配对交易；必须同时看两个窗口对齐。
- **怎么实现**：
  1. `applyTS2`把两列按同一时间长度对齐；标量广播；矩阵按列匹配，向量可以广播到矩阵的各列；
  2. 对每个窗口`[t-w+1..t]`：
     - 任一列有非有限值→NaN；
     - `n=w`；如果`n-ddof<=0`→NaN；
     - 两列分别平移、缩放并用补偿求和算归一化均值。
     - 第二遍对中心化乘积用补偿求和。
     - 除以 `n-ddof` 后恢复两列合并尺度。
  3. `ddof=1`（默认）使用样本分母 `w-1`，`ddof=0` 使用总体分母 `w`。其他取值报 `E_BAD_ARG`。
- **边界情况**：
  - 两列长度/矩阵实体数不一致→形状错误；
  - `w` 为正整数，`w <= ddof` 时输出 `NaN`；
  - 窗口含NaN→NaN；
  - 任一列常数时协方差为0；
  - 两列分别按二的幂归一化后再做补偿累加，最终结果超出 binary64 范围时输出 NaN；
  - 相关系数数学上等于 `cov/(std_x*std_y)`（统一分母口径），`rolling_corr` 由自己的 Pearson 内核计算，任一列方差为 0 时输出 `NaN`。


#### 9）`ema(x,w)` 按观测递推

令 `α=2/(w+1)`。每列每段连续有效观测的前 `w-1` 条为预热。第 `w` 条输出这 `w` 条观测的算术平均值，种子使用补偿求和。此后按 `m[t]=α*x[t]+(1-α)*m[t-1]` 更新。

缺失行输出 `NaN` 并清除递推状态。下一段连续有效观测按同一规则重新预热。例如 `ema([NaN,2,4,NaN,8,12],2)` 输出 `[NaN,NaN,3,NaN,NaN,10]`。`w=1` 时逐行返回输入值。

### 2.3 其他递推与控制规则

- `ema_halflife(x,h)` 用 `α=1-2^(-1/h)`，`h` 按观测行计。`ewma(x,α)` 使用给定的权重。两者都以每段首个有效观测作为种子。
- 技术 EMA（MACD、Keltner、TRIX、TSI）使用同一 EMA 规则。Wilder 平滑（ATR、RSI、ADX、DI）用前 `w` 个连续有效派生值的均值作为种子，更新权重取 `1/w`。RSI 的输入是相邻价格变化，每次预热需要 `w+1` 条连续有效价格。多级指标的每级从自身输入开始计数。
- `ts_kalman` 从每段首个有效值输出初始水平，协方差 `P=0`。`ts_holt` 从每段首个有效值输出水平，第二条观测将趋势初始化为两条观测之差，后续按 Holt 公式更新水平和趋势。
- 窗口、横截面、线性代数与迭代规则由注册算子处理。具体定义域、时间索引和缺失规则见[算子手册](docs/03_算子手册.md)与[可得时点接口](docs/09_数值精度认证.md)。

### 2.4 常见复合算子的数学关系

下表用第 2.2 节的记号说明数学关系。实际可执行的展开可通过第 3 节的 `tree` 命令查看。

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
| `pct_change(x,k)` / `roc(x,k)` / `returns(x)` | `x / lag(x,k) - 1`；`returns(x)` 固定取 `k=1`，时间跨度来自相邻观测，如月频即相邻月度观测的变化率 |
| `diff2(x,k)` | `diff(diff(x,k),k)` |
| `yoy(x)`/`yoy_of_yoy(x)` | `pct_change(x,12)` / `pct_change(pct_change(x,12),12)` |
| `sma(x,w)`/`ts_mean(x,w)` | `roll_sum(x,w)/w` |
| `ts_min/ts_max/ts_median(x,w)` | `roll_quantile(x,w,0/1/0.5)` |
| `ts_range(x,w)` | `roll_quantile(x,w,1)-roll_quantile(x,w,0)` |
| `ts_zscore(x,w)` | `(x-roll_sum(x,w)/w)/pow(roll_var(x,w),0.5)` |
| `ts_cv(x,w)` | `pow(roll_var(x,w),0.5)/abs(roll_sum(x,w)/w)` |
| `ts_range_position(x,w)` | `if(hi==lo, 0.5, (x-lo)/(hi-lo))`，`lo=roll_quantile(x,w,0)`,`hi=roll_quantile(x,w,1)` |
| `rsi(x,w)` | 相邻差值拆成涨幅与跌幅，分别做 Wilder 平滑，再取 `100*平均涨幅/(平均涨幅+平均跌幅)`；两者均为零时取 50 |
| `pca_score(w,x,y)` | 每个尾随窗口内标准化输入并计算第一主成分得分 |

---

## 3. 公式解析、展开与生产执行

Math.js 解析 DSL。注册表及参数合约定义每个算子的数学公式和输入约束。结构化树用窗口、排序、矩阵分解和递推等控制节点表达复合算子。235 个算子均有注册内核及可执行的结构化树。树节点包括通用的矩阵求解、秩与分组、状态递推，以及带定义域和时点限制的稳定重写。

```bash
node oplib/bin/quant-opl.mjs validate --formula 'ts_zscore(ema(x,5),20)' --symbols x
node oplib/bin/quant-opl.mjs tree --formula 'ts_zscore(ema(x,5),20)' --symbols x --text
node oplib/bin/quant-opl.mjs eval --input payload.json --output result.json
node oplib/bin/quant-opl.mjs excel --input job.json
```

Excel 流程从三列源数据开始，由模型确定公式并完成注册表校验。引擎从已校验 AST 生成结构化树，调用稳定计算内核，计算结果可得时点，再写出「日期、数据、可得时点」和审计 JSON。回测必须给出 `available_at` 和 `decision_at`，只有决策时点已可得的有限结果填入数据列。两个双向滞后算子保持原行索引，最早可得时点为全部搜索数据齐备时。详见[时点规则与调用示例](docs/09_数值精度认证.md)。

## 4. 安装与开发验证

```bash
npm --prefix oplib ci
python -m pip install -r requirements.txt
bash oplib/test/run_all.sh
```

- [算子库架构与 API](docs/02_算子库架构与API.md)
- [235 个算子的定义与参数](docs/03_算子手册.md)
- [数值稳定引擎验收](docs/12_数值稳定引擎验收.md)
- [结构化展开与稳定重写](docs/13_结构化展开与稳定重写.md)

---

## 5. 统一回测模块（J 分支增量集成）

在保留原有 235 因子算子、mathjs 解析、结构化展开、稳定重写、PIT 可得时点与三列 Excel 接口的基础上，新增回测公式模块（目录 `oplib/src/backtest/`），**回测生产指标值只由编译后的回测 AST 经确定性执行器 `evaluateAst` 计算**；基础算子/稳定统计/时间戳解析复用主体 `resolveOperator`/`OPS`、`stats.mjs`、`dates.mjs`，不新增因子基础算子。

- 统一数学定义库：[`oplib/src/backtest/definitions.mjs`](oplib/src/backtest/definitions.mjs)
  - 交易制度：仓位（LONG_ONLY/LONG_SHORT/CONTINUOUS）、成交（SAME_CLOSE/NEXT_OPEN/NEXT_CLOSE）、调仓（DAILY/WEEKLY/MONTHLY）、成本（ZERO_COST/PROPORTIONAL/ASYMMETRIC）、现金（ZERO_RETURN/INTEREST_RETURN）、期末（MARK_TO_MARKET/FORCE_CLOSE）
  - 基准：BUY_AND_HOLD、EXTERNAL_INDEX、CASH、FIXED_WEIGHT、INITIAL_PORTFOLIO（统一输出 `benchmarkReturns` 与共享 `benchmarkNav`）
  - 16 项固定 ID 评价指标与可执行 AST 模板：`SHARPE`（1/13/14 共用）、`NONZERO_RATIO`（2/7 共用）、`MEAN_RUN_LENGTH`（3/5/6 共用）等
  - 结构化控制节点：`ASOF_ALIGN/EXECUTION_ALIGN/REBALANCE_MASK/RUN_LENGTH/STATE_TRANSITION/SCAN/TRADE_GROUP/FILTER/FIELD/PIPELINE/END_REGIME`；其中 `SCAN` 统一表达 `S_t=f(S_{t-1},X_t,θ)`，状态更新由 AST 表达式显式声明
- 固定配置 Schema/字段映射：[`oplib/src/backtest/schema.mjs`](oplib/src/backtest/schema.mjs)（`regime/benchmark/evaluation/metrics/data`；`available_at→availableAt`、`decision_at→decisionTimes` 等固定别名；缺失配置返回 `detail.missingFields` 清单）
- 编译器与执行器：[`compiler.mjs`](oplib/src/backtest/compiler.mjs)、[`engine.mjs`](oplib/src/backtest/engine.mjs)
  - 配置校验 → 制度兼容性 → 子树选择 → 参数绑定 → 展开校验 → AST 派生时间依赖 → 内核校验转换 → 安全 CSE → 确定性执行
  - 输出包含指标与边界原因、策略/基准序列、可得性报告、`runRecord`（输入数据哈希/规范化配置/版本/完整 AST/astHash/环境/时间对齐/CSE 命中统计/异常）与 `productionReady`/`unresolvedConfirmations`
- 自动生成定义与手册：`oplib/scripts/generate-backtest-definitions.mjs` → `docs/backtest_definitions.json`、`docs/12_回测模块算子手册.md`（`--check` 已加入测试）
- 源码审查/迁移对照/设计：[`docs/11_回测模块源码审查与设计.md`](docs/11_回测模块源码审查与设计.md)
- 集成验证报告与文件清单：[`docs/14_回测模块集成与验证报告.md`](docs/14_回测模块集成与验证报告.md)

### 5.1 调用方式

```js
import { runBacktest, compileBacktestConfig, executeBacktest } from './oplib/src/backtest/index.mjs';
const res = runBacktest(config, data);              // 编译+确定性执行
const plan = compileBacktestConfig(config, { data }); // 编译计划（含机器可读 AST 与哈希）
const out = executeBacktest(plan, data);
console.log(res.metricsList, res.strategy.nav, res.certification, res.runRecord);
```

```bash
node oplib/bin/quant-opl.mjs backtest --input examples/backtest_sample.json
node oplib/bin/quant-opl.mjs backtest --input examples/backtest_sample.json --validate
node oplib/bin/quant-opl.mjs backtest --input examples/backtest_sample.json --compile
node oplib/scripts/generate-backtest-definitions.mjs --check
```

```python
import quant_oplib as q
res = q.run_backtest(config, data)          # 通过 Node 确定性 AST 引擎执行，不在 Python 重写公式
info = q.validate_backtest_config(config, data)
plan = q.compile_backtest_config(config, data)
```

```bash
npm --prefix oplib run test:backtest
bash oplib/test/run_all.sh
```

### 5.2 业务口径待确认

原文未明确的口径登记在 `definitions.mjs::AMBIGUITIES`（U01–U14）与 `docs/12_回测模块算子手册.md` 第 5 节。当前为迁移兼容提供显式默认实现，但结果中 `productionReady=false` 且输出 `confirmationRequired/unresolvedConfirmations`；仅当在 `evaluation.confirmedBusinessRules` 中逐条列出已确认 ID 后才标记 `productionReady=true`。宽泛 `allowUnconfirmedCombos` 开关已移除；`NEXT_OPEN + INTEREST_RETURN` 因口径未确认保持拒绝。详细限制见 docs/14 第 5 节。
