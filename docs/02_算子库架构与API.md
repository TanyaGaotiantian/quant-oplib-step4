# 算子库架构与API

## 1. 目录
```
oplib/
├── package.json                  # mathjs 15.3.0
├── bin/quant-opl.mjs             # CLI: catalog/validate/eval/tree/excel/version
├── src/
│   ├── index.mjs                 # 公开API
│   ├── ast.mjs                   # mathjs解析→AST校验→求值
│   ├── formula-tree.mjs          # 将注册算子展开为基础运算和控制节点
│   ├── inputs.mjs                # 数值、形状和时间轴输入校验
│   ├── dates.mjs                 # 日期、UTC 时间戳与月末对齐
│   ├── availability.mjs          # 逐行可得时点和截止时点
│   ├── time-dependencies.mjs     # 分支、窗口及递推的观测依赖
│   ├── stats.mjs                 # 数值稳定的统计/分位/正态分位
│   ├── util.mjs                  # 形状/广播/NaN/有限性工具
│   └── ops/
│       ├── core.mjs              # 标量/逐元素数学
│       ├── timeseries.mjs        # 时序演化/滚动/关系/日历/滤波
│       ├── crosssection.mjs      # 横截面聚合与分布变换
│       ├── technical.mjs         # 经典技术指标
│       ├── scale.mjs             # 缩尾/PCA/组合
│       └── registry.mjs          # 235个算子的注册表与元数据
├── python/quant_oplib/           # Python桥接和三列Excel读写
└── test/                         # 独立Oracle、离线参考及回归测试
```

## 2. 表达式语言（DSL）
- 由 mathjs `parse(expr)` 解析，仅允许安全AST子集。
- 数据列：形如 `close`, `high`, `low`, `open`, `volume`, `oi` 或Step3登记的指标列名（如 `us_real10`）。所有符号必须由数据面板提供。
- 运算：`+ - * / ^`、一元负号、比较 `> >= < <= == !=`、逻辑 `and or not`、条件 `cond ? a : b` 或 `ifelse(cond,a,b)`。
- 函数按注册表查找并区分大小写。`log/ln`、`ifelse/if` 用同一内核，`sin` 与 `cos` 在辅助基础函数中登记，`pow(x,y)` 与 `x^y` 统一使用实数幂。
- 禁止：赋值、代码块、变量定义、字符串、数组/对象、索引、属性访问、未注册函数、未知符号、Inf/复数常量。
- 可通过 `allowedWindows` 限定遍历窗口。启用时窗口参数须是集合内的数字字面量，其他执行仍按注册参数约束检查。
- 示例：
  - `ts_zscore(ts_slope(sma(us_real10, 20), 60), 120)`
  - `safe_div(close - vwap_rolling(high, low, close, volume, 20), close)`
  - `weighted_sum(x, 0.5, close, 0.5)`

### 2.1 生产执行

Node 用 math.js 解析 DSL，由注册表校验参数并调度数值稳定内核。开启可得时点时，时点模块根据同一次计算中的节点依赖标记已就绪、晚到和待数据的行。Excel 从同一个 AST 生成结构化树，输出工作簿和逐行审计。高精度参考和扰动在开发环境执行。

### 2.2 结构化中间表示

`registry.mjs` 将运行内核、参数检查、时间规则和展开规则放在统一的定义项中。mathjs AST 先经过统一校验，然后可调用 `generateFormulaTree` 构建结构化中间表示。节点类型包括 `operator`、`constant`、`symbol`、`history`、`window`、`reduce`、`sort`、`panel`、`matrix`、`iteration` 和 `recurrence`。其中 `history` 区分观测索引与日历回退。

`evaluateFormulaTree` 执行完整展开，`trace: true` 时返回有上限的节点轨迹。轨迹里的 `node` 是树先序遍历的零基位置，共用表达式指向其首次出现的位置。控制内部的 `anchor` 与 `cursor` 表示窗口锚点与循环位置。可用 `maxWork` 和 `maxTraceCells` 设置工作和记录上限。参与正式回测的公式通过 `evaluateFormula` 执行时点检查。使用 `includeTree: true` 可随返回值读取展开。

```bash
node oplib/bin/quant-opl.mjs tree --formula 'ts_zscore(ema(x,5),20)' --symbols x --text
node oplib/bin/quant-opl.mjs tree --formula 'ema(pca_score(10,x,y),5)' --allow-partial
```

输出包含 `complete` 和 `unresolved`。批量入口 `ast-batch.mjs` 读取 `{id,expr,symbols?,allowedWindows?,allowPartial?}` JSONL，`--dsl` 输出原始 mathjs AST。Python 用 `generate_formula_tree` 调用相同的树入口。235 个注册算子的结构和重写条件见[结构化展开与稳定重写](13_结构化展开与稳定重写.md)。

### 2.3 可得时点

`returns(x)` 是相邻观测间隔的简单变化率。`total_return(x,k)` 需要 `k+1` 条观测，`ts_up_ratio(x,w)` 对 `w` 次变化求比例，需要 `w+1` 条观测。

双向搜索在 `[−maxLag,maxLag]` 内比较绝对 Pearson 相关。最佳期数和该期的带符号相关由两个算子分别返回。可得时点模块从全部搜索依赖推导最晚可得时点，尾端未齐返回 `AWAITING_DATA`。调用时标记 `purpose: "backtest"` 并提供 `available_at` 和 `decision_at`，同一规则适用于 Python 对应入口。

## 3. 数据形状与广播
- 一维：`number[]`，按观测行排列，内部 `T × 1`。
- 二维面板：`number[][]`，`[T][N]`（外层时间、内层实体）。
- 标量：可参与逐元素运算并广播。
- 时序算子：对面板按列（每个实体独立）执行；横截面算子：按行（每个观测时点）执行；聚合型横截面算子（cs_mean等）返回每个观测时点一个标量（长度T向量），实体级横截面算子（cs_rank/cs_demean/cs_zscore/cs_resid等）返回 `[T][N]`。
- 输出必须为 `[T]` 或 `[T][N]`，且不得含 `±Infinity`（一律转为NaN）。

## 4. 数值与边界统一约定
1. **缺失值**：输入NaN视为缺失；除横截面聚合算子按文档忽略NaN外，所有时序窗口只要窗口内含NaN即输出NaN（严格不跳过）。滚动窗口历史不足输出NaN。
2. **观测行与滚动窗口**。普通滞后按观测行回退。滚动统计使用含当前观测的尾随窗口 `t-w+1..t`，`w` 为观测行数。T1 折线/分位信号由回测层使用截至上一观测的窗口。
3. **递推指标**。EMA 和 Wilder 平滑以每段前 `w` 个连续有效输入的均值为种子，缺失行重置状态。半衰期 EMA、EWMA 和 Kalman 从每段首个有效值起算。Holt 从每段首值输出水平，第二条观测初始化趋势。
4. **退化情形**：
   - 除0/分母为0 → NaN（`/`、`safe_div`）。
   - 方差为 0 时 z-score 和相关系数为 NaN。CV 的分母为均值绝对值，零均值时为 NaN。
   - `ts_range_position` 区间为0 → 0.5；`ts_rank` 全相等 → 0.5；`boll_percent_b` 通道宽0 → 0.5；`stoch_k` 高低相等 → 50；`williams_r` → -50；RSI 无涨跌 → 50；CMO 无变动 → 0；MFI 无资金流 → 50。
   - `log(x)`要求x>0；`log1p(x)`要求x>-1；`sqrt(x)`要求x>=0；负底数非整数幂 → NaN；`x/0` → NaN；所有失败返回NaN，不返回Inf或复数。
   - `pow(0,0)=1`；`0^负数` → NaN。
   - 因果指标如 `ema_halflife` 以第一个有限值为种子。
5. **统计量口径**：
   - 标准差、方差、协方差默认样本口径。可在签名提供时传 `ddof=0` 选择总体口径。
   - 偏度：调整后的样本偏度（Fisher-Pearson G1，等价 scipy.stats.skew(bias=False)）；峰度：样本超额峰度G2（等价 scipy.stats.kurtosis(bias=False)）。
   - 分位数：线性插值（等价 numpy.quantile method='linear'，type 7）。
   - 滚动秩/分位 `ts_rank`：`( #(x<x_t) + 0.5*#(x=x_t) ) / w`，∈(0,1)；全相等=0.5。
   - 正态分数 `Phi^{-1}(p)` 使用 Acklam 近似和 Halley 修正。
   - `ts_cvar`：窗口内最差 `floor(alpha*w)` 个（至少1个）的均值；`ts_hist_var`：下Alpha分位（线性插值）。
6. **日历算子**。`cal_lag(x,n)` 回退 `n` 个自然月。源日期是自然月末时取目标月末，其余日期保留日号并钳位到目标月末。从日期轴取不晚于目标的最后一条观测，选中行缺失或历史不足时输出 NaN。
7. **窗口/滞后参数**：窗口类算子窗口≥约束（见注册表）；滞后为整数；若公式需要无参数算子，直接调用不带参数版本或使用默认值（如 `hist_vol(close,w)` 默认年化252）。

## 5. 算子分类（共235个）
- base 39：逐元素数学、比较/逻辑、条件、域安全函数、阈值/符号幅度等。
- time_series 90：时序演化、滚动统计、分位/排序、关系/回归/相关/领先滞后、日历、HP滤波/季节调整/Kalman/Holt、风险尾部、条件统计、分箱。
- cross_section 25：截面聚合/排序/ z-score/去均值/分组中性化/回归残差/集中度/广度/尾部贡献、缩尾（部分在scale）。
- distribution 10：保号对数、Box-Cox、Yeo-Johnson、正态分数/CDF、固定z-score、等宽分箱、穿越事件。
- scale 9：滚动min-max/去均值、缩尾（滚动/截面/MAD）、正态分数、正交残差、PCA。
- combine 4：加权和、多变量均值/和、多变量z-score均值。
- technical 58：RSI/CMO/Stoch/Williams/CCI、ATR/波动率、Bollinger/Keltner、OBV/AD/CMF/MFI/VWAP、MACD/TRIX/TSI、Donchian/突破/假突破/背离、ADX/DI、Aroon等。
完整定义见[算子手册](03_算子手册.md)或 `quant-opl catalog`。使用 `node oplib/test/sync_operator_docs.mjs` 同步，`--check` 用于 CI 校验。辅助函数 `sin` 和 `cos` 单独列在 `auxiliary`。

## 6. API
### Node
```js
import { validateFormula, evaluateFormula, evaluateBatch, getCatalog } from './oplib/src/index.mjs';
validateFormula('sma(close, 20)', { symbols: ['close'], allowedWindows: [5,10,20] });
evaluateFormula('ts_zscore(close, 20)', { close: [...] }, { dates: [...], allowedWindows: [...] });
// => { values, shape, T, N, symbols, functions, astJson, ... }
```
### Python
```python
import sys; sys.path.insert(0, 'oplib/python')
import quant_oplib as qlop
res = qlop.evaluate_formula('sma(close, 20)/close', {'close': arr}, allowed_windows=[5,10,20])
# res['values_array'], res['ast'], res['functions']
```
### CLI
```bash
node oplib/bin/quant-opl.mjs catalog
node oplib/bin/quant-opl.mjs validate --formula 'sma(close,20)' --symbols close --windows 5,10,20
node oplib/bin/quant-opl.mjs eval --input payload.json --output result.json
node oplib/bin/quant-opl.mjs excel --input job.json
```
payload: `{dates?, columns:{...}, formula | formulas:[{id,expr}], options:{symbols?, allowedWindows?, includeValues?, includeTree?, purpose?, available_at?, decision_at?, computed_at?}}`。

## 7. 错误码
| 代码 | 含义 |
|---|---|
| E_PARSE | mathjs解析失败/公式为空/太长 |
| E_FORBIDDEN_NODE | 使用了禁止的AST节点（赋值、块、数组、索引等） |
| E_BAD_CONSTANT | 非有限或非数值常量 |
| E_UNKNOWN_SYMBOL | 符号不在数据面板 |
| E_UNKNOWN_FUNCTION | 未注册算子 |
| E_FORBIDDEN_OP | 不支持的运算符 |
| E_UNEXPANDED_OP | 转树时该运算没有定义到生成运算的展开 |
| E_TREE_LIMIT | 表达式树超出节点数量或深度限制 |
| E_ARITY | 参数个数不符合算子签名 |
| E_WINDOW_NOT_CONSTANT / E_WINDOW_NOT_ALLOWED | 窗口参数不是字面量或不在允许集合 |
| E_BAD_LAG | 滞后参数不是非负整数 |
| E_SHAPE_MISMATCH / E_BAD_DATA / E_BAD_SHAPE | 数据形状、长度、类型不一致 |
| E_NONFINITE_INPUT | 输入含 ±Infinity（NaN允许作为缺失） |
| E_OPERATOR_RUNTIME | 算子运行期错误 |
| E_BAD_OUTPUT | 输出形状不符合面板约定 |

时点及 Excel 示例见[数值稳定计算与开发验证](09_数值精度认证.md)。
