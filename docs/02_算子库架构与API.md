# 算子库架构与API

## 1. 目录
```
oplib/
├── package.json                  # mathjs 15.3.0
├── bin/quant-opl.mjs             # CLI: catalog/validate/eval/tree/version
├── src/
│   ├── index.mjs                 # 公开API
│   ├── ast.mjs                   # mathjs解析→AST校验→求值
│   ├── formula-tree.mjs          # 表达式展开为仅含生成运算的树
│   ├── stats.mjs                 # 数值稳定的统计/分位/正态分位
│   ├── util.mjs                  # 形状/广播/NaN/有限性工具
│   └── ops/
│       ├── core.mjs              # 标量/逐元素数学
│       ├── timeseries.mjs        # 时序演化/滚动/关系/日历/滤波
│       ├── crosssection.mjs      # 横截面聚合与分布变换
│       ├── technical.mjs         # 经典技术指标
│       ├── scale.mjs             # 缩尾/PCA/组合
│       └── registry.mjs          # 235个算子的注册表与元数据
├── python/quant_oplib/__init__.py# Python桥接
└── test/                         # 独立Oracle与边界测试
```

## 2. 表达式语言（DSL）
- 由 mathjs `parse(expr)` 解析，仅允许安全AST子集。
- 数据列：形如 `close`, `high`, `low`, `open`, `volume`, `oi` 或Step3登记的指标列名（如 `us_real10`）。所有符号必须由数据面板提供。
- 运算：`+ - * / ^`、一元负号、比较 `> >= < <= == !=`、逻辑 `and or not`、条件 `cond ? a : b` 或 `ifelse(cond,a,b)`。
- 函数：仅允许注册表中的算子；大小写敏感；参数必须是常量、数据列表达式或嵌套算子调用。
- 禁止：赋值、代码块、变量定义、字符串、数组/对象、索引、属性访问、未注册函数、未知符号、Inf/复数常量。
- 窗口参数：必须是数字字面量；遍历模式下检查属于 `ALLOWED_WINDOWS`。
- 示例：
  - `ts_zscore(ts_slope(sma(us_real10, 20), 60), 120)`
  - `safe_div(close - vwap_rolling(high, low, close, volume, 20), close)`
  - `weighted_sum(x, 0.5, close, 0.5)`

### 2.1 生成运算树

`tree` 接收一条数学表达式。mathjs 解析语法和优先级，`formula-tree.mjs` 将其转换为统一的生成树。生成树内部节点分两层：

1. **逐点生成运算（点算子）**：`+`、`-`、`*`、`/`、`exp`、`ln`、`if`、`<`、`sin`、`cos`。逐点复合运算继续下沉到这一层，例如 `abs(x)` 展开为 `if(x < 0, 0 - x, x)`，`a > b` 展开为 `b < a`，`threshold(x, 0)` 展开为 `0 < x`；`log`/`ifelse` 分别归一为 `ln`/`if`，`safe_div` 归一为 `/`，一元负号归一为 `0 - x`，`^` 归一为已注册基础算子 `pow`。
2. **最小基组原语节点**：逐点原语为 `+ - * / exp ln log1p pow round if < sin cos floor isnan`；记忆/面板控制原语为 `lag cal_lag row_index roll_sum roll_var roll_quantile roll_rank roll_cov rec_ema window_apply state_apply panel_apply linear_apply special_apply`。`diff/pct_change/sma/ts_mean/ts_zscore/...` 等派生算子展开为这些原语的组合；复杂时间序列/技术/横截面/线性代数算子作为控制层原语的 `rule` 参数调用（例如 `window_apply(rule='rsi', ...)`），树中不再出现原高阶算子名。窗口/滞后参数仍要求是数字字面量，并校验参数个数及可选 `allowedWindows`。

叶节点是有限数字或输入列名。`args` 按操作数顺序排列，`if` 的顺序是条件、真分支、假分支。`<` 在实数上返回 `1` 或 `0`，`if` 以非零为真，`ln` 的实数定义域是 `x > 0`，三角函数使用弧度。未注册的函数名报 `E_UNKNOWN_FUNCTION`；未注册的运算符/函数返回 `E_UNEXPANDED_OP`。

`evaluateFormulaTree(generated, data, options)` 可直接对生成树求值：
- 点算子节点按上述逐点语义计算（`+ - * / exp ln sin cos < if`）；
- 带历史记忆的基础算子节点按注册表 `OPS` 的真实实现计算（与 `evaluateFormula` 共用同一语义）；
- 形状/广播、NaN/有限性、窗口预热与输出归一化规则与完整 DSL 引擎一致。

因此本融合版中**所有已注册公式都能转换为生成树并求值**：逐点部分全部拆到10个点生成运算；带历史记忆/面板部分保留为已注册基础算子节点。`pct_change(close, 20)` 即 `pct_change` 基础算子节点；如确需纯逐点10算子表达，可在数据面板预计算 `close_lag20` 后改写为 `close / close_lag20 - 1`。`validate` 和 `eval` 使用第 2 节的金融 DSL 和注册表；算子口径见[算子手册](03_算子手册.md)。

```bash
node oplib/bin/quant-opl.mjs tree --formula 'if(x < 0, 0 - x, ln(1 + x))' --symbols x --text
```

省略 `--text` 时返回 JSON。Node API `generateFormulaTree(expr, { symbols })` 返回 `{ expr, tree, symbols, functions, nodes }`。生成树可由 `evaluateFormulaTree(generated, data, options)` 求值：它按 `+,-,*,/,exp,ln,sin,cos,<,if` 的生成语义递归计算，并沿用同一套 NaN/形状/广播规则；它不调用 mathjs 求值，也不处理时间序列/窗口算子（这些算子不在生成树允许集合中）。省略 `symbols` 时从表达式提取列名。批量入口 `node oplib/bin/ast-batch.mjs` 读取 `{id, expr, symbols?}` JSONL，`ast_json` 是树的 JSON 字符串。现有金融 DSL 审计若需要 mathjs AST 格式，可给批量入口传 `--dsl`，该模式支持 `allowedWindows`。

## 3. 数据形状与广播
- 一维：`number[]`，按交易日排列，内部 `T × 1`。
- 二维面板：`number[][]`，`[T][N]`（外层时间、内层实体）。
- 标量：可参与逐元素运算并广播。
- 时序算子：对面板按列（每个实体独立）执行；横截面算子：按行（每个交易日）执行；聚合型横截面算子（cs_mean等）返回每个交易日一个标量（长度T向量），实体级横截面算子（cs_rank/cs_demean/cs_zscore/cs_resid等）返回 `[T][N]`。
- 输出必须为 `[T]` 或 `[T][N]`，且不得含 `±Infinity`（一律转为NaN）。

## 4. 数值与边界统一约定
1. **缺失值**：输入NaN视为缺失；除横截面聚合算子按文档忽略NaN外，所有时序窗口只要窗口内含NaN即输出NaN（严格不跳过）。滚动窗口历史不足输出NaN。
2. **滚动窗口**：`ts_*(x,w)`（及 `sma/ema/wma/...`）使用尾随窗口 `t-w+1..t`（含t）。例外：折线/分位信号规则T1在回测层使用 `t-252..t-1`（不含t），不是算子层行为。
3. **递归指标**：EMA seeded by first w-term SMA；若seed前或之后出现NaN则后续输出NaN（严格污染，不跳过）。部分指标（MACD/TRIX/TSI等）允许前导NaN，使用第一个连续w个有效值作为种子。
4. **退化情形**：
   - 除0/分母为0 → NaN（`/`、`safe_div`）。
   - 方差为0的z-score/corr/CV → NaN（correlation分母为0时NaN）。
   - `ts_range_position` 区间为0 → 0.5；`ts_rank` 全相等 → 0.5；`boll_percent_b` 通道宽0 → 0.5；`stoch_k` 高低相等 → 50；`williams_r` → -50；RSI 无涨跌 → 50；CMO 无变动 → 0；MFI 无资金流 → 50。
   - `log(x)`要求x>0；`log1p(x)`要求x>-1；`sqrt(x)`要求x>=0；负底数非整数幂 → NaN；`x/0` → NaN；所有失败返回NaN，不返回Inf或复数。
   - `pow(0,0)=1`；`0^负数` → NaN。
   - 因果指标如 `ema_halflife` 以第一个有限值为种子。
5. **统计量口径**：
   - 标准差/方差/协方差/OLS/Bollinger等默认 `ddof=1`（与Step5 20日波动率自由度一致；可通过参数传 `ddof=0` 显式切换）。
   - 偏度：调整后的样本偏度（Fisher-Pearson G1，等价 scipy.stats.skew(bias=False)）；峰度：样本超额峰度G2（等价 scipy.stats.kurtosis(bias=False)）。
   - 分位数：线性插值（等价 numpy.quantile method='linear'，type 7）。
   - 滚动秩/分位 `ts_rank`：`( #(x<x_t) + 0.5*#(x=x_t) ) / w`，∈(0,1)；全相等=0.5。
   - 正态分数 `Phi^{-1}(p)` 使用高精度 erf/erfc + Acklam + Halley 精化（全双精度精度）。
   - `ts_cvar`：窗口内最差 `floor(alpha*w)` 个（至少1个）的均值；`ts_hist_var`：下Alpha分位（线性插值）。
6. **日历算子**：`cal_lag(x,n)` 将日期回退n个月（月末截断）并在面板日期中找≤目标的最近一条；若早于面板首日→NaN。适合月度宏观序列按自然月同比/环比。
7. **窗口/滞后参数**：窗口类算子窗口≥约束（见注册表）；滞后为整数；若公式需要无参数算子，直接调用不带参数版本或使用默认值（如 `hist_vol(close,w)` 默认年化252）。

## 5. 算子分类（共235个）
- base 39：逐元素数学、比较/逻辑、条件、域安全函数、阈值/符号幅度等。
- time_series 90：时序演化、滚动统计、分位/排序、关系/回归/相关/领先滞后、日历、HP滤波/季节调整/Kalman/Holt、风险尾部、条件统计、分箱。
- cross_section 25：截面聚合/排序/ z-score/去均值/分组中性化/回归残差/集中度/广度/尾部贡献、缩尾（部分在scale）。
- distribution 10：保号对数、Box-Cox、Yeo-Johnson、正态分数/CDF、固定z-score、等宽分箱、穿越事件。
- scale 9：滚动min-max/去均值、缩尾（滚动/截面/MAD）、正态分数、正交残差、PCA。
- combine 4：加权和、多变量均值/和、多变量z-score均值。
- technical 58：RSI/CMO/Stoch/Williams/CCI、ATR/波动率、Bollinger/Keltner、OBV/AD/CMF/MFI/VWAP、MACD/TRIX/TSI、Donchian/突破/假突破/背离、ADX/DI、Aroon等。
完整定义见 `03_算子手册.md` 或 CLI `quant-opl catalog`。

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
```
payload: `{dates?, columns:{...}, formula | formulas:[{id,expr}], options:{symbols?, allowedWindows?, includeValues?}}`。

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
