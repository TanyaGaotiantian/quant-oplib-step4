# quant-oplib-step4（分支四：成熟库基础算子版）

分支四（git 分支：`branch4`）是最终要保留的完整功能分支。

核心目标：

1. 大模型确定因子构造方程（DSL 公式）；
2. 用 mathjs 解析公式并拆成基础算子树；
3. **所有基础算子（包括所有时间/记忆算子）都直接调用成熟库完成计算**；
4. 复杂公式拆成这些基础算子的组合后，完成完整计算；
5. 本分支不再考虑数值误差、边界误差等研究性问题，按成熟库默认行为计算。

---

## 1. 起点：大模型确定因子构造方程

大模型给出因子公式，例如：

```text
threshold(diff(I039, 1), 0)
```

或复杂公式：

```text
ts_cv(log1p(ts_zscore(ts_direction_consistency(I082, 5), 5)), 5)
```

数据来源是列名与公式符号一致的数据面板，例如：

```python
data = {
    "I039": [...],
    "close": [...],
    "open": [...],
    "high": [...],
    "low": [...],
    "volume": [...],
    "oi": [...],
}
```

统一调用入口：

```python
import sys
sys.path.insert(0, "oplib/python")
from quant_oplib.mature_branch4 import evaluate_formula

res = evaluate_formula("threshold(diff(I039, 1), 0)", data, dates=dates)
print(res["values_array"])
print(res["tree"])          # mathjs解析后拆出的树
print(res["engine"])        # mature-numpy-pandas-scipy
```

---

## 2. 公式树：继续用 mathjs 解析和拆树

### 2.1 解析
`oplib/src/ast.mjs` → `parseFormula(expr)` **直接调用 `mathjs@15.3.0` 的 `parse`**，得到公式 AST。

### 2.2 拆树
`oplib/src/formula-tree.mjs` 将 AST 降为**最小基础算子树**，树中只会出现以下29个基础算子：

- 逐点15个：`+ - * / exp ln log1p pow round if < sin cos floor isnan`
- 时间/记忆9个：`lag cal_lag row_index roll_sum roll_var roll_quantile roll_rank roll_cov rec_ema`
- 控制层5个：`window_apply state_apply panel_apply linear_apply special_apply`

复杂公式的展开例：

```text
threshold(diff(I039,1), 0)
  → 0 < diff(I039,1)
  → 0 < (I039 - lag(I039,1))

diff(x,k)        → x - lag(x,k)
pct_change(x,k)  → x / lag(x,k) - 1
sma(x,w)         → roll_sum(x,w) / w
ts_zscore(x,w)   → (x - roll_sum(x,w)/w) / pow(roll_var(x,w), 0.5)
ts_cv(z,w)       → pow(roll_var(z,w),0.5) / abs(roll_sum(z,w)/w)
```

不能简单展开的复杂算子（例如 `rsi/macd/adx/ts_r2/ts_kalman/...`）以控制层节点出现，例如：

```json
{"type":"operator","op":"state_apply","rule":"rsi",
 "args":[{"type":"symbol","name":"close"},{"type":"constant","value":14}]}
```

具体规则名放在 `rule` 字段，节点类型仍只有这5种控制层基础算子。

---

## 3. 基础算子清单：每个算子调用哪个库的什么函数

实现文件：`oplib/python/quant_oplib/mature_branch4.py`。

### 3.1 逐点基础算子（15个）→ NumPy / SciPy

| 基础算子 | 调用的成熟库函数 | 计算内容 |
|---|---|---|
| `+` | `numpy.add` | 逐元素加法（`np.add(a,b)`） |
| `-` | `numpy.subtract` | 逐元素减法 |
| `*` | `numpy.multiply` | 逐元素乘法 |
| `/` | `numpy.divide` | 逐元素除法（分母0位置置NaN） |
| `exp` | `numpy.exp` | 指数 `e^x` |
| `ln` | `numpy.log` | 自然对数 |
| `log1p` | `numpy.log1p` | `ln(1+x)` 稳定版本 |
| `pow` | `numpy.power` | 幂 `x^y` |
| `round` | `numpy.floor` / `numpy.abs` / `numpy.sign` | 保留n位小数，中点远离0（EPS修正） |
| `if` | `numpy.where` | 条件选择 `cond ? a : b` |
| `<` | NumPy 比较 + `numpy.asarray` | 比较结果转0/1浮点 |
| `sin` | `numpy.sin` | 正弦 |
| `cos` | `numpy.cos` | 余弦 |
| `floor` | `numpy.floor` | 向下取整；`ceil` 由 `0-floor(0-x)` 构造 |
| `isnan` | `numpy.isnan` | 判断NaN，返回0/1浮点 |

### 3.2 时间/记忆基础算子（9个）→ pandas / NumPy

| 基础算子 | 调用的成熟库函数 | 计算内容 |
|---|---|---|
| `lag(x,k)` | `pandas.Series.shift(k)` | 取k天前的值（前k行NaN） |
| `cal_lag(x,months)` | `pandas.DatetimeIndex` + `pandas.DateOffset(months=months)` + `DatetimeIndex.searchsorted` | 按日历取历史值；目标日期缺失时取之前最近可用日期 |
| `row_index()` | `numpy.arange(T)` | 生成 `0..T-1` 时间下标 |
| `roll_sum(x,w)` | `pandas.Series.rolling(w, min_periods=w).sum()` | 最近w天滚动求和 |
| `roll_var(x,w,ddof)` | `pandas.Series.rolling(w, min_periods=w).var(ddof=ddof)` | 最近w天滚动方差 |
| `roll_quantile(x,w,q)` | `pandas.Series.rolling(w, min_periods=w).quantile(q, interpolation="linear")` | 最近w天滚动分位数（线性插值） |
| `roll_rank(x,w)` | `pandas.Series.rolling(w, min_periods=w).apply(...)` + `numpy.sum` | 当前值在窗口中的排名分位 `(less+0.5*eq)/w` |
| `roll_cov(x,y,w,ddof)` | `pandas.Series.rolling(w, min_periods=w).cov(other_series)` | 最近w天协方差 |
| `rec_ema(x,w)` | `pandas.Series.ewm(span=w, adjust=False, min_periods=w).mean()` | 指数平滑递归记忆 |

### 3.3 控制层基础算子（5个）：根据 `rule` 调用成熟库

这5个是控制层入口；具体计算由 `rule` 选择 pandas/NumPy/SciPy 函数完成。

| 控制层基础算子 | 使用的成熟库/函数 | 典型规则示例 |
|---|---|---|
| `window_apply(rule,...)` | `pandas.Series.rolling(...).sum/mean/std/var/skew/kurt/quantile/corr/cov/apply`；`numpy` 向量化运算 | `rolling_corr`→`rolling.corr`；`ts_skew/ts_kurt`→`rolling.skew/kurt`；`ts_std`→`rolling.std`；`winsorize_ts`→`rolling.quantile`+`numpy.clip`；`ts_bin`→`numpy.quantile`；`momentum/breakout/ma_cross/stoch/cci/mfi/cmf/vwap/hist_vol/...`→pandas rolling + numpy |
| `state_apply(rule,...)` | `pandas.Series.ewm(alpha=..., adjust=False)`、`pandas.Series.diff`、`numpy` 数组递推 | `rsi/rsi_sma`→`ewm`/rolling mean；`macd_line/signal/hist`→`ewm`；`trix`→多层`ewm`；`tsi`→`ewm`；`adx/plus_di/minus_di`→`ewm` Wilder；`ts_kalman`→numpy递推循环；`wma`→numpy权重向量；`ema_halflife`→`ewm(alpha=...)` |
| `panel_apply(rule,...)` | `pandas.Series.rolling`、`scipy.stats.norm.ppf/cdf`、`numpy.clip/quantile/sign/log1p` | `ts_normal_score`→`scipy.stats.norm.ppf(rolling rank)`；`ts_minmax`→rolling min/max；`winsorize_ts`→rolling quantile；`signed_log`→`numpy.sign*log1p(abs)`；`weighted_sum`→`numpy`加权和 |
| `linear_apply(rule,...)` | `pandas.Series.rolling.mean/cov/var/corr`；`numpy.linalg.eigh`、`numpy.cov` | `ts_slope/ts_r2/ts_trend/ts_cycle/ts_residual`→rolling cov/var/corr/OLS；`pca_score`→`numpy.linalg.eigh` 特征分解 |
| `special_apply(rule,...)` | `scipy.stats.norm.ppf`、`scipy.stats.norm.cdf` | `probit/norm_ppf`→`stats.norm.ppf`；`norm_cdf`→`stats.norm.cdf` |

> 说明：`control layer` 的每个 `rule` 都优先走 pandas/NumPy/SciPy 实现；本分支已对 Step4 全部 1,904 条去重公式测试，全部可以走成熟库路径计算。若未来出现尚未分派的规则，代码保留回退到 `oplib_fallback` 并在返回结果中标明 `fallback_rule`，作为完整性保险。

---

## 4. 拆完之后如何完成计算

### 4.1 完整流程

```text
数据面板（列名=公式符号） + 公式字符串
        │
        ├─ Node: mathjs.parse(expr) → AST
        ├─ Node: formula-tree → 只含29个基础原语的树 JSON
        │
        ├─ Python: mature_branch4.evaluate_formula(expr, data, dates)
        │     1) _prepare_data：列转NumPy数组，标量广播，确定T
        │     2) 递归后序遍历树：
        │          逐点原语 → NumPy/SciPy 向量化
        │          时间原语 → pandas/NumPy
        │          控制层   → rule分派 pandas/NumPy/SciPy
        │     3) 输出归一化为 [T] 或 [T,N] 列表
        │
        └─ 返回 {ok, values_array, values, engine, tree}
```

### 4.2 递归求值规则
`mature_branch4.py` 中 `_eval_node(node, data, ctx)`：

1. `constant` → Python float；
2. `symbol` → `data[name]`（NumPy数组）；
3. `operator`：
   - 先递归求所有子节点；
   - 按 op 调用对应的 NumPy / pandas / SciPy 函数；
   - `window_apply/state_apply/panel_apply/linear_apply/special_apply` → `_handle_rule(rule, args, ctx)`，按规则调用 pandas/NumPy/SciPy；
4. 根节点结果统一转 NumPy 数组并返回列表。

### 4.3 I039 完整计算示例
```python
from quant_oplib.mature_branch4 import evaluate_formula
r = evaluate_formula("threshold(diff(I039, 1), 0)", {"I039": [9.78, 10.43, 9.60, 10.10]})
```
树为 `0 < (I039 - lag(I039,1))`；执行：
1. `lag` → `pandas.Series([9.78,10.43,9.60,10.10]).shift(1)` → `[NaN,9.78,10.43,9.60]`；
2. `-` → `numpy.subtract` → `[NaN,0.65,-0.83,0.50]`；
3. `<` → NumPy比较转0/1浮点 → `[NaN,1.0,0.0,1.0]`。

### 4.4 复杂公式完整计算示例
```text
ts_cv(log1p(ts_zscore(ts_direction_consistency(I082,5),5)),5)
```
- `ts_direction_consistency` → `window_apply(rule='ts_direction_consistency')`，pandas diff + NumPy；
- `ts_zscore` → `(x-roll_sum(x,5)/5)/pow(roll_var(x,5),0.5)`，pandas rolling + NumPy；
- `log1p` → `numpy.log1p`；
- `ts_cv` → `pow(roll_var(z,5),0.5)/abs(roll_sum(z,5)/5)`，pandas rolling + NumPy；
- 全程返回 `engine='mature-numpy-pandas-scipy'`。

---

## 5. 验证结果

运行：
```bash
python3 oplib/test/branch4_mature_engine.py
```

测试通过，覆盖：
- 逐点基础算子：`+ - * / log1p sqrt pow round isnan if/<`；
- 时间基础算子：`lag/roll_sum/roll_quantile/roll_rank/roll_cov/rec_ema/cal_lag`；
- 控制层规则：`ts_direction_consistency/rsi/macd_line/probit`；
- 复杂公式 `ts_cv(log1p(ts_zscore(ts_direction_consistency(x,5),5)),5)`；
- 全部 Step4 去重 **1,904 条公式**在合成数据 T=60 上均通过成熟库路径求值（1904/1904，无回退）。

示例输出：
- `threshold(diff(x,1),0)` → `[NaN, 1, 0, 1, 0]`
- `sma(x,3)` → `[NaN, NaN, 11, 12.6667, 13.3333]`
- `ts_median(x,3)` → `[NaN, NaN, 11, 12, 14]`
- `rolling_cov(x,y,3)` → `[NaN, NaN, 0.4999999999999982, 1.5, 1.5]`
- `ema(x,3)` → `[NaN, NaN, 11, 13, 13.5]`

> 本分支按要求不处理数值误差/边界误差认证；计算直接使用成熟库默认口径。

---

## 6. 环境与文件

- Node.js >= 22；`mathjs@15.3.0`（仅用于公式解析与生成树）
- Python >= 3.10：`numpy`、`pandas`、`scipy`（`pandas` 自带 `dateutil`）
- 核心实现：`oplib/python/quant_oplib/mature_branch4.py`
- 测试：`oplib/test/branch4_mature_engine.py`
- 分支：`branch4`
