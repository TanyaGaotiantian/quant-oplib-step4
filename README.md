# quant-oplib-step4（分支四：成熟库基础算子版）

分支四（git 分支：`branch4`）是完整功能分支。总体流程：

```text
大模型确定因子构造方程（DSL公式）
        ↓
mathjs.parse(expr) 解析语法树 AST
        ↓
formula-tree 拆成29个最小基础算子组成的树
        ↓
Python mature_branch4 按树逐节点求值：
  逐点算子 → NumPy/SciPy
  时间算子 → pandas/NumPy
  控制层算子 → pandas/NumPy/SciPy
        ↓
输出因子值 [T] 或 [T,N]
```

本分支的核心原则：

1. **所有基础算子（包括所有时间/记忆算子）都直接调用成熟库完成计算**；
2. mathjs 只负责解析公式、构造 AST；
3. 公式树仍然保留，复杂公式被拆成基础算子组合；
4. 不再考虑数值误差、边界误差和精度认证；直接使用成熟库默认计算行为。

---

## 1. 起点：大模型确定因子构造方程

大模型给出因子公式和所需数据列。例如：

```text
threshold(diff(I039, 1), 0)
```

或：

```text
ts_cv(log1p(ts_zscore(ts_direction_consistency(I082, 5), 5)), 5)
```

数据示例：

```python
data = {
    "I039": [9.78, 10.43, 9.60, 10.10],
    "close": [...],
    "open": [...],
    "high": [...],
    "low": [...],
    "volume": [...],
    "oi": [...],
}
dates = ["2024-01-31", "2024-02-29", "2024-03-31", "2024-04-30"]
```

统一调用入口：

```python
import sys
sys.path.insert(0, "oplib/python")
from quant_oplib.mature_branch4 import evaluate_formula

res = evaluate_formula(
    "threshold(diff(I039, 1), 0)",
    {"I039": [9.78, 10.43, 9.60, 10.10]},
)
print(res["engine"])        # mature-numpy-pandas-scipy
print(res["values_array"])  # [nan, 1.0, 0.0, 1.0]
print(res["tree"])          # mathjs解析后拆出的基础算子树
```

---

## 2. 公式树如何拆（mathjs 只做解析）

### 2.1 解析
`oplib/src/ast.mjs` 的 `parseFormula(expr)` **直接调用 mathjs 的 `parse(expr)`**：

- 解析公式字符串、运算优先级、括号、三元表达式、函数调用；
- 生成 mathjs AST；
- 不做计算。

### 2.2 拆树
`oplib/src/formula-tree.mjs` 将 AST 降为只含 **29个基础算子** 的树：

- 逐点15个：`+ - * / exp ln log1p pow round if < sin cos floor isnan`
- 时间9个：`lag cal_lag row_index roll_sum roll_var roll_quantile roll_rank roll_cov rec_ema`
- 控制层5个：`window_apply state_apply panel_apply linear_apply special_apply`

拆树例子：

```text
threshold(diff(I039,1), 0)
   → 0 < diff(I039,1)
   → 0 < (I039 - lag(I039,1))

diff(x,k)         → x - lag(x,k)
pct_change(x,k)   → x / lag(x,k) - 1
sma(x,w)          → roll_sum(x,w) / w
ts_zscore(x,w)    → (x - roll_sum(x,w)/w) / pow(roll_var(x,w), 0.5)
ts_cv(z,w)        → pow(roll_var(z,w),0.5) / abs(roll_sum(z,w)/w)
```

无法简单展开的复杂算子会变成控制层节点，例如：

```json
{
  "type": "operator",
  "op": "state_apply",
  "rule": "rsi",
  "args": [
    {"type": "symbol", "name": "close"},
    {"type": "constant", "value": 14}
  ]
}
```

树的节点类型永远只属于上述29个基础算子；具体金融规则名放在 `rule` 字段，由成熟库分派函数计算。

拆树命令：

```bash
node oplib/bin/quant-opl.mjs tree --formula "threshold(diff(I039, 1), 0)" --symbols I039
```

Python 中 `evaluate_formula` 内部通过 `_tree_cli` 调用同一 Node CLI 获取树 JSON。

---

## 3. 29个基础算子总清单（调用哪个库的什么函数）

实现文件：`oplib/python/quant_oplib/mature_branch4.py`。

### 3.1 逐点基础算子（15个）→ NumPy / SciPy

| # | 基础算子 | 成熟库/函数 | 代码实现入口 |
|---|---|---|---|
| 1 | `+` | `numpy.add` | `_eval_node` → `_binary(args, np.add)` |
| 2 | `-` | `numpy.subtract` | `_binary(args, np.subtract)` |
| 3 | `*` | `numpy.multiply` | `_binary(args, np.multiply)` |
| 4 | `/` | `numpy.divide` | `_binary(args, np.divide, denom!=0)` |
| 5 | `exp` | `numpy.exp` | `_unary(args, np.exp)` |
| 6 | `ln` | `numpy.log` | `_unary(args, np.log, x>0)` |
| 7 | `log1p` | `numpy.log1p` | `_unary(args, np.log1p, x>-1)` |
| 8 | `pow` | `numpy.power` | `np.power` + 实数分支掩码 |
| 9 | `round` | `numpy.floor` / `numpy.abs` / `numpy.sign` | NumPy floor/abs/sign + EPS 中点修正 |
| 10 | `if` | `numpy.where` | `np.where(cond!=0, a, b)` |
| 11 | `<` | NumPy 比较 + `numpy.asarray` | `(a < b).astype(float)` |
| 12 | `sin` | `numpy.sin` | `_unary(args, np.sin)` |
| 13 | `cos` | `numpy.cos` | `_unary(args, np.cos)` |
| 14 | `floor` | `numpy.floor` | `_unary(args, np.floor)` |
| 15 | `isnan` | `numpy.isnan` | `np.isnan(x).astype(float)` |

### 3.2 时间/记忆基础算子（9个）→ pandas / NumPy / DateOffset

| # | 基础算子 | 成熟库/函数 | 代码实现入口 |
|---|---|---|---|
| 16 | `lag(x,k)` | `pandas.Series.shift(k)` | `_series_shift` |
| 17 | `cal_lag(x,months)` | `pandas.DatetimeIndex` + `pandas.DateOffset(months=...)` + `DatetimeIndex.searchsorted` | `_cal_lag` |
| 18 | `row_index()` | `numpy.arange(T)` | `_eval_node` |
| 19 | `roll_sum(x,w)` | `pandas.Series.rolling(w,min_periods=w).sum()` | `_rolling_sum` |
| 20 | `roll_var(x,w,ddof)` | `pandas.Series.rolling(w,min_periods=w).var(ddof=ddof)` | `_rolling_var` |
| 21 | `roll_quantile(x,w,q)` | `pandas.Series.rolling(w,min_periods=w).quantile(q, interpolation="linear")` | `_rolling_quantile` |
| 22 | `roll_rank(x,w)` | `pandas.Series.rolling(w,min_periods=w).apply(rank_last, raw=True)` + `numpy.sum` | `_rolling_rank` |
| 23 | `roll_cov(x,y,w,ddof)` | `pandas.Series.rolling(w,min_periods=w).cov(other, ddof=ddof)` | `_rolling_cov` |
| 24 | `rec_ema(x,w)` | `pandas.Series.ewm(span=w, adjust=False, min_periods=w).mean()` | `_rec_ema` |

### 3.3 控制层基础算子（5个）→ 按 `rule` 调 pandas / NumPy / SciPy

| # | 控制层基础算子 | 分派入口 | 成熟库来源 |
|---|---|---|---|
| 25 | `window_apply(rule,...)` | `_eval_node` → `_handle_rule(rule,args,ctx)` | pandas rolling/apply/corr/cov、NumPy向量化 |
| 26 | `state_apply(rule,...)` | 同上 | pandas ewm/diff、NumPy递推 |
| 27 | `panel_apply(rule,...)` | 同上 | pandas rolling + NumPy + SciPy.stats |
| 28 | `linear_apply(rule,...)` | 同上 | pandas rolling cov/var/corr、numpy.linalg.eigh |
| 29 | `special_apply(rule,...)` | 同上 | scipy.stats.norm.ppf/cdf |

---

## 4. 逐点基础算子：详细实现方法

通用工具函数（`mature_branch4.py`）：

```python
def _binary(a, b, fn, extra_mask=None):
    aa = np.asarray(a, dtype=float)
    bb = np.asarray(b, dtype=float)
    with np.errstate(all="ignore"):
        val = fn(aa, bb)
    mask = np.isfinite(aa) & np.isfinite(bb)
    if extra_mask is not None:
        mask = mask & extra_mask(aa, bb)
    return np.where(mask & np.isfinite(val), val, np.nan)

def _unary(a, fn, domain=None):
    aa = np.asarray(a, dtype=float)
    with np.errstate(all="ignore"):
        val = fn(aa)
    mask = np.isfinite(aa)
    if domain is not None:
        mask = mask & domain(aa)
    return np.where(mask & np.isfinite(val), val, np.nan)
```

### 4.1 `+`
- **调用的库函数**：`numpy.add`。
- **实现步骤**：
  1. 将两个输入 `a`、`b` 转成 `numpy.ndarray(float)`；
  2. 执行 `val = np.add(aa, bb)`，NumPy自动处理标量广播/向量/矩阵；
  3. `mask = np.isfinite(aa) & np.isfinite(bb) & np.isfinite(val)`；
  4. 返回 `np.where(mask, val, np.nan)`。
- **示例**：`[1,2,NaN] + [3,4,5] → [4,6,NaN]`。

### 4.2 `-`
- **调用的库函数**：`numpy.subtract`。
- **实现步骤**：
  1. 输入转 NumPy 数组；
  2. `val = np.subtract(aa, bb)`；
  3. 有限性掩码后返回，非有限位置为 `NaN`；
  4. 拆树时一元负号 `-x` 被写成 `0 - x`，所以同样走 `np.subtract`。
- **示例**：`[10,12,15] - [1,2,3] → [9,10,12]`。

### 4.3 `*`
- **调用的库函数**：`numpy.multiply`。
- **实现步骤**：`val = np.multiply(aa, bb)`；掩码后返回；支持标量/数组广播。
- **示例**：`[1,2] * [3,4] → [3,8]`（逐元素乘，不是矩阵乘）。

### 4.4 `/`
- **调用的库函数**：`numpy.divide`。
- **实现步骤**：
  1. `val = np.divide(aa, bb)`；
  2. 额外检查 `bb != 0` 且两个输入有限且结果有限；
  3. 不满足的位置设为 `NaN`，所以 `1/0` 不会得到 `Infinity`。
- **示例**：`[1,2]/[0,2] → [NaN,1]`。

### 4.5 `exp`
- **调用的库函数**：`numpy.exp`。
- **实现步骤**：`_unary(args[0], np.exp)`：转数组→`np.exp`→有限性掩码→返回。
- **示例**：`exp(0)=1`；溢出结果自动为 `NaN`。

### 4.6 `ln`
- **调用的库函数**：`numpy.log`。
- **实现步骤**：`_unary(args[0], np.log, domain=lambda a: a > 0)`；非正输入掩码掉为 `NaN`。
- **说明**：DSL 的 `log(x)` 在拆树时归一为 `ln`。

### 4.7 `log1p`
- **调用的库函数**：`numpy.log1p`。
- **实现步骤**：`_unary(args[0], np.log1p, domain=lambda a: a > -1)`；保留 `ln(1+x)` 的微小输入稳定性。

### 4.8 `pow`
- **调用的库函数**：`numpy.power`。
- **实现步骤**：
  1. 转数组 `aa`、`bb`；
  2. `val = np.power(aa, bb)`（`np.errstate(all="ignore")`）；
  3. 掩码条件：
     - 输入有限；
     - 负数底数且指数不是整数→无效；
     - `0 ^ 负数`→无效；
  4. 特判 `0^0 = 1`；
  5. 返回掩码结果 / `NaN`。
- **示例**：`sqrt(x)` 拆树为 `pow(x,0.5)`；`cbrt(x)` 拆树为 `if(x<0, 0-pow(0-x,1/3), pow(x,1/3))`。

### 4.9 `round`
- **调用的库函数**：`numpy.floor`、`numpy.abs`、`numpy.sign`。
- **实现步骤**：
  1. 输入 `x` 转数组，`n` 取第二个参数（缺省0）；
  2. `p = 10 ** n`；
  3. `z = (x + numpy.finfo(float).eps * numpy.sign(x)) * p`（EPS修正十进制中点）；
  4. `val = numpy.sign(z) * numpy.floor(numpy.abs(z) + 0.5) / p`；
  5. 有限性掩码返回。
- **示例**：`round(2.345,2)=2.35`，`round(-2.345,2)=-2.35`。

### 4.10 `if`
- **调用的库函数**：`numpy.where`。
- **实现步骤**：
  1. 三个输入 `cond`、`a`、`b` 转 NumPy 数组；
  2. `cond, a, b = np.broadcast_arrays(cond, a, b)` 对齐形状；
  3. `out = np.where(cond != 0, a, b)`；
  4. 条件非有限的位置置 `NaN`；
  5. 返回结果。
- **说明**：DSL 的 `ifelse` 和三元表达式都映射为 `if`。

### 4.11 `<`
- **调用的库函数**：NumPy 比较运算。
- **实现步骤**：
  1. 两个输入转数组；
  2. `val = (aa < bb).astype(float)`；
  3. 仅当两个输入都有限时保留结果，否则 `NaN`。
- **说明**：输出是0/1浮点数（不是布尔），DSL 的 `>`、`>=`、`<=`、`==`、`!=` 都由 `<` + `if` + 算术展开。

### 4.12 `sin`
- **调用的库函数**：`numpy.sin`。
- **实现步骤**：`_unary(args[0], np.sin)`；通用数学原语，当前金融算子路径不使用。

### 4.13 `cos`
- **调用的库函数**：`numpy.cos`。
- **实现步骤**：`_unary(args[0], np.cos)`。

### 4.14 `floor`
- **调用的库函数**：`numpy.floor`。
- **实现步骤**：`_unary(args[0], np.floor)`；`ceil(x)` 在拆树时写成 `0 - floor(0-x)`。
- **示例**：`floor(1.3)=1`，`floor(-1.3)=-2`。

### 4.15 `isnan`
- **调用的库函数**：`numpy.isnan`。
- **实现步骤**：
  1. 输入转数组；
  2. 返回 `np.isnan(x).astype(float)`（1.0 表示NaN，0.0 表示非NaN）。

---

## 5. 时间/记忆基础算子：详细实现方法

通用时间工具函数：

```python
def _apply_ts1(x, ctx, fn):
    a, is_mat = _as_series_input(x, ctx["T"])
    if not is_mat:
        return fn(a.copy())
    return np.column_stack([fn(a[:, j].copy()) for j in range(a.shape[1])])
```

- 标量输入先广播为长度 `T` 的常数序列；
- 一维向量直接执行 `fn`；
- 二维矩阵按列执行 `fn`，再按原 `T×N` 拼回。

### 5.1 `lag(x,k)` → `pandas.Series.shift`
- **调用的库函数**：`pandas.Series.shift(k)`。
- **实现步骤**：
  1. 参数 `k` 转为整数；
  2. 对每一列调用 `_series_shift(v,k)`：
     ```python
     pd.Series(v).shift(k).to_numpy(dtype=float)
     ```
  3. 前k个位置自然为`NaN`；其余位置取历史值。
- **示例**：`x=[10,12,11,15,14]` → `lag(x,1)=[NaN,10,12,11,15]`。

### 5.2 `cal_lag(x,months)` → pandas DateOffset + searchsorted
- **调用的库函数**：`pandas.DatetimeIndex`、`pandas.DateOffset(months=months)`、`DatetimeIndex.searchsorted`。
- **实现步骤**：
  1. 把 `dates` 转成 `pd.DatetimeIndex`（要求升序）；
  2. 对每个日期计算目标日期：
     ```python
     targets = idx - pd.DateOffset(months=months)
     ```
     DateOffset 会自动处理月末截断（如3月31日往前1个月→2月29日）；
  3. 对每个 `target`：
     ```python
     pos = idx.searchsorted(target, side="right") - 1
     ```
     找到最后一个不晚于目标日期的已有日期；
  4. 若 `pos >= 0` 且 `x[pos]` 有限，则 `out[i] = x[pos]`，否则`NaN`；
  5. 矩阵逐列执行同一日期映射。

### 5.3 `row_index()` → `numpy.arange`
- **调用的库函数**：`numpy.arange(T)`。
- **实现步骤**：
  1. 从 `ctx["T"]` 取数据时间长度；
  2. 返回 `np.arange(T, dtype=float)`（`[0,1,...,T-1]`）。

### 5.4 `roll_sum(x,w)` → pandas Rolling.sum
- **调用的库函数**：`pandas.Series.rolling(window=w,min_periods=w).sum()`。
- **实现步骤**：
  1. 对每列创建 `pd.Series(v)`；
  2. 调用 `.rolling(window=w, min_periods=w).sum()`；
  3. `.to_numpy(dtype=float)` 返回；
  4. 前`w-1`个位置窗口不足，为`NaN`（pandas min_periods规则）。
- **示例**：`x=[10,12,11,15,14], w=3` → `[NaN,NaN,33,38,40]`；`sma(x,3)=roll_sum/3`。

### 5.5 `roll_var(x,w,ddof)` → pandas Rolling.var
- **调用的库函数**：`pandas.Series.rolling(window=w,min_periods=w).var(ddof=ddof)`。
- **实现步骤**：
  1. 读取参数 `w` 和可选 `ddof`（缺省1）；
  2. 对每列执行 `Series(v).rolling(w,min_periods=w).var(ddof=ddof)`；
  3. 返回 NumPy 数组。
- **示例**：`x=[10,12,11,15,14], w=3, ddof=1` → 窗口`[10,12,11]`方差为1。

### 5.6 `roll_quantile(x,w,q)` → pandas Rolling.quantile
- **调用的库函数**：`pandas.Series.rolling(window=w,min_periods=w).quantile(q, interpolation="linear")`。
- **实现步骤**：
  1. 参数 `w` 转整数，`q` 转浮点；
  2. 对每列执行 `.rolling(w,min_periods=w).quantile(q, interpolation="linear")`；
  3. 返回数组。`ts_min/ts_max/ts_median/ts_range` 由拆树宏转换成 `roll_quantile` 的 q=0/1/0.5 组合。

### 5.7 `roll_rank(x,w)` → pandas Rolling.apply + NumPy
- **调用的库函数**：`pandas.Series.rolling(window=w,min_periods=w).apply(rank_last, raw=True)`、`numpy.sum`。
- **实现步骤**：
  1. 定义窗口函数：
     ```python
     def rank_last(arr):
         cur = arr[-1]
         return (np.sum(arr < cur) + 0.5 * np.sum(arr == cur)) / w
     ```
  2. 对每列执行 rolling apply；
  3. 返回排名分位数组。
- **示例**：窗口`[10,12,11]`当前11 → `(1+0.5*1)/3=0.5`。

### 5.8 `roll_cov(x,y,w,ddof)` → pandas Rolling.cov
- **调用的库函数**：`pandas.Series.rolling(window=w,min_periods=w).cov(other_series, ddof=ddof)`。
- **实现步骤**：
  1. `_apply_ts2` 把两列对齐到同一时间长度；
  2. 转成两个`pd.Series`；
  3. 调用 `.rolling(window=w,min_periods=w).cov(sb, ddof=int(ddof))`；
  4. 返回协方差数组（默认ddof=1）。
- **示例**：`x=[10,12,11], y=[1,2,3], w=3` → 0.5（浮点末位按pandas结果）。

### 5.9 `rec_ema(x,w)` → pandas ewm
- **调用的库函数**：`pandas.Series.ewm(span=w, adjust=False, min_periods=w).mean()`。
- **实现步骤**：
  1. 参数`w`转整数；
  2. 对每列执行：
     ```python
     pd.Series(v).ewm(span=w, adjust=False, min_periods=w).mean().to_numpy(float)
     ```
  3. pandas使用span=w对应的平滑系数，输出指数平滑序列；
  4. 前`w-1`位置按min_periods为`NaN`。
- **示例**：`x=[10,12,11,15,14], w=3` → `[NaN,NaN,11,13,13.5]`（pandas EWM口径）。

---

## 6. 控制层基础算子：详细实现方法

### 6.1 共同机制
5个控制层节点的求值都走 `_eval_node` 的同一段分支：

```python
rule = node.get("rule")
if op in ("window_apply","state_apply","panel_apply","linear_apply","special_apply"):
    return _handle_rule(rule, args, ctx)
```

- 前面已递归求值所有参数 `args`；
- `ctx = {"T": T, "dates": dates}`；
- `_handle_rule(rule, args, ctx)` 是一个很长的 `if rule == ...` 分派：
  - 调用 pandas 滚动/EWM/差分；
  - 调用 NumPy 向量化/数组递推；
  - 调用 SciPy 统计函数；
- 如果某个规则当前没有实现，会抛 `MatureRuleUnsupported`，外层 `evaluate_formula` 回退到已有完整引擎并标记 `engine='oplib_fallback'`；当前 Step4 1,904条公式均已覆盖，不会触发回退。

### 6.2 `window_apply(rule,...)` 的实现
- **调用的库/函数**：`pandas.Series.rolling(...).sum/mean/std/var/skew/kurt/quantile/corr/cov/apply`、`numpy` 向量化、`numpy.quantile` 等。
- **实现步骤**：
  1. 根据 `rule` 取对应参数：如 `rolling_corr` 取 `(x,y,w)`，`ts_skew` 取 `(x,w)`，`ts_cvar` 取 `(x,w,alpha)`；
  2. 1D输入用 `pd.Series`，2D输入按列通过 `_apply_ts1`/`_apply_ts2`；
  3. 调对应 pandas rolling 函数或 NumPy 向量化实现；
  4. 返回数组。
- **主要规则与实现库**：
  - 相关性：`rolling_corr`/`price_volume_corr`/`price_oi_corr` → `pd.Series.rolling().corr`
  - 窗口统计：`ts_std` → `rolling.std`; `ts_skew/ts_kurt` → `rolling.skew/kurt`; `ts_cvar`/`ts_tail_contrib`/`ts_upside_std`/`ts_downside_std`/`ts_robust_z`/`ts_jump_fraction` → `rolling.apply` + NumPy；`ts_up_ratio` → `diff`+rolling apply；`ts_direction_consistency`/`ts_streak`/`ts_autocorr` → diff/rolling corr/NumPy；`ts_bin` → `np.quantile`；`ts_minmax`/`winsorize_ts` → rolling min/max/quantile + NumPy；`ts_seasonal_adjust` → pandas groupby/expanding mean；`cal_diff/cal_pct_change` → `DateOffset` lag + NumPy四则
  - 动量与突破：`momentum`/`mom_accel` → `Series.shift`+NumPy；`breakout_up/down` → rolling max/min shifted；`false_breakout_up/down` → rolling max/min + NumPy循环；`bearish/bullish_divergence` → rolling max/min shifted
  - 技术指标：`stoch_k/stoch_d`、`williams_r`、`cci`、`hist_vol`、`parkinson_vol`、`garman_klass_vol`、`boll_bandwidth`、`boll_percent_b`、`vol_squeeze`、`cmf`、`mfi`、`vwap_rolling`、`obv`、`ad_line`、`ma_cross_up/down`、`ma_bull_stack`、`volume_oscillator`等 → pandas rolling/ewm + NumPy公式；
  - 日历/季节性：`cal_diff`、`cal_pct_change`、`ts_seasonal_adjust` → pandas DateIndex/groupby。

### 6.3 `state_apply(rule,...)` 的实现
- **调用的库/函数**：`pandas.Series.ewm(alpha=..., adjust=False)`、`pandas.Series.diff`、`numpy` 递推/数组运算。
- **实现步骤**：
  1. 取对应规则参数；
  2. 用 pandas EWM/Diff 生成平滑结果（Wilder 用 `ewm(alpha=1/w, adjust=False)`）；
  3. 递推型（如 Kalman）用 NumPy 数组按时间循环更新状态；
  4. 返回数组。
- **主要规则与实现库**：
  - `rsi/rsi_sma`：diff + `ewm(alpha=1/w)` 或 rolling mean；
  - `macd_line/macd_signal/macd_hist`：`ewm(span=fast/slow/sig)`；
  - `trix`/`tsi`：多级 `ewm`；
  - `adx/plus_di/minus_di/atr/atr_sma`：true range + Wilder `ewm(alpha=1/w)`；
  - `ts_kalman`：NumPy递推（state/P更新）；
  - `wma`：NumPy权重`1..w`加权平均；
  - `ema_halflife`：`ewm(alpha=1-2^(-1/h), adjust=False)`；
  - `ts_highpass`：`x - rolling mean`；
  - `vol_squeeze` 等：rolling std + ATR / ewm。

### 6.4 `panel_apply(rule,...)` 的实现
- **调用的库/函数**：`pandas.Series.rolling`、`scipy.stats.norm.ppf`、`numpy.clip/sign/log1p/quantile`。
- **实现步骤**：
  1. 取参数（序列/窗口/分位等）；
  2. 用 pandas rolling + NumPy/SciPy完成分布/尺度/组合变换；
  3. 返回数组。
- **主要规则**：
  - `ts_normal_score`/`normal_score` → `rolling rank` + `scipy.stats.norm.ppf`；
  - `ts_minmax` → rolling min/max；
  - `winsorize_ts` → rolling quantile + `numpy.clip`；
  - `signed_log` → `np.sign(x)*np.log1p(np.abs(x))`；
  - `weighted_sum` → NumPy加权和 `sum(w_i*x_i)`；
  - 其余未在Step4使用的面板规则可回退旧引擎。

### 6.5 `linear_apply(rule,...)` 的实现
- **调用的库/函数**：`pandas.Series.rolling.mean/cov/var/corr`、`numpy.linalg.eigh`、`numpy.cov`。
- **实现步骤**：
  1. `ts_slope/ts_r2/ts_trend/ts_cycle/ts_residual/ts_slope_pct`：
     - 用 pandas rolling `mean`、`cov(x, t)`、`var(t)`、`corr(x, t)` 计算滚动OLS；
     - `slope=cov/var_t`，`intercept=mean_x - slope*mean_t`，`trend=intercept+slope*t`；
     - `r2=corr^2`，`residual=x-trend`，`cycle=x-trend`；
  2. `pca_score(window, vars...)`：
     - 对每个滚动窗口的变量矩阵标准化；
     - `numpy.cov` 求协方差矩阵；
     - `numpy.linalg.eigh` 求最大特征值对应特征向量；
     - 取窗口最后一个标准化样本在特征向量上的投影；
  3. 返回序列。

### 6.6 `special_apply(rule,...)` 的实现
- **调用的库/函数**：`scipy.stats.norm.ppf`、`scipy.stats.norm.cdf`。
- **实现步骤**：
  1. 取输入数组；
  2. `probit` / `norm_ppf` → `scipy.stats.norm.ppf(p)`（定义域外的掩码为NaN）；
  3. `norm_cdf` → `scipy.stats.norm.cdf(x)`；
  4. 返回数组。
- **示例**：`probit(0.975) = 1.959963984540054`。

---

## 7. 拆完之后如何完成完整计算

### 7.1 计算流程

```text
公式字符串
  → Node CLI: mathjs.parse → AST
  → formula-tree: 降到29个基础原语树 JSON
  → Python `_tree_cli` 读取树
  → `_prepare_data`：数据列转 NumPy 数组，确定 T
  → `_eval_node(tree, data, ctx)` 后序递归：
        constant → float
        symbol   → data[name]
        operator → 先递归求 args，再按 op 调用对应库函数
        control  → `_handle_rule(rule, args, ctx)`
  → 输出转 list [T] 或 [T,N]
  → 返回 {ok, values_array, values, engine, tree}
```

### 7.2 数据准备 `_prepare_data`
1. 每个数据列转 `numpy.ndarray(dtype=float)`，`None` 转 `NaN`；
2. 检查长度一致，得到时间长度 `T`；
3. 标量列广播成长度 `T` 的常数数组；
4. `dates` 若提供必须长度等于 `T`。

### 7.3 后序遍历 `_eval_node`
- `constant`：返回 `float(node["value"])`；
- `symbol`：返回 `data[node["name"]]`；
- `operator`：
  1. `args = [_eval_node(a, data, ctx) for a in node["args"]]`；
  2. 逐点算子调用 NumPy/SciPy；
  3. 时间算子调用 pandas/NumPy；
  4. 控制层算子调用 `_handle_rule(rule,args,ctx)`；
  5. 输出经 `evaluate_tree` 统一转 NumPy→list，非有限转 `NaN`。

### 7.4 运行完整示例

```python
from quant_oplib.mature_branch4 import evaluate_formula

res = evaluate_formula(
    "threshold(diff(I039, 1), 0)",
    {"I039": [9.78, 10.43, 9.60, 10.10]},
)
# res["tree"]: 0 < (I039 - lag(I039,1))
# lag: pd.Series.shift(1)
# -:   np.subtract
# <:   numpy comparison -> 0/1
print(res["engine"], res["values_array"])
```

复杂公式：

```python
res = evaluate_formula(
    "ts_cv(log1p(ts_zscore(ts_direction_consistency(x, 5), 5)), 5)",
    {"x": [1, 2, 3, 2, 4, 3, 5, 6, 4, 7, 8, 9, 10, 11, 9, 12, 13, 14, 15, 14]},
)
print(res["engine"])       # mature-numpy-pandas-scipy
print(res["values_array"])
```

---

## 8. 验证结果与文件

测试：
```bash
python3 oplib/test/branch4_mature_engine.py
```

结果：`branch4_mature_engine: PASS`。

覆盖：
- 逐点原语：`+ - * / log1p pow round isnan if/<`；
- 时间原语：`lag/roll_sum/roll_quantile/roll_rank/roll_cov/rec_ema/cal_lag`；
- 控制层规则：`ts_direction_consistency/rsi/macd_line/probit`；
- 完整复杂公式 `ts_cv(log1p(ts_zscore(ts_direction_consistency(x,5),5)),5)`；
- 未移植规则回退路径（如 `cs_mean`）标记 `engine='oplib_fallback'`；
- 额外验证：Step4 去重 **1,904 条公式**在合成数据 T=60 上均在成熟库路径求值成功（1904/1904，无回退）。

核心文件：
- `oplib/python/quant_oplib/mature_branch4.py`：分支四完整实现；
- `oplib/test/branch4_mature_engine.py`：分支四测试；
- `oplib/bin/quant-opl.mjs`：Node CLI 树生成入口；
- `oplib/src/ast.mjs`、`oplib/src/formula-tree.mjs`：mathjs 解析与拆树。

依赖：
- Node.js >= 22、`mathjs@15.3.0`
- Python >= 3.10、`numpy`、`pandas`、`scipy`（dateutil随pandas）

---

## 9. 统一回测模块（开发分支 `branch4-backtest`）

在 branch4 现有 235 算子与 mathjs AST 体系上进行**增量开发**，不修改原有算子接口。源码审查、复用清单、设计、标准 JSON 与待确认口径见：
- [`docs/11_回测模块源码审查与设计.md`](docs/11_回测模块源码审查与设计.md)
- [`docs/12_回测模块算子手册.md`](docs/12_回测模块算子手册.md)（由定义库自动生成）
- `docs/backtest_definitions.json`（机器可读定义：交易制度、基准、16项指标、AST 模板、待确认口径）

### 9.1 定义库与执行原则
- 定义唯一来源：`oplib/src/backtest/definitions.mjs`
  - 交易制度：仓位（LONG_ONLY/LONG_SHORT/CONTINUOUS）、成交（SAME_CLOSE/NEXT_CLOSE/NEXT_OPEN）、调仓（DAILY/WEEKLY/MONTHLY）、成本（ZERO_COST/PROPORTIONAL/ASYMMETRIC）、现金（ZERO_RETURN/INTEREST_RETURN）、期末（MARK_TO_MARKET/FORCE_CLOSE）。
  - 基准：BUY_AND_HOLD、EXTERNAL_INDEX、CASH、FIXED_WEIGHT、INITIAL_PORTFOLIO（输出统一 `benchmarkReturns`）。
  - 16 项评价指标全部注册；相同数学定义复用同一 AST 模板（SHARPE、NONZERO_RATIO、MEAN_RUN_LENGTH）。
- 回测 AST 节点：基础 `const/symbol/operator/call`、结构化 `control`（`ASOF_ALIGN`、`EXECUTION_ALIGN`、`REBALANCE_MASK`、`RUN_LENGTH`、`STATE_TRANSITION`、`SCAN`、`TRADE_GROUP`、`FILTER`、`PIPELINE`、`END_REGIME` 等，及 `compound_nav/compound_final/cummax/series_max/availability` 等归约递推节点）、CSE `ref`。
- 生产指标全部由编译后的回测 AST 经 `oplib/src/backtest/engine.mjs` 执行；基础数学复用 `oplib/src/ops/registry.mjs` 的成熟算子内核（`sqrt/pow` 等），不扩充基础函数集合，不另写一套生产指标公式。
- 编译器 `compileBacktestConfig` 流水线：配置验证 → 制度兼容性 → 选择子树 → 参数绑定 → 递归展开 → 时间依赖检查 → 稳定内核重写 → 安全 CSE → 执行。交易制度不再封装为不可审计的黑箱函数，而是可插拔的 AST 子树/结构化节点组合（`SCAN` 以显式更新表达式统一表达 S_t=f(S_{t-1},X_t,θ)）；最大回撤等上层公式树不变，仅下层策略收益/成本/净值子树随制度切换，重复 NAV 子树由 CSE 共享。

### 9.2 使用方式

Node API：
```js
import { runBacktest, compileBacktestConfig, executeBacktest } from './oplib/src/backtest/index.mjs';

const config = {
  id: 'sample', 
  regime: { position: 'LONG_ONLY', execution: 'SAME_CLOSE', rebalance: 'DAILY',
            cost: { type: 'PROPORTIONAL', rate: 0.0005 }, cash: 'ZERO_RETURN', end: 'MARK_TO_MARKET' },
  benchmark: { type: 'BUY_AND_HOLD' },
  evaluation: { A: 252, riskFree: { type: 'ANNUAL_EFFECTIVE', rate: 0.02 } },
  metrics: 'all'
};
const data = {
  closePrices: [100, 101, 99, 102, 103],
  signal: [1, 0, 1, 1, 0],
  availableAt: ['2024-01-01','2024-01-02','2024-01-03','2024-01-04','2024-01-05'],
  decisionTimes: ['2024-01-01','2024-01-02','2024-01-03','2024-01-04','2024-01-05']
};
const res = runBacktest(config, data);
console.log(res.metricsList, res.strategy.nav, res.compiled.ast, res.certification);
```

Python：
```python
import quant_oplib as q
res = q.run_backtest(config, data)   # 生产计算仍由 Node 确定性 AST 引擎执行
```

CLI / 样例：
```bash
node oplib/bin/quant-opl.mjs backtest --input examples/backtest_sample.json
node oplib/scripts/generate-backtest-definitions.mjs   # 重新生成 docs/12 与 docs/backtest_definitions.json
```

测试：
```bash
node oplib/test/backtest_definitions.mjs
node oplib/test/backtest_metrics.mjs
node oplib/test/backtest_sim.mjs
```
测试覆盖标准样例、16 指标公式对拍、时间可得性/未来数据认证、资金一致性、制度组合、基准、边界条件与原有算子回归。

### 9.3 待确认口径
原文（环节一提示词/公式表）未明确的口径集中在 `AMBIGUITIES`（U01–U14）及定义手册第 5 节，当前均以显式配置/默认值实现并在输出 `compiled.ambiguities` 标注；如执行制度收益归属、成本扣减公式、现金计息、期末强平费率、胜率默认口径、INITIAL_PORTFOLIO 递推等需要确认后可调整。`NEXT_OPEN + INTEREST_RETURN` 在未确认前默认拒绝（除非 `evaluation.allowUnconfirmedCombos=true`）。
