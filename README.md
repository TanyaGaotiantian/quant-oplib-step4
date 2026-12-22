# quant-oplib-step4（分支四：成熟库基础算子版）

本分支是在前面融合版本基础上新增的 **分支四（git 分支名：`branch4`）**。核心变化只有一句话：

> **公式树仍由 mathjs 解析生成；但树里的每一个基础算子（包括所有时间/记忆算子）都直接调用成熟库完成计算。**  
> 逐点算子用 NumPy/SciPy，时间算子用 pandas/NumPy，复杂控制规则尽量用 pandas/SciPy/NumPy 实现；没有成熟实现的少数控制规则透明回退到已验证的 quant_oplib 引擎，并在结果中标明。

---

## 1. 起点：大模型确定因子构造方程

大模型根据金融逻辑给出因子 DSL 公式和所需数据，例如：

```text
threshold(diff(I039, 1), 0)
```

或复杂公式：

```text
ts_cv(log1p(ts_zscore(ts_direction_consistency(I082, 5), 5)), 5)
```

公式中的符号对应数据列（`I039`、`I082`、`close`、`high`、`low`、`volume`、`oi` 等），并遵守日期、窗口长度、滞后参数等口径。

### 调用入口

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
print(res["tree"])          # mathjs解析后拆出的基础算子生成树
```

---

## 2. 公式树怎么拆（仍直接调用 mathjs）

### 2.1 mathjs 只负责解析
复用仓库原有的 `oplib/src/ast.mjs` 与 `oplib/src/formula-tree.mjs`：

1. `parseFormula(expr)` **直接调用 `mathjs@15.3.0` 的 `parse`**，得到 mathjs AST；
2. 做白名单、符号、参数个数、窗口字面量、滞后字面量校验；
3. 把复合算子展开为 **29个最小基础算子** 的树：
   - 逐点（15）：`+ - * / exp ln log1p pow round if < sin cos floor isnan`
   - 时间/记忆（9）：`lag cal_lag row_index roll_sum roll_var roll_quantile roll_rank roll_cov rec_ema`
   - 控制层（5）：`window_apply state_apply panel_apply linear_apply special_apply`
4. 输出统一树 JSON（节点只允许这29个原语；控制层规则写在 `rule` 字段）。

### 2.2 为什么只让 mathjs 解析、不直接 evaluate
因为金融公式和 mathjs 的默认数组运算语义不一致。例如 `a=[1,2], b=[3,4]`：
- mathjs 的 `a * b` 按矩阵/点积得 `11`，而金融公式要逐元素 `[3,8]`；
- `a / b`、`a ^ 2` 在 mathjs 中按矩阵运算可能报错；
- `1/0` 在 mathjs 得 `Infinity`，`log(-1)`/`sqrt(-1)` 得复数，而本库统一非有限→`NaN`；
- 时间窗口、缺失传播、递推状态和横截面维度不在 mathjs 的表达式求值语义里。

所以本分支和前面分支一样：**mathjs 负责“读公式”，计算语义由我们的求值器分派给成熟库完成。**

### 2.3 I039 转树示例

```text
threshold(diff(I039, 1), 0)
  → 0 < diff(I039, 1)
  → 0 < (I039 - lag(I039, 1))
```

生成的树节点为 `<`、`-`、`lag` 和符号/常量，全部属于29个基础原语。

---

## 3. 基础算子 → 成熟库映射

实现文件：`oplib/python/quant_oplib/mature_branch4.py`。

### 3.1 逐点基础算子（NumPy / SciPy）

| 基础算子 | 成熟库实现 | 说明/边界 |
|---|---|---|
| `+` | `np.add` | 有限性掩码，NaN/Inf→NaN，广播 |
| `-` | `np.subtract` | 同上 |
| `*` | `np.multiply` | 同上 |
| `/` | `np.divide` + 分母非0掩码 | 除0→NaN，不产生Inf |
| `exp` | `np.exp` | 溢出非有限→NaN |
| `ln` | `np.log` | 定义域`x>0`，域外→NaN |
| `log1p` | `np.log1p` | 定义域`x>-1`，保留微小增量 |
| `pow` | `np.power` + 实数分支掩码 | 负底数非整数指数/0^负数→NaN；0^0=1 |
| `round` | NumPy `floor/abs/sign` + EPS 中点修正 | 中点远离0；`round(2.345,2)=2.35` |
| `if` | `np.where` | 条件非有限→NaN；标量/矩阵广播 |
| `<` | NumPy 比较 + 0/1 float | 任一输入非有限→NaN；输出0/1数值 |
| `sin` | `np.sin` | 通用数学原语（当前金融算子不使用） |
| `cos` | `np.cos` | 同上 |
| `floor` | `np.floor` | 有限性掩码；`ceil`在树中由`0-floor(0-x)`构造 |
| `isnan` | `np.isnan` | 返回0/1 float |

### 3.2 时间/记忆基础算子（pandas / NumPy / DateOffset）

| 基础算子 | 成熟库实现 | 说明/边界 |
|---|---|---|
| `lag(x,k)` | `pd.Series.shift(k)` | 前k行NaN；k非负整数 |
| `cal_lag(x,months)` | `pd.DatetimeIndex` + `pd.DateOffset(months=...)` + `searchsorted` | 需要升序日期；目标日期缺失则取之前最近可用日；日期截断到月末 |
| `row_index()` | `np.arange(T)` | 精确整数时间下标 |
| `roll_sum(x,w)` | `pd.Series.rolling(w, min_periods=w).sum()` | 窗口不完整或窗口含NaN→NaN（strict） |
| `roll_var(x,w,ddof)` | `rolling(w, min_periods=w).var(ddof=ddof)` | 默认ddof=1；窗口不完整/含NaN→NaN |
| `roll_quantile(x,w,q)` | `rolling(w, min_periods=w).quantile(q, interpolation="linear")` | pandas线性插值分位数；q∈[0,1] |
| `roll_rank(x,w)` | `rolling(w, min_periods=w).apply(...)` | 用 NumPy 比较与计数计算 `(less+0.5*eq)/w` |
| `roll_cov(x,y,w,ddof)` | `Series.rolling(w, min_periods=w).cov(other)` | 默认ddof=1；矩阵按列对齐 |
| `rec_ema(x,w)` | `Series.ewm(span=w, adjust=False, min_periods=w).mean()` | **直接采用 pandas EWM 口径**；见下方语义差异说明 |

### 3.3 控制层原语与成熟规则
- `window_apply` 已用成熟库实现：
  - `rolling_corr` → pandas rolling corr；
  - `ts_skew` / `ts_kurt` → pandas rolling skew/kurt；
  - `ts_cvar` → pandas rolling apply + NumPy 排序尾均值；
  - `ts_direction_consistency` → pandas diff + NumPy 符号/均值；
  - 其他窗口规则未移植时回退。
- `state_apply` 已实现：
  - `rsi` → pandas diff/ewm（Wilder alpha=1/w）；
  - `macd_line` → pandas ewm(fast)-ewm(slow)；
  - 其他状态规则回退。
- `special_apply` 已实现：
  - `probit` / `norm_ppf` / `norm_cdf` → `scipy.stats.norm.ppf/cdf`。
- `panel_apply`、`linear_apply` 及其他未移植规则：
  - 抛出内部 `MatureRuleUnsupported`，外层自动回退到已验证的 quant_oplib 引擎；
  - 返回结果中标记 `engine`：
    - `mature-numpy-pandas-scipy`：整个公式完全由成熟库计算；
    - `oplib_fallback`：某个控制规则暂无成熟实现，回退到验证引擎，并带 `fallback_rule` 字段。

> 这样保证“能直接用成熟库的地方直接用；暂时没有成熟实现的控制规则也不会算不出来，且回退情况透明可见”。

---

## 4. 拆完之后如何完成计算

### 4.1 计算流程

```text
公式字符串
   │
   ├─ Node/mathjs.parse(expr) → AST
   ├─ formula-tree 降为29个基础原语树（JSON）
   │
   ├─ Python 读取树 + 数据列/日期
   │
   ├─ 递归后序遍历树节点：
   │     逐点原语 → NumPy/SciPy 向量化
   │     时间原语 → pandas/NumPy/DateOffset
   │     控制层   → 已实现的成熟规则；否则清晰回退
   │
   ├─ 统一归一化：非有限→NaN；输出1D[T]或2D[T,N]
   │
   └─ 返回 {ok, values_array, engine, tree, fallback_rule?}
```

### 4.2 逐点/时间原语执行方式
- 数据列被转成 `numpy.ndarray`；
- 逐点原语用 NumPy 向量化，标量自动广播；
- 时间原语用 `_apply_ts1` / `_apply_ts2`：
  - 标量先广播成长度`T`；
  - 向量直接按时间执行；
  - `T×N`矩阵拆列分别用pandas计算再拼回矩阵；
- 所有输出经过 `np.isfinite` 掩码，非有限统一改 `NaN`。

### 4.3 示例：I039
```python
from quant_oplib.mature_branch4 import evaluate_formula
r = evaluate_formula("threshold(diff(I039, 1), 0)", {"I039": [9.78, 10.43, 9.60, 10.10]})
# r["engine"] == "mature-numpy-pandas-scipy"
# r["tree"]: 0 < (I039 - lag(I039,1))
# 执行：
#   1) pandas Series.shift(1)  得到 [NaN, 9.78, 10.43, 9.60]
#   2) NumPy subtract         得到 [NaN, 0.65, -0.83, 0.50]
#   3) NumPy less + 0/1 float 得到 [NaN, 1, 0, 1]
```

### 4.4 示例：复杂公式（完全成熟库路径）
```text
ts_cv(log1p(ts_zscore(ts_direction_consistency(x, 5), 5)), 5)
```
树中：
- `ts_direction_consistency` → `window_apply(rule='ts_direction_consistency')`（pandas/NumPy实现）；
- `ts_zscore` 展开为 `roll_sum/roll_var/pow`；
- `log1p` → `np.log1p`；
- `ts_cv` 展开为 `roll_sum/roll_var/abs`；
- 全程 `engine='mature-numpy-pandas-scipy'`。

---

## 5. 语义与口径注意事项

本分支的定位是“成熟库基础算子版”，因此**部分边界直接采用成熟库默认口径**：

1. **`rec_ema` 口径差异**
   - pandas `ewm(span=w, adjust=False, min_periods=w)` 以首个观测作为初始值并按span平滑；
   - 前面分支的自写 EMA 以“前w个值简单平均”作为种子，并对缺失做严格毒化；
   - 两者在预热期及边界可能不同；本分支按 pandas EWM 口径执行并固定使用 `adjust=False, min_periods=w`。

2. **pandas rolling 窗口**
   - `min_periods=w` 下，窗口不满或窗口内有NaN时，非缺失计数不足w，结果为NaN，和金融严格缺失口径基本一致；
   - 分位数使用 pandas 线性插值；协方差默认ddof=1；浮点末位可能和前面自写补偿算法有微小差异（例如 pandas `rolling_cov` 得到 `0.4999999999999982`，自写算法得到 `0.5`）。

3. **round / pow / 定义域**
   - `round` 使用 NumPy floor/abs/sign + EPS 修正，保持中点远离0；
   - `ln/log1p/pow` 按实数定义域掩码，不产生复数；溢出/非有限转NaN。

4. **控制规则回退**
   - 已移植的规则直接用 pandas/SciPy/NumPy；
   - 未移植的规则自动回退到已验证 quant_oplib 引擎，结果明确标记 `engine='oplib_fallback'` 与 `fallback_rule`；
   - 不是偷偷用旧实现冒充成熟库。

---

## 6. 验证结果

运行：
```bash
python3 oplib/test/branch4_mature_engine.py
```

测试通过，覆盖：
- 逐点原语：`+ - * / log1p sqrt round isnan if/<`；
- 时间原语：`lag/roll_sum/roll_median/roll_rank/roll_cov/ema/cal_lag`；
- 控制层成熟规则：`ts_direction_consistency`、`rsi`、`macd_line`、`probit`；
- 复杂公式 `ts_cv(log1p(ts_zscore(ts_direction_consistency(x,5),5)),5)` 全程成熟库；
- 未移植规则 `cs_mean` 回退路径与 `engine='oplib_fallback'` 标记；
- 输出示例：
  - `threshold(diff(x,1),0)` → `[NaN, 1, 0, 1, 0]`
  - `sma(x,3)` → `[NaN, NaN, 11, 12.6667, 13.3333]`
  - `ts_median(x,3)` → `[NaN, NaN, 11, 12, 14]`
  - `rolling_cov(x,y,3)` → `[NaN, NaN, 0.4999999999999982, 1.5, 1.5]`
  - `ema(x,3)` → `[NaN, NaN, 11, 13, 13.5]`

> 注意：前面分支的完整数值精度认证表（39基础算子、I039逐步累计误差）是针对自写引擎生成的；本分支改用成熟库后，需要单独重新跑一套针对 numpy/pandas/scipy 实现的误差认证与一致性对照。本分支当前 README 给出的是功能验证结果，不宣称已自动继承前面分支的全部认证数值。

---

## 7. 环境依赖与文件
- Node.js >= 22 + mathjs 15.3.0（只用`parse`和公式树生成）
- Python >= 3.10：`numpy`（2.3.5）、`pandas`（3.0.1）、`scipy`（1.18.1）、`dateutil`（pandas依赖）
- 新增实现：`oplib/python/quant_oplib/mature_branch4.py`
- 新增测试：`oplib/test/branch4_mature_engine.py`
- 分支：`branch4`
