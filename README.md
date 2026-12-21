# quant-oplib-step4

量化金融算子库、最小基础算子公式树与数值精度认证工程。

> 本仓库不包含行情缓存、运行数据、研报内容或密钥。仓库中的示例 CSV 仅用于可复现的精度认证演示。

## 1. 起点：大模型确定因子构造方程

工作流从“因子构造方程”开始，而不是从某个脚本开始：

1. 大模型根据金融逻辑、数据口径和可用指标，给出因子公式；
2. 公式必须写成 `quant-oplib` 支持的 DSL，例如：
   ```text
   threshold(diff(I039, 1), 0)
   ```
   或
   ```text
   ts_cv(log1p(ts_zscore(ts_direction_consistency(I082, 5), 5)), 5)
   ```
3. 公式中的符号对应数据面板列名，并遵守可得时点/窗口/滞后参数约束；
4. 计算层负责：**解析 → 拆成最小基础算子树 → 求值 → 精度审计**。

示例：
```python
import sys
sys.path.insert(0, "oplib/python")
import quant_oplib as q

res = q.evaluate_formula(
    "threshold(diff(I039, 1), 0)",
    {"I039": i039_values},
)
```

## 2. 基础算子：定义、构造与误差认证

### 2.1 最小基础算子基组（冻结29个）

公式树只输出以下最小基组原语；其他235个算子都作为“宏展开/控制层规则”出现，不再以原高阶算子名出现在树节点中。

#### 逐点基础算子（15个）

| 基础算子 | 构造/作用 | 是否算出误差（Python独立参考） |
|---|---|---|
| `+` | 逐元素加法；二元浮点加法 | 基础四则路径已纳入认证；单独行未在39表中单列，候选为binary64，参考为Fraction |
| `-` | 逐元素减法；一元负号展开为 `0-x` | 同上 |
| `*` | 逐元素乘法 | 同上 |
| `/` | 安全除法；分母为0返回NaN；对应 `div/safe_div` | 有，`div/safe_div` 在基础算子表中均PASS |
| `exp` | `exp(x)`，非有限输入/非有限输出转NaN | 有，`exp` PASS |
| `ln` | 自然对数，定义域 `x>0`；DSL中`log`归一为`ln` | 有，`log` PASS |
| `log1p` | `ln(1+x)`，定义域 `x>-1`；保留以保护微小增量 | 有，`log1p` PASS（含 `1e-12` 用例） |
| `pow` | 实数分支幂 `x^y`；负底数非整数指数→NaN；`0^0=1` | 有，`pow` PASS |
| `round` | 十进制位四舍五入（远离0的中点规则） | 有，`round` PASS |
| `if` | 条件选择；条件非有限→NaN；对应 `ifelse` | 有，`ifelse` PASS |
| `<` | 严格小于；非有限输入→NaN；用于展开所有比较与逻辑 | 有，`lt/gt/ge/le/eq/ne` 均PASS |
| `sin` | 正弦（J分支保留的通用三角函数，当前235金融算子未使用） | 公式树逐点测试覆盖；未列入金融基础算子误差表 |
| `cos` | 余弦（同上） | 同上 |
| `floor` | 向下取整；`ceil`等由其构造 | 有，`floor` PASS |
| `isnan` | 缺失判断，1=NaN、0=有限；`isfinite/nan_to_num`由其构造 | 有，`isnan/isfinite/nan_to_num` PASS |

> 逐点复合算子（`abs/sign/ceil/log10/log2/sqrt/cbrt/tanh/sinh/cosh/sigmoid/softplus/relu/clip/min/max/isfinite/nan_to_num/threshold/sign_amplitude` 及全部比较/逻辑）都在 `formula-tree.mjs` 中展开为上述逐点原语。

#### 记忆/控制基础算子（14个）

| 基础算子 | 构造/作用 | 是否算出误差（Python独立参考） |
|---|---|---|
| `lag(x,k)` | 取历史值；对应 `delay` | I039 差分链路中通过精确参考逐步审计；单独窗口原语误差表未单列 |
| `cal_lag(x,k)` | 按交易日历偏移取历史值 | 未单独认证（UNVERIFIED） |
| `row_index()` | 生成 `0..T-1` 时间索引 | 整数精确，无浮点误差 |
| `roll_sum(x,w)` | 严格全有限窗口补偿求和；`sma/ts_mean` 由它构造 | 未单独代入Python参考误差表（UNVERIFIED）；通过oracle/一致性测试 |
| `roll_var(x,w,ddof)` | 严格全有限窗口两遍补偿方差 | 同上 |
| `roll_quantile(x,w,q)` | 窗口排序统计（type 7线性插值） | 同上 |
| `roll_rank(x,w)` | 当前值在窗口内的经验分位/排名 | 同上 |
| `roll_cov(x,y,w)` | 窗口协方差 | 同上 |
| `rec_ema(x,w)` | 递归指数平滑状态 | 同上 |
| `window_apply(rule,...)` | 窗口/技术指标控制层原语，`rule`为规则参数 | 规则复用已验证实现；逐规则独立误差待补（UNVERIFIED） |
| `state_apply(rule,...)` | 递归状态/通道/ADX/Kalman等控制层原语 | 同上 |
| `panel_apply(rule,...)` | 横截面/分布/尺度/组合控制层原语 | 同上 |
| `linear_apply(rule,...)` | 回归/斜率/残差/PCA控制层原语 | 同上 |
| `special_apply(rule,...)` | 正态分位/领先滞后等专用原语 | 同上 |

### 2.2 Python独立误差认证结果

认证代码：`oplib/python/quant_oplib/precision_controls.py`、`certification.py`。参考轨使用 Python `fractions.Fraction` 精确有理数 + `mpmath 1.3.0` 80位高精度，候选轨使用 Node/mathjs 兼容引擎。

对 **39个基础算子** 各取3个十进制用例，按 `atol=1e-12, rtol=1e-10` 认证：
- **39/39 PASS**
- 最大绝对误差：`4.44e-16`
- 最大相对误差：`1.93e-16`
- 明细：`docs/certification/base_operator_precision.csv` / `.json`

示例（完整39行见CSV）：
```text
exp      PASS
log      PASS
log1p    PASS
pow      PASS
sqrt     PASS
round    PASS
...
```
报告与结果：`docs/09_数值精度认证系统融合报告.md`。

### 2.3 逐步累计误差（I039真实链路）

公式：`threshold(diff(I039,1),0)`；输入：`examples/I039_monthly_original.csv`。

步骤：
1. `I039 = 短期国债余额 / 国债总额 × 100`：候选binary64 vs 精确分数参考；
2. 日频PIT阶梯保持：无算术，误差传递；
3. `diff(I039,1)`：候选binary64差 vs 精确分数差；累计上界=两期比值误差+0.5 ulp局部舍入；
4. `threshold(diff,0)`：用 `ref_diff ± cumulative_bound` 判断阈值是否可能翻转。

结果：**664/664审计行 PASS**，最大累计误差上界 `7.24e-15`，无阈值翻转；逐行数据：
- `docs/certification/trace_I039_steps.csv`
- `docs/certification/trace_I039_steps.json`

## 3. 树的拆开方式：直接调用 mathjs

`oplib/src/ast.mjs` 中的 `parseFormula(expr)` **直接调用 mathjs 的 `parse`** 完成公式字符串的语法解析、运算优先级和 AST 构建（依赖 `mathjs@15.3.0`）。mathjs 只负责解析，不负责求值，也不理解金融算子语义。

拆树流程：
1. mathjs `parse` 得到 AST；
2. `oplib/src/formula-tree.mjs` 做白名单校验、符号/窗口/滞后校验；
3. 逐点算子展开为15个逐点原语；时间记忆算子展开为 `lag/roll_*/...` 原语；其余复杂算子通过控制层原语携带 `rule` 参数；
4. 输出统一生成树：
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
   即 `threshold(diff(I039,1),0)` → `0 < (I039 - lag(I039,1))`。
5. 生成树的所有节点 op 必须属于 `oplib/src/minimal-basis.mjs` 的 `PRIMITIVE_SET`，测试中有深度遍历断言。

示例命令：
```bash
node oplib/bin/quant-opl.mjs tree --text "threshold(diff(I039, 1), 0)"
```

## 4. 拆完之后如何完成计算

### 4.1 直接对生成树求值
`oplib/src/formula-tree-eval.mjs` 的 `evaluateFormulaTree(generated, data, options)` 递归求值：
- 逐点原语节点：用我们自己的语义计算（NaN传播、有限性、定义域、除零、广播、形状检查）；
- 记忆/控制原语节点：调用 `OPS` 注册表中已验证的实现或基础统计函数；
- 树求值不调用 mathjs 求值，只使用我们写的基础算子与树。

```js
import { generateFormulaTree, evaluateFormulaTree } from './oplib/src/index.mjs';

const gen = generateFormulaTree('threshold(diff(I039, 1), 0)', { symbols: ['I039'] });
const out = evaluateFormulaTree(gen, { I039: i039Values });
console.log(out.values);
```

Node CLI / Python桥接：
```bash
cd oplib && npm ci && cd ..
python3 -c "import sys; sys.path.insert(0,'oplib/python'); import quant_oplib as q; print(q.evaluate_formula('threshold(diff(x,1),0)', {'x':[-1,0,2,1]})['values_array'])"
```

### 4.2 完整算子引擎与后端
- `evaluateFormula` / `evaluate_formula`：完整DSL候选引擎（235算子，Node/mathjs AST + 自写校验/求值 + 自写算子实现）；
- `generateFormulaTree` + `evaluateFormulaTree`：最小基组树求值通道；
- `quant_oplib/native_backend.py` / `native_engine.py`：Numba加速镜像；
- `certification.py`：独立Python参考与逐步误差认证。

## 5. 目前检验的正确率/通过率

| 检查项 | 结果 | 通过率 |
|---|---|---:|
| 基础算子独立参考误差认证（39个基础算子×3十进制用例，mpmath 80位+Fraction） | 39/39 PASS，最大绝对误差4.44e-16 | 100% |
| I039逐步累计误差链路（166条观测×4步） | 664/664 PASS，最大累计上界7.24e-15，无阈值翻转 | 100% |
| Step4公式转树覆盖（去重1904条公式） | 1904/1904 成功，树节点仅最小基组原语 | 100% |
| 最小基组树 vs 完整DSL引擎一致性（T=320合成数据逐值比对） | 1904/1904 一致（NaN模式一致，相对误差<1e-9） | 100% |
| causality公式 | 127/127 通过 | 100% |
| edge cases | 37/37 通过 | 100% |
| precision_cases（边界/数值回归） | 17/17 通过 | 100% |
| precision_certification（新增认证测试） | 通过 | 100% |
| native parity（主工作区既有记录） | 600/600 一致，最大误差≈3.5e-14 | 100% |

> **边界声明**：以上是当前测试/认证范围内的工程通过率，不是对所有可能输入的数学证明。记忆/窗口/横截面/线性代数算子的独立Python参考内核、控制层每个rule的逐项误差认证、Excel回读/时点/精度升级恢复等仍按文档要求标为待补/`UNVERIFIED`；在这些项补齐前，不把它们计入“全量235算子认证通过”。

---

## 6. 安装与基础自检
```bash
cd oplib && npm ci && cd ..
pip install -r requirements.txt
node oplib/bin/quant-opl.mjs version     # 应显示 operatorCount: 235
bash oplib/test/run_all.sh               # 独立Oracle、边界、因果、精度认证全部通过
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
- 主要依赖：mathjs 15.3.0（Apache-2.0）、`mpmath`（BSD）、`numpy` 等。
- 本仓库是研究与验证工具，不构成投资建议。
