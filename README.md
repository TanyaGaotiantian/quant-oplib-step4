# quant-ai-step4 — 量化AI产线环节四算子库与编排管线

本仓库包含：
1. **`oplib/`**：基于 mathjs 15.3.0 的量化金融算子库与AST公式引擎（235个算子，Node + Python桥接）。
2. **`docs/`**：算子手册、架构/API、验收标准、选型调研、10轮验证报告与缺陷台账。
3. **`docs/04_提示词更新_环节四_GitHub分发版.md` 与同名 docx**：更新版提示词，含 GitHub 获取/安装/自检/调用协议。

> 仓库不包含运行数据、行情缓存、文献摘要或任何密钥。请使用你自己的数据源与 skills（如 `market-data-hub`、`alphaengine`）运行。

## 1. 环境要求
- Node.js **>= 22**、npm
- Python **>= 3.10**，依赖：`numpy pandas scipy pyarrow openpyxl python-docx matplotlib`（见 `requirements.txt`；DuckDB 可选）
- 若运行完整环节一至三：需要已安装相应 skills（`market-data-hub`、`alphaengine`、`financial-research-retrieval` 等）；脚本会从 `~/.agents/skills/`、`~/.dsh/skills/` 或环境变量 `MARKET_DATA_HUB_SKILL` / `ALPHAENGINE_SKILL` 查找。

## 2. 安装与自检
```bash
# 在仓库根目录
cd oplib && npm ci && cd ..
pip install -r requirements.txt

node oplib/bin/quant-opl.mjs version     # 应显示 operatorCount: 235
node oplib/bin/quant-opl.mjs catalog --pretty | head -40
bash oplib/test/run_all.sh               # 独立Oracle + 边界 + 因果审计全部通过
```

## 3. 正式认证与候选计算

正式发布使用 [数值精度认证 API](docs/09_数值精度认证.md) 或 `quant-opl certify`，接受原始十进制、按日期对齐的数据和可得时点。通过精度闸门的结果可输出三列 Excel，并执行回读复验。 [Skill 执行说明](SKILL.md) · [覆盖审计](docs/certification-coverage.json)

下方示例使用普通候选计算接口，供检查 DSL、算子行为和数值对照。
```bash
node oplib/bin/quant-opl.mjs validate \
  --formula "ts_zscore(ts_slope(us_real10, 60), 120)" \
  --symbols us_real10 --windows 5,10,20,30,50,60,100,120,200,252
```
```python
import sys; sys.path.insert(0, 'oplib/python')
import quant_oplib as qlop
r = qlop.evaluate_formula('ts_zscore(ts_slope(us_real10, 60), 120)',
                          {'us_real10': [...]}, allowed_windows=[5,10,20,30,50,60,100,120,200,252])
print(r['values_array'])  # 逐日因子值；同时返回 ast / functions
```

## 4. 关于环节一至四的编排脚本
本仓库**不包含**发送方用于10轮验证的环节一至四编排脚本（`fetch_*`、`build_step*`、`step4_engine.py` 等）。原因：
- 接收方已有完整提示词和 `market-data-hub`、`alphaengine` 等 skills，应由其 AI 按提示词完成取数、文献检索、遍历编排、回测与闸门；
- 算子库是唯一必须统一的“因子计算公式→因子值”计算层；编排层可以按各自 AI 的实现方式编写；
- 发送方验证脚本绑定了10个示例标的、固定数据路径、固定起始日期、仅首个指标作为基础量及共享窗口遍历配置，并不是通用生产编排框架，直接分享容易误导。

接收方需要统一遵守的接口只有：
1. 公式使用 `quant-oplib` DSL，正式计算通过认证入口。
2. 所有因子数学计算必须调用 `quant-oplib`，禁止手写 NumPy/Pandas 公式替代；
3. 数据面板列名与公式符号一致，并完成 `available_at` 时点对齐；
4. 发布只使用认证通过的因子，审计保留表达式、可得时点和失败状态。

## 5. 提示词
更新版提示词见 `docs/04_提示词更新_环节四_GitHub分发版.md`（及同名 docx）。请把其中的 `<YOUR_GITHUB_REPO_URL>` 替换成你的仓库地址后再发给使用者。

## 6. 资产与许可
- 代码许可：MIT（见 `LICENSE`）。
- 依赖：mathjs 15.3.0（Apache-2.0）。
- 仓库不包含数据、研报内容与运行产物；请遵守你的数据源/技能许可。
- 本仓库是研究/验证工具，不构成投资建议。算子库的“准确”按独立 Oracle、边界、因果与端到端测试定义，不是形式化数学证明；验证运行采用32组合+选项分层覆盖+10档共享窗口，而非无削减全量笛卡尔搜索。


## 8. Native acceleration (optional)

`oplib/python/quant_oplib/native_backend.py` and `native_engine.py` provide a Numba mirror of the Node operator semantics for high-throughput Step-4 traversal (parity tested against the Node engine via `oplib/test/native_parity.py`, 600/600 formulas, max abs error ~3.5e-14). The canonical semantic reference remains the Node/mathjs `quant-oplib` engine.
