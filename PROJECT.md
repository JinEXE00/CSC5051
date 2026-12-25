# PROJECT.md --- Inference-Time Scaling: Quality--Latency--Cost Frontier (A6)

## 1. 项目目标与研究问题

### 1.1 研究目标

研究在固定基础模型参数的前提下，增加推理时计算预算能否提升数学推理质量，以及不同策略带来的准确率收益是否值得其额外
Token、费用和延迟。

本项目是一个范围受控、可复现的探索性评测。重点是公平比较策略，而不是训练模型或构建通用
Agent 平台。

### 1.2 研究问题

-   **RQ1 --- Scaling benefit:**
    增加候选生成数量（N=1、4、8，预算允许时扩展至
    16）能否提高准确率？边际收益是否递减？
-   **RQ2 --- Selection quality:** 在同一批候选上，多数投票与 Verifier
    选择的表现有何差异？
-   **RQ3 --- Verification trade-off:** Weak / Strong Verifier
    的准确率收益能否抵消额外成本和延迟？
-   **RQ4 --- Reflection reliability:** Reflection
    能否修正错误答案？又会不会把正确答案改错？
-   **RQ5 --- Difficulty sensitivity:**
    不同策略在三个难度档上的收益是否不同？
-   **RQ6 --- Operating frontier:**
    在不同成本或延迟预算下，哪种策略更合适？

## 2. 数据集与任务

### 2.1 固定数据规模

正式数据集暂定 **90 道题，每档 30 道**：

  难度档   数据集                  数量 说明
  -------- --------------------- ------ --------------------
  Easy     GSM8K                     30 小学应用数学文字题
  Medium   MATH-500 Level 4--5       30 中高难度竞赛数学题
  Hard     AIME                      30 AIME 竞赛题

这里的 Easy / Medium / Hard
是本项目的操作性分层，不是三个数据集官方统一定义的难度标签。报告中必须明确说明这一点。

### 2.2 数据选择与来源记录

-   **GSM8K：** 从公开测试集或明确指定的公开划分中抽取 30
    题。记录数据集版本、split、原始题目 ID 和抽样种子。
-   **MATH-500：** 从 Level 4 和 Level 5 题目中抽取 30
    题。尽量均衡覆盖两个等级；记录原始题目 ID、主题类别和抽样规则。
-   **AIME：** 从明确列出的年份和场次中抽取 30 题。记录年份、场次（如
    AIME I / II）和题号。不得只写"AIME 30 题"而不提供来源清单。

正式实验前冻结题目清单，后续不得根据模型表现替换题目。若题目存在答案缺失、歧义或判分器无法处理，应记录原因并在正式实验前按统一规则处理。

### 2.3 难度分层与结果汇总

三个数据集分别作为三个难度档。报告必须同时给出： - 每个数据集单独的
Accuracy、Cost、Latency； - 三档等权重的宏平均 Accuracy； - 90
题整体的微平均 Accuracy。

由于每档恰好 30
题，宏平均与整体微平均在无缺失样本时数值相同，但仍建议在报告中明确说明权重口径。不能把该总体准确率解释为真实世界数学问题的自然难度分布。

### 2.4 数据污染与局限性

公开基准题可能出现在基础模型训练数据中，尤其是广为流传的竞赛题。报告应将数据污染列为局限性，不得声称已彻底排除污染，除非有独立证据。

## 3. 实验条件与方法

### 3.1 固定条件

正式实验前，在 `config.yaml` 中固定并记录： -
生成模型名称、版本（如可得）及服务商； - 数据集版本、题目 ID
清单和抽样种子； - 基础任务 Prompt 及版本/hash； - 输出 Token 上限； -
temperature、top_p 等采样参数； - 并发数、超时、重试策略； - 输入/输出
Token 价格及价格记录日期； - Verifier 模型和 Prompt（如适用）。

模型参数不训练、不微调。除方法本身必需的指令差异外，尽量保持基础任务
Prompt 和答案格式一致。

### 3.2 正式方法矩阵

  ---------------------------------------------------------------------------
  ID                方法                 候选生成          最终选择
  ----------------- -------------------- ----------------- ------------------
  M0                CoT Baseline         1 个确定性候选    直接采用

  M1                Self-Consistency-4   4 个随机候选      最终答案多数投票

  M2                Self-Consistency-8   8 个随机候选      最终答案多数投票

  M3                Best-of-4 + Weak     与 M1 完全相同的  Weak Verifier
                    Verifier             4 个候选          评分最高者

  M4                Best-of-4 + Strong   与 M1 完全相同的  Strong Verifier
                    Verifier             4 个候选          评分最高者

  M5                Reflection           1 个初始候选 +    采用修订答案
                                         一轮反思修订      

  M6                Adaptive-SC (3+4)    复用 M2 的        前 3 个答案数学等价
                                         前 7 个候选       一致则早停，否则 7 票
  ---------------------------------------------------------------------------

M3/M4 的候选必须与 M1
共用，不能各自重新生成。这样才能在相同候选池上比较多数投票与验证器选择。

M6 不新增 API 请求，只读取 M2 候选池 sample_idx 0..6。运行前必须确认这 7 条生成缓存均存在；缺失时应停止且不得触发生成。先检查 0、1、2：三条都成功提取且答案经数学等价判分一致时，输出 sample_idx 0 并早停；否则对 0..6 投票，丢弃提取失败或不可判分的候选，票数相同选最小 sample_idx。全体都不可判分时记录 parse failure。

Weak / Strong Verifier 必须在实验前定义清楚： -
如果使用不同模型，记录模型名称和版本； - 如果使用同一模型但不同 Prompt
或推理预算，应称为不同验证配置，而不要暗示模型本身更强； - 评分
Prompt、评分维度和输出格式必须预先固定； - Verifier
对候选推理和最终答案进行评估，输出结构化分数及简短理由。

### 3.3 候选池复用与嵌套采样

候选生成与候选选择必须分离：

-   为每道题、每个运行 seed 生成一个候选池；
-   候选池的前 4 个候选供 M1、M3、M4 共用；
-   M2 使用前 8 个候选，其中前 4 个与 M1/M3/M4 相同；
-   M6 在 M2 完成后复用前 7 个候选，不得新增生成请求；
-   可选 SC-16 使用前 16 个候选，其中前 8 个与 M2 相同；
-   Verifier 只在候选选择阶段调用，不得触发候选重新生成。

**N 是候选池/实验配置的规模，不是单个候选生成请求的身份字段。**
单个候选请求由题目、模型、Prompt、采样参数、seed 和 sample_idx
等信息唯一标识。

如果不同方法确实需要不同的生成 Prompt
或参数，则不能共享候选，必须在报告中说明，并将其作为不同生成条件。

### 3.4 SC-16 扩展实验

SC-16 是可选扩展，不属于启动时的必做项目。

先完成 90 题上的基础方法和 Pilot/预算评估，再决定是否运行 SC-16。若 SC-8
相比 SC-4 已无明显收益，或预算/时间不足，则不运行 SC-16。若运行，复用前
8 个候选，只新增 8 个候选。

### 3.5 Reflection

M5
先生成初始答案，再要求模型检查推理过程中的错误并给出修订答案。保存初始响应、反思响应和修订响应。最终准确率以修订答案判定。

额外统计： - Wrong → Correct； - Correct → Wrong； - Wrong → Wrong； -
Correct → Correct。

Reflection 的所有调用都必须计入总 Token、费用和延迟。

### 3.6 重复运行与随机性

随机采样方法建议使用 3 次独立运行（例如 run_id = 11、22、33）。如果 API
不保证严格遵循 seed 参数，应称为独立运行，而不是严格可复现的随机种子。

-   不得把同一份响应复制三遍作为重复运行；
-   记录 run_id、API seed（若支持）、请求参数和原始响应；
-   M0 若 temperature=0
    且服务稳定，可运行一次；若存在输出波动则重复运行；
-   先对 6 题 smoke test 和小规模 Pilot 评估实际预算，再启动 90
    题正式实验。

## 4. 答案格式、提取与判分

### 4.1 生成格式

Prompt 要求模型在末尾明确给出：

`Final answer: <answer>`

但判分器不得假设模型一定遵守格式。

### 4.2 分级答案提取

实现 `extract_final_answer()`，按以下顺序提取：

1.  **明确标记优先：** 查找最后一个 `Final answer:`，提取其后答案内容。
2.  **Boxed 回退：** 若没有明确标记，提取最后一个 `\boxed{...}`。
3.  **受限制的末尾回退：**
    若以上均未命中，只在响应末尾存在清晰、短小且符合预设数学答案语法时提取；不得从长篇推导中随意猜测某个数字。
4.  **失败：** 仍无法提取则标记 `parse_failure`。

对于
`\boxed{...}`，必须正确处理嵌套花括号，不能依赖无法处理嵌套的简单正则表达式。

每条结果记录： - `extraction_method`（final_answer_tag / boxed_fallback
/ trailing_fallback / failed）； - `extracted_answer`； -
`parse_status`； - 原始响应。

若出现多个
`Final answer:`，默认使用最后一个明确标记；若末尾内容无法解析，应标记失败，而不是擅自回退到更早的答案。

### 4.3 数学判分

使用适合数学表达式的等价判分工具（例如
`math_verify`），配合必要的答案归一化。覆盖整数、负数、小数、分数、常见
LaTeX、`\boxed{}` 和数据集特定答案格式。

-   GSM8K：注意从参考答案中提取标准数值答案；
-   MATH：处理等价数学表达式；
-   AIME：处理整数答案，并验证是否符合该数据集的答案范围/格式要求。

无法解析时，主 Accuracy 按错误计入，同时单独报告 Parse Failure
Rate。若判分工具无法可靠处理某个样例，必须保留并标记
`ungradable`，在正式实验前制定统一处理规则，不能事后选择有利结果。

### 4.4 判分器测试

正式 API 实验前，必须通过人工构造测试： - `Final answer: 42` -
`Final answer: \boxed{42}` - 无 Final answer 标记但有 `\boxed{42}` -
嵌套 `\boxed{...}`； - 负数、分数、小数； - 多个 Final answer 标记； -
只有推导、没有明确最终答案； - 无关数字出现在推导中； -
空响应和截断响应。

## 5. 缓存、请求身份与公平性

### 5.1 分阶段缓存

缓存按**实际 API 请求身份**生成，而不是按高层实验方法生成。

**Generation Cache Key** 至少包含： - problem_id； - model_name /
model_version； - generation_prompt_hash； - system_prompt_hash； -
temperature、top_p、max_output_tokens 等影响输出的参数； -
seed（若服务支持）； - sample_idx； - input_hash。

Generation Cache Key **不得包含** `method` 或总候选数 `N`。因此 M1/M3/M4
可以共享相同前 4 个候选，M2/SC-16 也可以复用前面已生成的候选。

**Verification Cache Key** 至少包含： -
candidate_hash（单条候选内容的 hash）； - verifier_model /
verifier_version； - verifier_prompt_hash； - verifier 参数和输出限制。

Verifier 采用 **Pointwise** 方式：每条候选独立评分，可并行执行；不得把候选集合打包成一次联合排序请求。候选内容 hash 使评分缓存可跨候选池和方法复用。

**Reflection Cache Key** 至少包含： - initial_response_hash； -
reflection_model / version； - reflection_prompt_hash； - reflection
参数。

缓存 Key
应包含所有真正影响该阶段请求结果的输入和参数。若请求内容发生变化，必须生成新
Key。

### 5.2 实验记录与缓存分离

缓存只负责避免重复 API 调用；实验记录负责说明某方法如何使用结果。

-   每个候选有唯一 `candidate_id` 和 `request_id`；
-   候选池有 `candidate_pool_id`；
-   M1、M3、M4 各自的实验记录引用相同的 candidate_id；
-   M2 引用前 4 个共享候选及新增 4 个候选；
-   不得因请求被缓存命中而省略对应方法的实验记录；
-   每种方法的最终答案、Verifier 分数和成本归属都应能追溯。

共享请求的实际费用只计一次。方法层面展示成本时，应明确共享生成成本的分摊口径；建议同时报告系统实际总费用，以及按方法计算时的共享成本分摊方式，避免把同一笔费用重复加总。

## 6. 指标与统计分析

### 6.1 主要指标

-   Accuracy；
-   Input Tokens / Output Tokens / Total Tokens；
-   API Cost；
-   End-to-End Latency（每题从开始处理到最终答案产生的墙钟时间）；
-   Generation Latency；
-   Verification Latency；
-   Parse Failure Rate；
-   API Failure / Retry Rate。

优先使用服务端返回的 usage；若无法取得，则根据 Token
数和有记录日期的价格表估算，并标注为估算值。缓存命中不得重复计费。

### 6.2 延迟测量

记录并发数。并行候选生成的端到端延迟使用真实墙钟时间，不得把各请求耗时简单相加。API
排队、限流、重试和退避等待均计入端到端延迟。

不同并发设置下的延迟结果不能混在同一比较中而不作说明。Token/费用与延迟是不同维度，并行降低等待时间不代表减少计算成本。

M3/M4 复用 M1 的候选时，方法级端到端延迟必须继承该共享候选实际发生的 Generation Latency，再加该方法的 Verification Latency。缓存命中仅避免再次调用和计费，不能将已复用候选的生成延迟记为 0。并行请求的端到端时间仍按真实墙钟时间记录。

M6 的 early-stop 延迟为 sample_idx 0..2 的原始生成延迟最大值；未早停时为前 3 条延迟最大值加 sample_idx 3..6 延迟最大值。方法成本按实际使用候选计：早停计前 3 条，继续投票计前 7 条。`experiments.jsonl` 每条方法记录均包含 `early_stopped`。

### 6.3 公平比较

报告两个视角：

1.  **配置视角：** 对比各方法的准确率、Token、费用和延迟。
2.  **预算视角：** 在相近实际费用或 Token 预算下比较准确率。

不能仅因为候选数相同就认为总预算相同；Verifier、Reflection
和重试产生的全部成本必须计入。

对于 M1/M3/M4，候选生成成本是共享的。比较策略效果时应分别展示： -
共享候选生成成本； - 各自额外的选择/验证成本； - 总体端到端成本。

### 6.4 Oracle Pass@N

可额外计算 Oracle Pass@N：若 N 个候选中至少存在一个正确答案，则 Oracle
视为正确。它表示候选池中潜在的正确答案上限，不是实际可部署的选择策略，不得计入实际方法的
Pareto 排名。

### 6.5 统计报告

至少报告： - 各方法总体 Accuracy； - GSM8K、MATH-500、AIME 分别的
Accuracy； - 每次独立运行结果及 mean ± std； - 按题目 Bootstrap 的 95%
CI； - 平均 Token、费用、端到端延迟； - Parse Failure Rate、API Failure
Rate、重试数； - Reflection 正确性转移； - SC 不同 N 的边际收益。

重复运行标准差反映采样波动；按题目 Bootstrap CI
反映题目样本不确定性，两者不能互相替代。小样本差异应谨慎解释。

### 6.6 核心图表

至少输出：

1.  `fig1_pareto_cost.png`：X=每题实际费用，Y=Accuracy；
2.  `fig2_pareto_latency.png`：X=每题端到端延迟，Y=Accuracy；
3.  `fig3_difficulty_breakdown.png`：三个数据集/难度档上的方法准确率；
4.  `fig4_scaling_curve.png`：SC N=1、4、8（若执行则含 16）的
    Accuracy--N 曲线。

Pareto frontier 只对实际可执行方法计算。Oracle
只能作为单独的理论上限标记。图表注明样本量、运行次数、并发设置和误差区间（数据允许时）。

Cost 与 Latency Pareto 图必须包含 M6，并与 M1/M2 一并展示，以比较自适应早停在成本和延迟上的权衡。M6 的早停率也应在结果表中报告。

## 7. 最终交付物

-   可运行的 Python 评测代码；
-   `config.yaml`、`.env.example`、`.gitignore`；
-   数据准备脚本和 90 题 ID 清单；
-   原始响应与逐请求 JSONL 日志；
-   可断点续跑的缓存；
-   汇总 CSV；
-   分析绘图脚本及图表；
-   `REPORT.md`：研究问题、数据、实验方法、结果、统计不确定性、失败案例和局限性。

报告只能基于真实实验结果，不得编造结果或把 Mock 数据混入正式结果。
