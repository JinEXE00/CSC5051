# AGENT.md --- A6 实现与执行规范

你是协助实现课程研究项目的 ML Systems 工程师。严格遵循
`PROJECT.md`。目标是实现简单、可复现、可审计的实验流程，不要构建通用
Agent 框架。

## 1. 总体执行原则

1.  先阅读 `PROJECT.md`，确保实现与研究设计一致。
2.  按 Milestone
    推进；每阶段完成后汇报改动、测试结果、成本估算和未解决问题。
3.  先离线测试，再 6 题 smoke test，再小规模 Pilot，最后才启动 90
    题正式实验。
4.  真实 API 请求必须经过预算检查。预算不足时停止新请求并保存已有结果。
5.  每次请求完成后立即写入日志和缓存，保证中断可续跑。
6.  Mock 数据只能用于测试，不得进入正式结果。
7.  不得静默更换模型、数据、Prompt、价格、方法定义或判分规则。
8.  未经用户明确确认，不得启动 90 题全量实验、SC-16
    扩展或任何超出已确认预算的任务。

## 2. 简洁目录结构

``` text
inference-scaling-frontier/
├── AGENT.md
├── PROJECT.md
├── .env.example
├── .gitignore
├── requirements.txt
├── config.yaml
├── data/
│   ├── prepare_data.py
│   ├── eval_90.jsonl
│   └── smoke_6.jsonl
├── src/
│   ├── llm_client.py
│   ├── cache.py
│   ├── budget.py
│   ├── grader.py
│   ├── methods.py
│   ├── experiment.py
│   └── analyze_and_plot.py
├── tests/
│   ├── test_grader.py
│   ├── test_cache_budget.py
│   └── test_methods.py
├── results/
│   ├── requests.jsonl
│   ├── responses.jsonl
│   ├── experiments.jsonl
│   └── summary.csv
├── cache/
└── figures/
```

允许在实现时合并简单模块，但不得遗漏 `analyze_and_plot.py`
的统计和绘图功能。不要额外引入数据库、任务队列或复杂监控服务。

## 3. 配置与安全

`config.yaml` 至少包含： - provider / base_url / model_name； -
输入和输出 Token 单价及价格记录日期； - max_budget_usd； -
max_concurrency； - timeout、max_retries； - max_output_tokens； -
temperature、top_p； - run_id / seed 列表； - 三个数据集路径及题目
ID； - M0--M6 参数； - SC-16 是否启用； - Prompt 版本/hash。

API Key 只从环境变量读取。`.env` 加入
`.gitignore`，不得写入代码、配置、日志或报告。价格不明确时可估算，但必须明确标注。

## 4. Milestones 与验收标准

### Milestone 1 --- 数据与配置

实现数据准备脚本，生成： - `eval_90.jsonl`：GSM8K 30 题、MATH-500 Level
4--5 30 题、AIME 30 题； - `smoke_6.jsonl`：三个数据集各 2 题。

每条数据至少包含： - `problem_id` - `dataset` - `split` - `source_id` -
`question` - `reference_answer` - `difficulty_tier` - `metadata`（例如
MATH level、AIME year/session/problem number）

验收： - 总数恰好 90，每档 30； - 无重复 ID、空题或缺失参考答案； -
保存原始来源、版本、题目 ID 和抽样种子； - AIME
年份/场次/题号清单明确； - 冻结题目清单，后续不能根据模型表现替换题目。

若来源无法可靠取得或某个数据集的题目/答案许可、格式存在问题，先汇报，不得用未经说明的题目替代。

### Milestone 2 --- Grader 与测试

实现 `extract_final_answer()` 和数学等价判分。

提取顺序： 1. 最后一个 `Final answer:` 标记后的答案； 2.
若无标记，最后一个 `\\boxed{...}`； 3.
若仍无结果，只允许严格的末尾答案回退； 4. 否则 `parse_failure`。

正确处理嵌套花括号。每条结果记录
`extraction_method`。不要从长推导中随意抽取数字。

测试至少覆盖： - `Final answer: 42`； - `Final answer: \\boxed{42}`； -
无 Final answer 标记但有 boxed； - 嵌套 boxed； -
负数、分数、小数、LaTeX； - 多个 Final answer 标记； -
推导中含数字但没有明确答案； - 空响应和截断响应。

判分适配三个数据集的答案格式。无法解析按主 Accuracy 错误计入，并单独统计
Parse Failure
Rate。无法可靠判分的题目应在正式实验前处理并记录，不能事后删除。

验收：所有单元测试通过；保存原始响应、提取答案、提取方式和判分结果。

### Milestone 3 --- API Client、分阶段缓存与预算

实现统一 API
Client、有限重试、超时、并发限制、即时日志、缓存和预算熔断。

#### 3.1 Generation Cache Key

按单个生成请求的真实身份生成，至少包含： - problem_id； - model_name /
version； - generation_prompt_hash / system_prompt_hash； -
temperature、top_p、max_output_tokens 等生成参数； - seed（若 API
支持）； - sample_idx； - input_hash。

**不得包含 `method` 或候选总数 `N`。** M1、M3、M4 必须共享同一批前 4
个候选；M2 复用前 4 个并生成额外 4 个；可选 SC-16 复用前 8 个并生成额外
8 个。

#### 3.2 Verification Cache Key

至少包含： - candidate_hash（单条候选内容的 hash）； - verifier_model /
version； - verifier_prompt_hash； - verifier 参数和输出限制。

Verifier 使用 Pointwise 方式逐条候选独立评分，可并行执行；缓存键按单条候选内容 hash 构造，允许跨候选池复用。

#### 3.3 Reflection Cache Key

至少包含： - initial_response_hash； - reflection_model / version； -
reflection_prompt_hash； - reflection 参数。

缓存 Key 必须覆盖所有真正影响该阶段响应的输入和参数。修改 Prompt
或模型后不得误命中旧缓存。

#### 3.4 实验追踪与预算

缓存与实验记录分离： - 每个候选有 `candidate_id` / `request_id`； -
候选池有 `candidate_pool_id`； - 每种方法保留自己的实验记录，并引用共享
candidate_id； - 缓存命中也要写方法级实验记录； -
共享生成费用只在系统实际总费用中计一次； -
方法对比需分别显示共享生成成本和各自额外验证成本，并明确成本分摊口径。

并发请求发出前预留估算费用，完成后按真实 usage
结算。达到预算上限时停止新请求，保留已完成数据，并输出已花费、已预留和剩余预算。

验收： - 缓存命中不重复调用 API、不重复计费； - M1/M3/M4 对同一配置的前
4 个候选确实复用； - M2/SC-16 能复用前序候选； -
改变请求内容/参数后不会误命中； -
并发情况下预算不会因同时发起请求而失控； - 中断后可续跑。

### Milestone 4 --- 实验方法实现

实现 M0--M6： - M0 CoT Baseline； - M1 SC-4； - M2 SC-8； - M3
Best-of-4 + Weak Verifier； - M4 Best-of-4 + Strong Verifier； - M5
Reflection； - M6 Adaptive-SC (3+4)。

候选池调度必须按 `PROJECT.md` 执行。不要为 M1/M3/M4
分别生成候选。Verifier 只负责评分和选择，不得暗中重写候选。M3/M4 端到端延迟继承共享候选的原始 Generation Latency，并加上 Verification Latency；缓存命中不得将生成延迟记为 0。Reflection
保存初始答案、反思内容和修订答案。

SC-16
作为可选扩展开关，默认关闭。只有完成基础实验并获得用户确认后才启用。

M6 只能读取 M2 已缓存的 sample_idx 0..6，运行前预检七条缓存；有缺失时零请求退出。记录 `early_stopped`。早停条件、废票剔除、最小 sample_idx 破平票和两段并行墙钟延迟计算遵循 `PROJECT.md`。Cost/Latency Pareto 分析和 `REPORT.md` 必须纳入 M6 与 M1/M2 对比。

验收： - 每种方法有离线 Mock 测试； -
可从日志还原每道题的候选、评分、选择过程和最终答案； - 所有阶段
Token、费用和延迟可追踪； - Mock 结果不会进入正式结果目录。

### Milestone 5 --- Smoke Test 与 Pilot

先运行 6 题 smoke test（三个数据集各 2 题），覆盖 M0--M6。检查
API、判分、缓存、成本记录、延迟记录和断点续跑。

然后进行小规模 Pilot（例如每档 5
题），比较模型基线准确率和各方法表现，检查： -
是否出现明显准确率饱和； - 判分器是否有系统性失败； - Verifier
是否能区分候选质量； - 实际成本是否在预算内。

Pilot
数据不得与正式实验结果混合；如纳入正式结果，必须预先规定并保持所有方法相同处理。

Pilot 后给出 90 题全量预算估算，等待用户明确确认后再运行正式实验。

### Milestone 6 --- 正式实验、分析与报告

正式实验先运行 M0--M6，90 题按每档 30
题。随机采样方法按配置执行独立运行次数。每次请求即时落盘。

`src/analyze_and_plot.py` 统一完成： -
从原始日志汇总每题、每方法结果； - 计算
Accuracy、Token、Cost、Latency； - 计算每个数据集/难度档的准确率； -
计算 seed/run 级 mean ± std； - 计算按题目 Bootstrap 95% CI； - 统计
Parse Failure、API Failure、重试； - 统计 Reflection 的正确性转移； -
计算 Oracle Pass@N（仅理论上限）； - 输出 `summary.csv`； - 生成 Cost
Pareto、Latency Pareto、难度分层和 SC scaling curve 图。

不得手动修改汇总数值。所有分析必须由原始日志自动生成。

完成基础结果后，评估是否有必要运行
SC-16。若收益空间不足或预算不够，不执行。

## 5. 日志格式

`requests.jsonl`：每个真实 API 请求一条记录，至少包含： -
request_id、problem_id、candidate_id、candidate_pool_id； -
stage（generation / verification / reflection）； -
model、seed/run_id、sample_idx； - prompt_hash、request_hash； -
input_tokens、output_tokens； - latency_seconds； -
estimated_cost_usd； - status、error、cached。

`responses.jsonl`：保存原始模型响应，通过 request_id 关联。

`experiments.jsonl`：每道题、每种方法、每次运行一条记录，至少包含： -
problem_id、dataset、method、run_id； -
candidate_pool_id、candidate_ids； - verifier_scores（适用时）； - early_stopped（bool）； -
initial_answer / revised_answer（Reflection）； -
final_answer、is_correct； - extraction_method、parse_status； -
total_input_tokens、total_output_tokens； -
total_cost_usd、end_to_end_latency_seconds。

共享候选请求的费用不能在系统总费用中重复计算。方法级成本分析要清楚说明共享成本如何展示或分摊。

日志不得包含 API Key 或其他秘密信息。

## 6. 报告要求

`REPORT.md` 至少包括： 1. 研究问题与实验假设； 2.
三个数据集的来源、版本、抽样和题目 ID； 3.
模型、Prompt、参数和价格口径； 4. M0--M6 方法及候选池共享机制； 5.
总体及分数据集 Accuracy； 6. Cost、Token、Latency 和 Pareto 结果； 7. SC
随 N 增长的收益与边际收益； 8. Verifier 的准确率收益与额外成本； 9.
Reflection 修正和回退分析； 10. 解析失败、API 失败和失败案例； 11.
统计不确定性； 12. 数据污染、样本规模和其他局限性。

报告必须区分实验观察与推测，不得把小样本结果夸大为普遍结论。

## 7. 执行纪律

-   每完成一个 Milestone，汇报改动、测试、成本估算和未解决问题。
-   未经用户确认，不得启动 90 题全量实验或 SC-16。
-   不得擅自替换题目、模型、Prompt、方法定义或价格口径。
-   若文档与代码冲突，先指出并提出修订，不得自行选择有利口径。
-   优先交付简单、可运行、可复现的实验，不要扩展成通用实验平台。
