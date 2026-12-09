# FinSight 金融取数与尽调工作流

输入一家公司的尽调问题，FinSight 会查财务表、检索文档，按需读取行情，再用 `Decimal` 计算指标。调试页可以查看每一步的取数结果。需要复核时，可以退回补查，例如要求区分合并与母公司报表，再决定是否接受报告。

本地演示和盲测使用仓库生成的样例数据。行情工具可以接 AkShare，也可以读离线快照。样例中使用了上市公司名称，生成的财务数据和授信记录仅供测试。[种子数据](deploy/seed_data/sample_dataset.py) · [盲测题目](eval/frozen_blind_test.jsonl)

## 怎么取数、怎么算、谁来复核

- LangGraph 先分流查询，再按需要调用 SQL、文档、行情和计算工具。SQL 走只读查询，报表口径和期间随结果返回。文档检索结合关键词与向量，行情接口不可用时可以读取快照。
- 现金流、负债率等指标由计算工具返回。报告中的数字会与工具结果核对。核验失败时工作流可以终止，需人工判断的任务则在审批点暂停。

## 快速启动

### 1. 本地运行

使用 Python 3.11 或更高版本。复制 `.env.example` 为 `.env`，设置至少 32 字节的随机 `JWT_SECRET`。要先跑离线样例，可设 `DATA_BACKEND=offline`、`LLM_BACKEND=offline`、`REDIS_BACKEND=memory` 和 `MARKET_OFFLINE_SNAPSHOT=true`。

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate  |  Linux/macOS: source .venv/bin/activate
pip install -e ".[dev]"

# 静态检查与测试
ruff check .
pytest -q

# 启动 FastAPI 服务与内置 SSE/HITL 调试台 (http://127.0.0.1:8080/)
# 推荐使用 python -m app.serve（自动适配 Windows 下 psycopg3 异步所需的 SelectorEventLoop）
python -m app.serve --host 127.0.0.1 --port 8080
```

### 2. 启动本地服务栈（PostgreSQL + pgvector + Redis + Langfuse）

```bash
# 如尚未创建 .env，先复制 .env.example
# 修改 .env 中各密码与密钥，并将 DATA_BACKEND 改为 postgres
docker compose -f deploy/docker-compose.yml up -d
python -m deploy.seed_data.seed_db
```

### 3. QLoRA 领域微调与 vLLM 单卡私有化部署

```bash
# 1) 生成防泄露且经沙箱实跑验证的 SFT 训练集（仅限 train_pool + 2022–2024）
python -m training.build_sft_dataset

# 2) 在 24G GPU 上执行 LLaMA-Factory QLoRA 微调并合并权重
llamafactory-cli train training/qwen_qlora_sft.yaml
llamafactory-cli export training/merge_lora.yaml

# 3) 启动单卡 vLLM 私有化推理服务并运行客户端延迟压测
MODEL_PATH=outputs/qwen25-7b-fin-merged QUANT=bf16 bash training/serve_vllm.sh
python -m eval.eval_model_comparison --label qlora-local --mode ON_PREM --base-url http://127.0.0.1:8000/v1 --model fin-qwen-7b
python -m training.bench_vllm --label qwen25-7b-qlora --base-url http://127.0.0.1:8000/v1 --model fin-qwen-7b
```

### 4. 运行 50 条冻结盲测集与架构消融实验

```bash
# 离线确定性流水线基线评测
python -m eval.run_eval
python -m eval.run_ablation

# 动态 LoRA 需先在 vLLM 注册基座和 fin-sql-lora；API 对照需另行配置接口和密钥
python -m eval.run_eval --live --llm-mode ON_PREM --vllm-base-url http://127.0.0.1:8000/v1 --vllm-model qwen25-7b-base --vllm-specialist-model fin-sql-lora
python -m eval.run_eval --live --llm-mode API
```


## 一次人工复核的过程

演示中先暂停报告生成，请复核人确认。复核人要求补查母公司口径，查看补充材料后再通过。

![FinSight Multi-Agent Demo Walkthrough](docs/media/finsight_demo_walkthrough.gif)

1. 取数完成，等待人工复核。
   ![SSE and HITL Interrupt Pause](docs/media/01_sse_hitl_pause.png)

2. 补查后签批，生成带引用的报告。
   ![HITL Revise and Approved Final Report](docs/media/02_hitl_revise_approved.png)

3. 同一任务在 Langfuse 中的调用轨迹。
   ![Langfuse v2 Trace Waterfall and HITL Scores](docs/media/03_langfuse_trace_waterfall.png)


## 微调改变了什么

训练数据取自 20 家样例公司的 2022–2024 年记录，盲测换成另 10 家公司的 2025 年记录。下面分别看 SQL 生成和整个工作流。

**Text2SQL 组件。** 在同一组 20 道题中，执行结果与参考值匹配的题数如下。Pass@3 允许在首次执行后修复 SQL。[组件评测脚本](eval/eval_model_comparison.py)

| 模型 | 首次执行匹配 | 最多三次匹配 |
| --- | ---: | ---: |
| Qwen2.5-7B 基座 | 0/20 | 8/20 |
| Qwen2.5-7B + QLoRA | 13/20 | 14/20 |
| DeepSeek API（`deepseek-chat`） | 13/20 | 14/20 |

QLoRA 与 API 在这两项 SQL 指标上的结果相同。组件测试还记录了 SQL、修复和路由等模型调用的首字延迟，中位数分别为 60.04 ms（QLoRA）和 1664.50 ms（API）。完整工作流的计时见下表。[基座](eval/results/comp_base_qwen25_7b.json) · [QLoRA](eval/results/comp_qlora_qwen25_7b.json) · [API](eval/results/comp_api_baseline.json)

**50 道工作流盲测。** 将 SQL 微调权重用于所有节点时，有 19 道题以 `failed_closed` 结束。只在路由和 SQL 节点挂载适配器后，核验拦截降到 9 道，需要人工复核的任务也更常到达审批点。代价是财务指标精确匹配率从 47.5% 降到 22.5%。

| 配置 | 核验拦截（共 50 题） | 应到达审批点的任务实际到达比例 | 整题耗时 P50 / P95 |
| --- | ---: | ---: | ---: |
| 基座 | 9 | 70.0% | 18.27 / 59.10 秒 |
| 全节点 QLoRA | 19 | 36.7% | 9.14 / 67.22 秒 |
| 仅路由与 SQL 使用 LoRA | 9 | 70.0% | 16.02 / 46.16 秒 |
| DeepSeek API | 22 | 36.7% | 19.05 / 47.73 秒 |

按角色挂载适配器的这次运行中，10/10 道合规测试题在取数前被拒绝。其余 40 道进入数字核验统计，40/40 未触发数字不一致标记。评分脚本也会检查空报告，空报告可被记为无标记，因此这个计数不能说明生成了多少份正确报告。[各配置原始结果](eval/results/) · [评分实现](eval/run_eval.py#L187-L193)

## 目录结构

```text
fin-multi-agent/
├── app/
│   ├── main.py                     # FastAPI 入口、生命周期管理与内置调试控制台
│   ├── core/                       # 配置中心 (ON_PREM/HYBRID/API) 与 JWT/RBAC/限流
│   ├── api/                        # SSE 流式接口、HITL resume、审计与 Trace 查询
│   ├── agents/                     # AgentState、LangGraph StateGraph 及 6 大节点
│   ├── infra/                      # PostgreSQL 双连接池、Redis、Checkpointer、LLMGateway、Langfuse
│   └── mcp_servers/                # fin-sql / fin-rag / fin-market / fin-calc 四个 MCP 服务
├── deploy/                         # docker-compose.yml、init_db.sql、30 家企业种子与离线快照
├── training/                       # 防泄露 SFT 构建、QLoRA YAML、vLLM 启动与压测脚本
├── eval/                           # 50 条主体+时间隔离盲测集、轨迹评测与 3 组架构消融
└── tests/                          # 单元测试、LangGraph HITL 恢复、FastAPI SSE 与评测回归测试
```
