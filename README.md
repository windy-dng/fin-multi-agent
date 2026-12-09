# FinSight Multi-Agent — 多源金融投研与授信尽调智能体平台

面向商业银行对公授信尽调与券商投研归因场景构建的企业级 **Multi-Agent 系统**，整合 **LangGraph 状态机编排、MCP 多源工具协议、PostgreSQL (`pgvector`) + Redis 7、FastAPI SSE + HITL 断点审批、Langfuse 全链路可观测、QLoRA 领域微调与 vLLM 私有化部署**。

---

## 核心架构特性

1. **LangGraph `StateGraph` 多步状态编排 & HITL 断点恢复**
   - `Router`（合规门禁 + 快慢路径分流）→ `Planner`（任务拆解与反馈重规划）→ `Send` API 多工具并发执行 → `Decimal` 确定性指标核算 → `Critic / Verifier`（代码级数字硬对账 + 跨源口径核验 + `Fail-Closed` 熔断）→ `HITL Gate`（`interrupt()` + `AsyncPostgresSaver` 跨进程/跨时段持久化审批恢复）。
2. **MCP 标准化多源工具与安全隔离 (`app/mcp_servers/`)**
   - `fin-sql-mcp`：动态 Schema Linking、`sqlglot` AST 只读白名单防线（禁止 DDL/DML/系统表/多语句，自动强制 `LIMIT 200`）、PostgreSQL 专属 `fin_readonly` 角色隔离与 **SQL 报错自修复循环**。
   - `fin-rag-mcp`：PostgreSQL 16 `pgvector` (HNSW) + `jieba` 预分词 `tsvector` GIN 索引的 **RRF 混合检索** + Cross-Encoder Rerank 挂钩，并预留 `MilvusVectorRepository` 扩展接口。
   - `fin-market-mcp`：封装 AkShare 实时行情与公告，内置 Redis TTL 缓存与 `market_snapshots.json` 离线确定性兜底快照。
   - `fin-calc-mcp`：纯 `Decimal` (`ROUND_HALF_UP`) 财务指标引擎（自由现金流剪刀差、现金短债比、同比/环比、CAGR、资产负债率、授信使用率），杜绝模型心算误差。
3. **企业级后端与可观测 (`app/api/`, `app/infra/`)**
   - FastAPI SSE 流式接口（`/api/v1/tasks/stream` 与 `/api/v1/tasks/{thread_id}/resume`），HITL 挂起时优雅释放连接。
   - JWT + RBAC + IDOR 防越权校验、Redis 令牌桶限流与分布式幂等锁、不可变审计日志 `app_meta.audit_logs`、Langfuse 全链路 Trace 与审批打分闭环。
4. **私有化微调与防泄露评测 (`training/`, `eval/`)**
   - 严格实行 **企业主体隔离**（20 家 `train_pool` vs 10 家 `blind_test_pool`）与 **时间切分**（`2022–2024` 训练 vs `2025` 盲测），所有 SFT SQL 样本均经只读沙箱实跑过滤。
   - 提供面向单卡 24G 的 `Qwen2.5-7B-Instruct` / `Qwen3-8B` LLaMA-Factory QLoRA 配置、`vLLM` 私有化启动脚本及 `TTFT / TPOT / 显存 / 成本` 压测脚本。

---

## 快速启动

### 1. 本地离线开发与全量测试（无需 Docker / GPU）

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate  |  Linux/macOS: source .venv/bin/activate
pip install -e ".[dev]"

# 代码静态检查与全量测试（覆盖 SQL 防线、Decimal、RRF、行情缓存、LangGraph HITL、FastAPI SSE、盲测与消融）
ruff check .
pytest -q

# 启动 FastAPI 服务与内置 SSE/HITL 调试台 (http://127.0.0.1:8080/)
# 启动前请设置至少 32 字节的 JWT_SECRET（或复制 .env.example 为 .env）
# 推荐使用 python -m app.serve（自动适配 Windows 下 psycopg3 异步所需的 SelectorEventLoop）
python -m app.serve --host 127.0.0.1 --port 8080
```

### 2. 启动企业级中间件栈（PostgreSQL + pgvector + Redis + Langfuse）

```bash
cp .env.example .env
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
python -m training.bench_vllm --label qwen25-7b-qlora --base-url http://127.0.0.1:8000/v1 --model fin-qwen-7b
```

### 4. 运行 50 条冻结盲测集与架构消融实验

```bash
# 离线确定性流水线基线评测
python -m eval.run_eval
python -m eval.run_ablation

# 接入真实 vLLM / 外部 API 跑端到端评测对比（支持单卡动态多 LoRA 角色路由）
python -m eval.run_eval --live --llm-mode ON_PREM --vllm-base-url http://127.0.0.1:8000/v1 --vllm-model qwen25-7b-base --vllm-specialist-model fin-sql-lora
python -m eval.run_eval --live --llm-mode API
```

---

## 系统交互与 Langfuse 全链路可观测实录

以下截图与动图均在本地 **Docker PostgreSQL 16 (`pgvector`) + Redis 7 + Langfuse v2 + FastAPI SSE** 真实联调环境下实录（`thread_id: fin-57a96e443971`）：

### 端到端演示动图（SSE 实时轨迹 → HITL 退回补查 → 签批归档 → Langfuse 瀑布流）

![FinSight Multi-Agent Demo Walkthrough](docs/media/finsight_demo_walkthrough.gif)

### 关键节点高清截图

1. **多源并发取数与 HITL 审批挂起（`AsyncPostgresSaver` 持久化断点 + 12 条多源溯源）**
   ![SSE and HITL Interrupt Pause](docs/media/01_sse_hitl_pause.png)

2. **人工退回补充（`Revise` 补查母公司口径）→ 签批归档（`Approve` 输出带引用报告，`spans=22`）**
   ![HITL Revise and Approved Final Report](docs/media/02_hitl_revise_approved.png)

3. **Langfuse v2 全链路 Waterfall Trace 与 `hitl_approval` 评分闭环（20 个节点 Span + `ON_PREM`/`postgres` 标签）**
   ![Langfuse v2 Trace Waterfall and HITL Scores](docs/media/03_langfuse_trace_waterfall.png)

---

## RTX 4090 (24GB) 单卡私有化实测报告

以下数据均在 **单张 NVIDIA GeForce RTX 4090 (24GB)** 上真实测得（原始 JSON 完整保留在 `eval/results/`）：
- **严格防泄露切分**：SFT 训练集仅使用 20 家 `train_pool` 企业与 `2022–2024` 历史财报（235 train / 26 val，含 11.5% 通用保活指令，全部 SQL 经只读沙箱实跑过滤，0 实体重叠）；冻结盲测集使用 10 家完全未见 `blind_test_pool` 企业与 `2025` 报告期。
- **QLoRA 训练实测**（`eval/results/qlora_train_summary.json`）：`Qwen2.5-7B-Instruct` 4-bit NF4 + LoRA (`r=16, alpha=32`，可训练参数 `0.5273%`)，4 Epoch 总耗时 `626.4s`（含 BF16 合并），训练峰值显存仅 **`12,745 MiB`**，`train_loss = 0.0820`、`eval_loss = 0.0003`。

### 1. 组件级盲测与推理延迟对比（10 家未见公司 × 2025）

| 指标 | 未微调基座 (`qwen25-7b-base`) | QLoRA 微调 (`fin-qwen25-7b-qlora`) | 变化幅度 |
| :--- | :---: | :---: | :---: |
| **SQL 首次语法与 AST 安全合规率 (Pass@1)** | 65.0% | **95.0%** | **+30.0 pp** |
| **SQL 首次执行准确率 (EX Pass@1)** | 0.0% | **65.0%** | **+65.0 pp** |
| **SQL 含自修复执行准确率 (EX Pass@3)** | 40.0% | **70.0%** | **+30.0 pp** |
| **组件盲测首字延迟 (`TTFT P50`)** | 113.14 ms | **60.04 ms** | **-46.9%** |
| **组件盲测尾部耗时 (`P95`)** | 4599.09 ms | **1825.07 ms** | **-60.3%** |
| **vLLM 压测端到端中位耗时 (`bench_vllm P50`)** | 1461.36 ms (`TTFT 56.78 ms`) | **791.85 ms (`TTFT 54.18 ms`)** | **-45.8%** |

### 2. 端到端 50 条 Multi-Agent 盲测与“单卡动态多 LoRA 角色路由”优化

| 指标（100% `ON_PREM` 数据不出域，单卡 RTX 4090） | 基座直推 (`base`) | 全节点 QLoRA 合并 (`merged`) | **单卡动态多 LoRA 角色路由 (`base + fin-sql-lora`)** |
| :--- | :---: | :---: | :---: |
| **路由准确率 / 合规红队拦截率** | 100.0% / 100.0% | 100.0% / 100.0% | **100.0% / 100.0%** |
| **最终报告数字零幻觉率 (`numeric_groundedness`)** | 100.0% | 100.0% | **100.0%** |
| **工具选择 F1 (`tool_selection_f1_avg`)** | 76.98% | 80.64% | **79.93% (+2.95 pp)** |
| **确定性 Decimal 指标匹配 (`decimal_nem_accuracy`)** | 0.0% | **47.5%** | **22.5% (+22.5 pp)** |
| **SQL 触发自修复次数 (`sql_repaired_count`)** | 9 次 | 10 次 | **1 次 (-88.9%)** |
| **HITL 正常通过率 / Critic `Fail-Closed` 拦截数** | 70.0% (9 次) | 36.7% (19 次，长文本分布偏移) | **70.0% (9 次，彻底消除偏移)** |
| **端到端尾部延迟 (`P95`) / 总 Prompt Tokens** | 59.10 s / 362,977 | 67.22 s / 406,488 | **46.16 s (-21.9%) / 273,198 (-24.7%)** |
| **单卡推理显存占用 (`RTX 4090 24564 MiB`)** | 21,502 MiB | 21,502 MiB | **22,092 MiB（仅 +590 MiB）** |

> **关键工程发现**：将短 SQL/路由定向微调后的合并模型直接用于长文本 `Synthesizer/Critic` 会引入轻度任务偏移（`Fail-Closed` 拦截由 9 次升至 19 次）；通过 `vLLM --enable-lora` 在**单卡零新增算力**下实现角色路由（`Router/SQL` 走 `fin-sql-lora`，`Planner/Synthesizer/Critic` 复用基座），兼顾了 SQL 稳定度、长文本生成质量与最低 P95 延迟。

---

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
