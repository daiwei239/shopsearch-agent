# AGENTS.md — ShopSearch-Agent 项目上下文与协作规范

> 本文件用于云端 **Antigravity Remote Agents** 或任意新会话启动时自动继承项目背景、当前进度与工程约束。

---

## 1. 项目定位

- **项目名称**：`ShopSearch-Agent`（《基于多轮强化学习 GRPO 的消费决策多跳搜索与规划 Agent》）
- **目标岗位**：面向 **阿里 / 字节 / 京东 / 百度 / 小红书** 的 **业务 Agent 算法岗**（覆盖搜推意图理解与混合召回、电商导购与硬约束规划、Agentic RL 后训练与线上 ROI 成本优化）。
- **开源借鉴底座**：
  - RL 训练引擎：`OpenPipe/ART`（参考 `ART•E` 多轮 SQLite 检索 + GRPO 范式）+ `Unsloth / vLLM`
  - 沙盒与评测设计：`ShoppingBench` / `TravelPlanner` / `tau2-bench`（硬约束程序校验 + `pass^k` 稳定性）
  - 理念对照：`Search-R1`（Observation Token Masking）、`microsoft/agent-lightning`（执行与训练解耦）

---

## 2. 算力资源与云端协作方式

- 用户拥有 **3 个 Google AI Pro（Colab Pro）账号**（T4 / L4 / A100）。
- **代码与算力解耦**：所有核心逻辑保持为本仓库内的干净 Python 模块；Colab 仅运行薄启动 Notebook（`notebooks/*.ipynb`），挂载 Google Drive 持久化 Checkpoint、轨迹和评测日志。
- **3 账号并行分工**（详见 `docs/01_architecture_and_roadmap.md`）：
  - Account 1：Rollout 轨迹采集 & `eval.jsonl` 多次采样（`pass^3`）
  - Account 2：`v2` SFT/RFT 冷启动 → `v3` 多轮在线 GRPO 主线训练
  - Account 3：Reward Shaping 与超参消融实验

---

## 3. 当前进度（交接快照）

- **Step 0（RL 精简底座与 Colab 模板）**：已完成文档与启动模板
  - `docs/00_rl_core_for_agents.md`
  - `docs/01_architecture_and_roadmap.md`
  - `notebooks/00_colab_art_smoke_test.ipynb`
- **Step 1（离线 SQLite 沙盒 + 确定性 RLVR Verifier）**：**已完成并通过验证**
  - `src/shopsearch_agent/sandbox/`：`schema.py`（SQLite + 中文 unigram/bigram 分词）、`seed_data.py`（4 品类 72 商品、20 避坑雷品、4 缺货陷阱、12 优惠券、216 社区笔记、14 用户画像）、`tools.py`（6 大业务工具、中文 BM25、结算精算引擎、OpenAI Function Calling Schema、Trace 记录）
  - `src/shopsearch_agent/eval/`：`tasks.py`（easy/medium/hard 三层 100% 可解任务生成）、`verifier.py`（多维硬约束校验、塑形 Reward `[-1.5, 1.0]`、Badcase 标签归因、无偏 `pass^k`）
  - `scripts/init_sandbox.py`、`scripts/demo_oracle_eval.py`、`tests/test_sandbox_and_verifier.py`
  - **已验证指标**：`unittest` **7/7 通过**；`eval.jsonl`（80 题）上 **Oracle `pass^1 = 100.0%`（Reward `1.0000`）** vs **Naive `pass^1 = 22.5%`（Reward `0.3575`）**。
- **Step 2（多轮 Agent Harness + 护栏消融 + 基线评测与轨迹采集）**：**代码已完成并完成 16K vLLM 实测（详见 `docs/02_experiment_and_debug_log.md`）**
  - `src/shopsearch_agent/agent/`：`prompts.py`（`v0` 朴素基线与 `v1` 多步核查 Prompt）、`parser.py`（`<think>` 剥离、Hermes `<tool_call>` XML 兜底、多策略 JSON 解析）、`guardrails.py`（纯可观测提交前护栏：JSON 格式/非空商品/画像核查/社区笔记避坑/结算价一致性，严禁读取隐藏 `constraints` 或 `is_pitfall`）、`client.py`（零依赖 OpenAI 兼容 HTTP 客户端 + 重试）、`runner.py`（多轮 ReAct/Function Calling 循环、JSON 安全截断、护栏自修复重试、`max_turns` 兜底）
  - `src/shopsearch_agent/eval/report.py`（轨迹 JSONL 读写、`pass^k` / 分难度 / 工具覆盖率 / 护栏干预率 / Badcase 归因报告渲染、`export_rft_trajectories` RFT 过滤导出）
  - `scripts/run_eval.py`（批量评测 CLI，支持 `--workers`、`--resume`、`--disable-thinking`、`--guardrails`、`--max-guardrail-retries`、`--max-tool-output-chars`、`--export-rft`）与 `scripts/compare_runs.py`（多轮 `summary.json` 横向 Markdown 消融对比表）
  - `notebooks/01_colab_v0_baseline_eval.ipynb`（Colab Pro 一键拉仓库 + 启动 `Qwen2.5-3B-Instruct` / `Qwen3-4B` vLLM + 冒烟 / `v0` / `v1_prompt` `pass^3` / `v1_harness` 护栏消融 + 对比表渲染）
  - `tests/test_agent_runner_and_report.py`（离线 Mock 单元测试：解析、多跳、XML 兜底、`max_turns`、护栏自修复与重试上限、JSON 安全截断、报告与 `compare_runs.py`）
  - **已实测 16K 指标（80 题 `eval.jsonl`，`Qwen2.5-3B-Instruct`）**：`v0_baseline` **`pass^1 = 31.2%`**（Reward `0.3361`，`9816.5` tok） / `v1_prompt` `20.0%`（Reward `0.2580`，解析率跌至 `71.2%`） / `v1_harness` `27.5%`（Reward `0.3320`，`23589.7` tok，护栏干预 `1.73`）。
- **Step 3（`v2_sft` 多跳冷启动 + `v3_grpo` 多轮在线 GRPO + 云端结果回传）**：**`v2_sft` 已修复并完成 16K 正式实测（`48.8%` / `50.0%`），下一步运行 `v3_grpo` 在线强化学习**
  - `src/shopsearch_agent/train/`：`sft_data.py`（严格仅用 `train.jsonl` 生成 100% Verifier 校验、含避坑淘汰示范的多跳专家轨迹 + 防泄露校验）、`masking.py`（Assistant-only Observation Token Masking + **`normalize_messages_for_hf_template()` 与 `assert_no_double_encoded_tool_args()` 防双重转义**）、`grpo_core.py`（纯 Python GRPO 组内相对优势、Schulman k3 KL 目标、课程采样与指标日志）
  - `scripts/`：`build_sft_dataset.py`、`train_sft.py`（BF16 LoRA SFT，懒加载 GPU 依赖 + 训练前模板断言与首条 `<tool_call>` 预览）、`train_grpo.py`（进程内 `LocalHFChatClient` 已同步参数归一化 + 冻结 `ref` LoRA 副本零额外底座显存 + 在线多轮 GRPO）、`publish_results.py`（仅回传轻量 `summary.json`/`report.md`/`grpo_metrics.jsonl` 回仓库 `results/` 并可选 `git push`）
  - `notebooks/02_colab_v2_sft_coldstart.ipynb`（已完成，提交 `1d66984`）& `notebooks/03_colab_v3_grpo_rl.ipynb`（待运行；所有代码 cell 首行均含中文 `# [Step X]` 标题注释）
  - `tests/test_train_step3.py`（离线单元测试：专家 SFT 防泄露、Observation Masking、**HF 模板防双重转义回归测试**、GRPO 数学与轻量同步白名单，全量 **23/23 通过**）
  - **已实测 `v2_sft` 指标（详见 `docs/02_experiment_and_debug_log.md`）**：L4 BF16 LoRA 实测 Observation Masking 仅 **`8.2%`** assistant tokens（`74,867 / 910,877`）参与梯度，`val_loss=0.0166`（耗时 `36.5 min`）；80 题 `eval.jsonl` 上 **`v2_sft` 达 `pass^1 = 48.8%`**（Reward **`0.7254`**、解析率 **`100.0%`**、`5.50` 调用、`16538.8` tok、`PICKED_PITFALL_ITEM: 37→4`，主瓶颈 **`OVER_BUDGET (30)`**），**`v2_sft_harness` 达 `pass^1 = 50.0%`**（Reward `0.7188`、`PICKED_PITFALL_ITEM: 0`，副作用 `TOOL_ERROR: 12→32`、`25593.8` tok）。
- **Step 4（Contextual Bandit 动态路由 + 帕累托前沿）**：**代码已完成并全量单测通过，已接入 `03_colab_v3_grpo_rl.ipynb` `[Step 7]`**
  - `src/shopsearch_agent/routing/`：`features.py`（8 维纯 query 文本可观测特征提取，严禁读隐藏字段）、`bandit.py`（零依赖纯 Python `LinUCBRouter`、多策略轨迹对齐、在线 prequential / 分层 K-Fold CV / 规则路由 / Oracle 对比、帕累托前沿、Markdown 与离线 SVG HTML 报告）
  - `scripts/run_bandit_router.py`（一键产出 `pareto_summary.json`、`pareto_report.md`、`pareto_chart.html`、`bandit_router.json`）
  - `tests/test_bandit_router.py`（特征边界、LinUCB 收敛与 JSON 往返、帕累托过滤、端到端 CLI 测试）
- **下一步**：
  - 将本次 Step 3 细节打磨 + Step 4 代码提交并 `git push` 后，在 Colab Pro 打开并运行 `notebooks/03_colab_v3_grpo_rl.ipynb`（从 Drive 的 `v2_sft_qwen25_3b` 出发，推荐优先用 A100 或 L4 跑 `30` steps 在线 GRPO），跑完 `[Step 7]` 会自动产出 `v4_bandit_pareto` 帕累托报告；
  - 将 `03_colab_v3_grpo_rl.ipynb` 执行结果（或 `results/` 轻量文件）回传分析并归档。

---

## 4. 工程规则与防踩坑

1. **零外部依赖原则（Step 1）**：`src/shopsearch_agent/sandbox/` 与 `eval/` 核心模块仅使用 Python 标准库；新增训练/API 依赖分别记录在 `requirements-local.txt` 与 `requirements-colab.txt`。
2. **UTF-8 编码**：读写 JSON/JSONL/Markdown/`.ipynb` 时一律显式指定 `encoding="utf-8"`。
3. **防信息泄露红线**：`search_products` 和 `get_product_detail` **绝不能** 返回 `is_pitfall` 或 `pitfall_reason`（只能通过 `search_notes` 发现）。
4. **防 Reward Hacking**：修改 `verifier.py` 后必须同步检查反例测试，保留 `retrieved_note_ids` 核验与服务端独立重算 `evaluate_checkout`。
5. **生成数据不入库**：`data/sandbox.db` 与 `data/tasks/*.jsonl` 已加入 `.gitignore`，通过脚本确定性重建。
6. **教学沟通习惯**：用户同时在通过这个仓库学习 Agent 算法设计；讲解改动时尽量按 **“设计动机 → 核心代码 → 面试怎么讲”** 组织，避免冗长逐行念代码。
7. **Notebook 代码 Cell 首行标题**：所有 `.ipynb` 的代码 cell 第一行必须写清晰的中文 `# [Step X] ...` 标题注释，方便在编辑器中直接一眼看清每个 cell 的作用。
8. **HF `apply_chat_template` 参数归一化红线**：凡调用 `tokenizer.apply_chat_template(...)` 渲染包含 `tool_calls` 的消息时，**必须**先通过 `normalize_messages_for_hf_template()` 将 OpenAI 风格 JSON 字符串 `arguments` 转为 `dict`（防止 Qwen2.5 Jinja `| tojson` 双重转义）；SFT 训练前必须保留 `assert_no_double_encoded_tool_args()` fail-fast 断言。

---

## 5. 常用验证命令

```bash
# 运行单元测试
python -m unittest discover -s tests -v

# 重建离线沙盒与 train/eval 任务集 (240 / 80)
python scripts/init_sandbox.py

# 验证 Oracle vs Naive 评测区分度
python scripts/demo_oracle_eval.py

# 查看批量评测与消融对比 CLI 参数（Step 2）
python scripts/run_eval.py --help
python scripts/compare_runs.py --help

# 查看 Step 3 SFT / GRPO / 云端回传 CLI 参数
python scripts/build_sft_dataset.py --help
python scripts/train_sft.py --help
python scripts/train_grpo.py --help
python scripts/publish_results.py --help
# 查看 Step 4 Contextual Bandit 路由与帕累托前沿 CLI
python scripts/run_bandit_router.py --help
```
