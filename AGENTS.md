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
- **Step 3（`v2_sft` 多跳冷启动 + `v3_grpo` 多轮在线 GRPO + 云端结果回传）**：**已完成并完成 16K 云端实测验收（提交 `1d66984` & `c0ee6ff`）**
  - `src/shopsearch_agent/train/`：`sft_data.py`（严格仅用 `train.jsonl` 生成 100% Verifier 校验、含避坑淘汰示范的多跳专家轨迹 + 防泄露校验）、`masking.py`（Assistant-only Observation Token Masking + **`normalize_messages_for_hf_template()` 与 `assert_no_double_encoded_tool_args()` 防双重转义**）、`grpo_core.py`（纯 Python GRPO 组内相对优势、Schulman k3 KL 目标、课程采样与指标日志）
  - `scripts/`：`build_sft_dataset.py`、`train_sft.py`（BF16 LoRA SFT，懒加载 GPU 依赖 + 训练前模板断言与首条 `<tool_call>` JSON 预览）、`train_grpo.py`（Batched 左填充并行多轮 Rollout `rollout_bs=16`、>=65GB 才关 `grad_ckpt` 防 40GB A100 OOM、冻结 `ref` LoRA 副本零额外底座显存）、`publish_results.py`（轻量白名单同步 + git 作者兜底）
  - `notebooks/02_colab_v2_sft_coldstart.ipynb`（提交 `1d66984`）& `notebooks/03_colab_v3_grpo_rl.ipynb`（提交 `c0ee6ff`，均已完整跑通）
  - **已实测指标（详见 `docs/02_experiment_and_debug_log.md`）**：
    - `v2_sft`（L4 BF16 LoRA，`8.2%` assistant tok）：**`pass^1 = 48.8%`**（Reward `0.7254`，解析 `100%`，`16538.8` tok，`PICKED_PITFALL_ITEM: 37→4`，`hard: 21.4%`）；`v2_sft_harness`：`50.0%`（Reward `0.7188`，`PICKED_PITFALL_ITEM: 0`，`25593.8` tok，`TOOL_ERROR: 12→32`）。
    - `v3_grpo`（A100-40GB 30 steps，`rollout_bs=16` 提速 **4.1×**、0 OOM）：`pass^1 = 47.5%`（Reward `0.7245`，解析 `100%`，`16429.5` tok，**`hard: 21.4%→35.7%` (+14.3pp)**，`TOOL_ERROR: 12→9`，`PICKED_PITFALL_ITEM: 4→3`）；`v3_grpo_pass3`（240 条 `temp=0.6`）：`pass^1=42.1% / pass^2=27.5% / pass^3=21.2%`。
- **Step 4（Contextual Bandit 动态路由 + 帕累托前沿）**：**已完成并完成 80 题实测验收（提交 `c0ee6ff`）**
  - `src/shopsearch_agent/routing/`：`features.py`（8 维纯 query 文本可观测特征提取，严禁读隐藏字段）、`bandit.py`（零依赖纯 Python `LinUCBRouter`、多策略对齐、在线 prequential / 分层 K-Fold CV / 规则路由 / Oracle、双口径帕累托前沿、Markdown & 离线 SVG HTML 报告）
  - **已实测指标（3B）**：`contextual_cv(λ=0.10)` 自动学出 **`easy` 79%→`v0_baseline` / `medium` 86%→`v2_sft` / `hard` 100%→`v3_grpo` / `v2_sft_harness` 0%**，突破 **`pass^1 = 53.8%` / Reward `0.7379` / `16,520.0` tok**（双口径帕累托最优；`oracle(λ=0.10)=70.0%`）。
- **Route A 负例回溯对照（Notebook 04，提交 `5c30cfa`–`b03dd6b`，A100-80GB）**：**已完成**
  - `v25_sft`（含 `106` 条未 Mask 超预算回溯示范）：`pass^1=41.2%` / `0.6951` / `pass^3=23.8%` / `PICKED_PITFALL_ITEM: 0` / `OVER_BUDGET: 41`；
  - `v35_grpo`（30 steps）：`pass^1=41.2%` / `0.7031` / **`pass^3=31.2%`** (+10.0pp vs `v3_grpo_pass3`)；证伪“无 Mask 负例直接进 SFT 污染贪婪起步动作”。
- **Clean CoT + 3B→7B Scaling + 7B GRPO + 3B↔7B 路由（Notebook 05，提交 `6bdc503` / `4215278`，A100-80GB）**：**已完成**
  - `v2_sft_cot_3b`（`240/240` Clean CoT）：`pass^1=46.2%`（采样 `49.2%`, `pass^3=32.5%`）；
  - `v0_7b`（7B 基座）：`10.0%` / `PRICE_MISMATCH: 33`；
  - `v2_sft_cot_7b`：**`pass^1=60.0%`** / `0.7802` / `pass^3=36.2%` / `OVER_BUDGET: 29`；
  - `v3_grpo_cot_7b`（20 steps，`kl=0.0005`）：`pass^1=58.8%`（**`hard: 35.7%→50.0%`**），采样 **`pass^1=61.3% / pass^2=54.6% / pass^3=51.2%` (+15.0pp)**；
  - **`v5_bandit`（3B↔7B）**：`contextual_cv(λ=0.05)` 达 **`65.0%` / `0.8079`**；`λ=0.10` 达 **`63.7%`（+3.7pp，延迟 `-9.6%`）**，双口径帕累托最优（`oracle=77.5%`）。
- **GRPO 2.0（DAPO + 连续预算 Shaping + 600 题防泄露专训集，Notebook 06，提交 `49357c4` / `54a98b6`，A100-80GB）**：**已完成并完成 80 题实测验收（全量单测 `34/34` 通过）**
  - 复用 `v2_sft_cot_qwen25_7b`，升级 `scripts/build_grpo_tasks.py`（600 题、`signature`/`query` 与 `eval.jsonl` 0 重合）、训练期 `dense_budget_shaping`、DAPO `Clip-Higher [0.20, 0.28]` + `Token-level Loss` + 动态重采样 + `AdaptiveHardTaskSampler`（`50 steps, G=6, temp=0.85, mu=2, lr=1e-5, kl_beta=0.008, max_turns=10`, `13903.4s`, `kl: 0.0002→0.0253`, `0` OOM）。
  - **已实测指标（80 题原标尺）**：
    - `v36_dapo_7b`：**`pass^1 = 88.8%`**（`easy 87.5% / med 89.3% / hard 89.3%`）、Reward **`0.9271`**、解析 **`100.0%`**、`15530.5` tok（`-8.7%`）、`6141.1 ms`（`-16.3%`）、**`OVER_BUDGET: 29→9`**、其余硬错全 `0`（Top: `EXCESSIVE_TOOL_CALLS: 17`）；
    - `v36_dapo_7b_pass3`（240 条 `temp=0.6`）：**`pass^1=86.2% / pass^2=84.6% / pass^3=83.8%`**（vs `v2_sft_cot_7b_pass3 +47.6pp`）、Reward **`0.9135`**；
    - `v6_bandit_dapo`：`static:v36_dapo_7b` 双口径帕累托最优，距 5-arm `oracle(λ=0.10)=90.0%` 仅 `1.2pp`；`contextual_cv(λ=0.50)` 省本点 `78.8% / 13051.4 tok`。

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
python scripts/build_grpo_tasks.py --help
python scripts/train_sft.py --help
python scripts/train_grpo.py --help
python scripts/publish_results.py --help
# 查看 Step 4 Contextual Bandit 路由与帕累托前沿 CLI
python scripts/run_bandit_router.py --help
```
