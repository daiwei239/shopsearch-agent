# ShopSearch-Agent：基于多轮强化学习（GRPO）的消费决策多跳搜索与规划 Agent

本项目是面向 **阿里 / 字节 / 京东 / 百度 / 小红书** 等大厂**业务 Agent 算法岗**（搜推、电商导购、智能搜索、Agentic RL 方向）的端到端实战仓库。

核心定位：**不空刷传统 RL 玩具环境，围绕一个“贴近真实业务、可验证（RLVR）、可跑通多轮 GRPO、能产出完整消融曲线”的主项目，把强化学习理论、Agent 工程算法、评测归因与线上 ROI 全部串起来。**

---

## 一、项目解决什么真实业务问题？

模拟 **「电商导购 + 社区种草避坑 + 优惠券精算 + 个性化画像」** 复合消费决策场景：

- **单跳搜商品会踩雷**：部分商品结构化字段（价格、评分、标签）看起来很好，但**真正的避坑信息/缺陷仅出现在社区笔记中**；
- **隐藏用户偏好需要查画像**：高难度请求只说“按我平时习惯/避开我踩雷的成分”，必须先调用 `get_user_profile`；
- **多商品预算需要精算满减**：必须调用 `list_coupons` + `calc_checkout` 遵守品类券/全品类券门槛和叠加规则；
- **防幻觉引用核验**：所有推荐结论必须引用**真实检索到的**社区笔记 ID，禁止编造商品或笔记。

---

## 二、目录结构

```text
强化学习/
├── README.md                              # 总路线图与实验记录总表
├── pyproject.toml                         # 包配置与 pytest 设置
├── requirements-local.txt                 # 本地可选依赖（Step 1 纯标准库可运行）
├── requirements-colab.txt                 # Colab Pro GPU 训练依赖说明
├── docs/
│   ├── 00_rl_core_for_agents.md           # Step 0：业务 Agent 视角精简 RL 底座笔记
│   ├── 01_architecture_and_roadmap.md     # 架构图、工具规范、Verifier 设计与 3 账号 Colab 策略
│   └── 02_experiment_and_debug_log.md     # 实测消融结果与排障复盘日志（含 Qwen2.5 双重转义 Case #001）
├── notebooks/
│   ├── 00_colab_art_smoke_test.ipynb      # Step 0：Colab Pro 冒烟测试 & OpenPipe/ART 适配模板
│   ├── 01_colab_v0_baseline_eval.ipynb    # Step 2：Colab Pro vLLM 基线评测、护栏消融与轨迹采集
│   ├── 02_colab_v2_sft_coldstart.ipynb    # Step 3-A：v2_sft 多跳专家轨迹冷启动
│   ├── 03_colab_v3_grpo_rl.ipynb          # Step 3-B：v3_grpo 多轮在线 GRPO + pass^3
│   ├── 04_colab_v25_v35_route_a_upgrade.ipynb # Route A：负例回溯对照实验
│   ├── 05_colab_cot_and_7b_scaling.ipynb  # Clean CoT + 3B→7B Scaling + 7B GRPO + 3B↔7B 路由
│   └── 06_colab_grpo2_dapo_7b.ipynb       # GRPO 2.0：DAPO + 连续预算 Shaping + 600 题专训集
├── src/shopsearch_agent/
│   ├── sandbox/
│   │   ├── schema.py                      # SQLite 表结构 + 中文 unigram/bigram 分词
│   │   ├── seed_data.py                   # 72 款商品 / 避坑雷品 / 优惠券 / 200+ 社区笔记 / 用户画像
│   │   └── tools.py                       # 6 大业务工具 + 中文 BM25 + 结算引擎 + OpenAI Schema
│   ├── agent/
│   │   ├── prompts.py                     # v0 朴素基线 / v1 多步核查 Prompt
│   │   ├── parser.py                      # <think> 剥离、Hermes <tool_call> 与鲁棒 JSON 解析
│   │   ├── guardrails.py                  # 纯可观测提交前护栏（格式/画像/避坑笔记/结算核验）
│   │   ├── client.py                      # 零依赖 OpenAI 兼容 HTTP 客户端（vLLM / 外部 API）
│   │   └── runner.py                      # 多轮 ReAct/FC 循环、并行 Rollout、安全截断与轨迹录制
│   ├── eval/
│   │   ├── tasks.py                       # Easy/Medium/Hard 生成器 + 防泄露 GRPO 大训练集生成
│   │   ├── verifier.py                    # 确定性 RLVR Verifier + 连续预算 Shaping + pass^k + 归因
│   │   └── report.py                      # 轨迹 JSONL 读写、汇总报告渲染与 RFT 过滤导出
│   ├── train/
│   │   ├── sft_data.py                    # 严格 train-only 多跳专家轨迹 / Clean CoT SFT 构建
│   │   ├── masking.py                     # Assistant-only Masking + HF 模板防双重转义归一化
│   │   └── grpo_core.py                   # GRPO/DAPO 目标、Dr.GRPO 优势与 AdaptiveHardTaskSampler
│   └── routing/
│       ├── features.py                    # 纯 query 可观测复杂度特征提取（严禁读隐藏字段）
│       └── bandit.py                      # 零依赖 LinUCB 动态路由器 + 帕累托前沿与 HTML/MD 报告
├── scripts/
│   ├── init_sandbox.py                    # 一键构建 data/sandbox.db 与 train/eval 任务集
│   ├── demo_oracle_eval.py                # Oracle vs 朴素 Baseline 对比验证脚本
│   ├── run_eval.py                        # 批量评测 CLI（支持并发、断点续跑、护栏开关、RFT 导出）
│   ├── compare_runs.py                    # 多轮评测 summary.json 横向消融对比表脚本
│   ├── build_sft_dataset.py               # 构建 SFT 冷启动 / Clean CoT 数据集 CLI
│   ├── build_grpo_tasks.py                # 构建 600 题防泄露 GRPO 专训集 CLI
│   ├── train_sft.py                       # BF16/QLoRA SFT 训练脚本（含模板断言）
│   ├── train_grpo.py                      # Batched 并行多轮 GRPO / DAPO 训练脚本
│   ├── publish_results.py                 # 轻量评测结果同步脚本
│   └── run_bandit_router.py               # Step 4 Contextual Bandit 路由与帕累托报告 CLI
├── tests/
│   ├── test_sandbox_and_verifier.py       # 沙盒、BM25、结算数学、任务可解性与 Verifier 单元测试
│   ├── test_agent_runner_and_report.py    # Harness 解析、护栏自修复、截断、报告与对比脚本单元测试
│   ├── test_train_step3.py                # SFT 防泄露、Masking、防双重转义、GRPO 数学单测
│   └── test_bandit_router.py              # Step 4 特征提取、LinUCB 收敛与帕累托前沿单测
└── data/                                  # 运行 init_sandbox.py 后本地生成（已 gitignore）
```

---

## 三、五步推进路线图

| 阶段 | 状态 | 核心目标 | 关键产出 |
| :--- | :---: | :--- | :--- |
| **Step 0** RL 底座 + Colab 链路 | 进行中 | 吃透 MDP/POMDP → PG → PPO → GRPO + Observation Masking；打通 Colab Pro + Drive 持久化 | `docs/00_rl_core_for_agents.md`、`notebooks/00_colab_art_smoke_test.ipynb` |
| **Step 1** 离线沙盒 + Eval-First | **已完成** | 搭建毫秒级 SQLite 电商/笔记双库沙盒、6 工具、320 道保证可解任务与确定性 Verifier | `src/shopsearch_agent/`、`scripts/`、`tests/` |
| **Step 2** 轻量 Agent Harness + 评测闭环 | **已完成（已实测）** | 自研零依赖多轮 Harness、可观测护栏、Badcase 报告、多版本消融对比表与 RFT 轨迹导出 | `src/shopsearch_agent/agent/`、`eval/report.py`、`scripts/run_eval.py`、`scripts/compare_runs.py`、`notebooks/01_colab_v0_baseline_eval.ipynb` |
| **Step 3** 数据飞轮 + 多轮 GRPO | **已完成（已实测）** | `v2_sft` 达 `48.8%`/`50.0%`；`v3_grpo` 将 `hard` 拉升 **`+14.3pp`**（`21.4%→35.7%`），补齐 `pass^3=21.2%` | `notebooks/02_colab_v2_sft_coldstart.ipynb`、`notebooks/03_colab_v3_grpo_rl.ipynb` |
| **Step 4** Bandit 动态路由 | **已完成（已实测）** | 3B 路由 **`53.8%`**；3B↔7B 跨尺寸路由 **`65.0%`**（均衡档 `63.7%` 且延迟 `-9.6%`） | `src/shopsearch_agent/routing/`、`scripts/run_bandit_router.py`、`tests/test_bandit_router.py` |
| **Step 5** Clean CoT & 7B Scaling | **已完成（已实测）** | 修复负例 SFT 污染；7B SFT 达 **`60.0%`**，7B GRPO 将 `pass^3` 拉升 **`+15.0pp` 至 `51.2%`** | `notebooks/04`–`05` |
| **Step 6** GRPO 2.0 (DAPO) 冲刺 | **已完成（已实测）** | **`v36_dapo_7b` 达 `88.8%` / `pass^3 83.8%` / `hard 89.3%`**，`OVER_BUDGET 29→9`，Tokens `-8.7%`、延迟 `-16.3%` | `scripts/build_grpo_tasks.py`、`notebooks/06_colab_grpo2_dapo_7b.ipynb` |

---

## 四、快速开始（Windows PowerShell）

Step 1 核心代码仅依赖 **Python 标准库**，无需额外安装即可直接运行：

```powershell
# 1. 运行单元测试
python -m unittest discover -s tests -v

# 2. 生成离线沙盒数据库与 train/eval 任务集 (240 训练 / 80 评测)
python scripts/init_sandbox.py

# 3. 对比 Oracle 最优解 vs 朴素 Baseline（验证多跳与避坑区分度）
python scripts/demo_oracle_eval.py

# 4. 查看批量评测与多轮消融对比 CLI（Step 2）
python scripts/run_eval.py --help
python scripts/compare_runs.py --help
```

---

## 五、实验记录总表（持续回填，详见 `docs/02_experiment_and_debug_log.md`）

| 版本 | 方案说明 | 模型 | `pass^1` | `pass^3` | Avg Reward | Avg Tool Calls | Avg Tokens / 题 | 主要 Badcase |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `v0_baseline` | Base ReAct / FC Baseline (`--prompt-version v0`) | `Qwen2.5-3B-Instruct` | 31.2% | — | 0.3361 | 4.53 | 9816.5 | `PICKED_PITFALL_ITEM` (37) |
| `v1_prompt` | 多步核查 Prompt (`--prompt-version v1`) | `Qwen2.5-3B-Instruct` | 20.0% | — | 0.2580 | 4.83 | 10006.5 | `PICKED_PITFALL_ITEM` (27) |
| `v1_harness` | + 可观测提交前护栏 (`--prompt-version v1 --guardrails`) | `Qwen2.5-3B-Instruct` | 27.5% | — | 0.3320 | 7.08 | 23589.7 | `EXCESSIVE_TOOL_CALLS` (26) |
| `v2_sft` | 多跳专家轨迹 LoRA SFT 冷启动（`100%` 解析，`PICKED_PITFALL_ITEM: 37→4`） | `Qwen2.5-3B-Instruct` | **48.8%** | — | **0.7254** | 5.50 | 16538.8 | `OVER_BUDGET` (30) |
| `v2_sft_harness` | `v2_sft` + 可观测提交前护栏（`PICKED_PITFALL_ITEM: 0`） | `Qwen2.5-3B-Instruct` | **50.0%** | — | 0.7188 | 6.42 | 25593.8 | `TOOL_ERROR` (32) |
| `v3_grpo` | 多轮在线 GRPO（A100 并行 rollout，`hard: 21.4%→35.7%`） | `Qwen2.5-3B-Instruct` | 47.5% | — | 0.7245 | 5.44 | 16429.5 | `OVER_BUDGET` (31) |
| `v3_grpo_pass3` | `v3_grpo` 稳定性评测（`temp=0.6`, 240 条） | `Qwen2.5-3B-Instruct` | 42.1% | **21.2%** | 0.7014 | 5.42 | 16354.5 | `OVER_BUDGET` (94/240) |
| **`v4_bandit`** | **3B Contextual Router `contextual_cv(λ=0.10)`（帕累托最优）** | **混合路由 (`v0/v2/v3`)** | **53.8%** | — | **0.7379** | 5.46 | **16520.0** | — |
| `v0_baseline_a100` | Base ReAct / FC Baseline（A100 同卡基准） | `Qwen2.5-3B-Instruct` | 27.5% | — | 0.2906 | 4.69 | 10411.6 | `PICKED_PITFALL_ITEM` (39) |
| `v25_sft` | Route A：负例回溯 SFT 对照（`PICKED_PITFALL_ITEM: 0` 但污染贪婪起步） | `Qwen2.5-3B-Instruct` | 41.2% | 23.8% | 0.6951 | 5.69 | 17502.2 | `OVER_BUDGET` (41) |
| `v35_grpo` | Route A：均衡课程 GRPO 30 steps | `Qwen2.5-3B-Instruct` | 41.2% | — | 0.7031 | 5.69 | 17568.0 | `OVER_BUDGET` (44) |
| `v35_grpo_pass3` | `v35_grpo` 稳定性评测（`temp=0.6`, 240 条） | `Qwen2.5-3B-Instruct` | 46.7% | 31.2% | 0.7254 | 5.72 | 17710.4 | `OVER_BUDGET` (111/240) |
| `v2_sft_cot_3b` | Clean CoT SFT（去负例污染 + 2 行预算心算草稿） | `Qwen2.5-3B-Instruct` | 46.2% | — | 0.7060 | 5.12 | 15608.3 | `OVER_BUDGET` (27) |
| `v2_sft_cot_3b_pass3` | `v2_sft_cot_3b` 稳定性评测（`temp=0.6`, 240 条） | `Qwen2.5-3B-Instruct` | 49.2% | 32.5% | 0.7208 | 5.04 | 15313.4 | `OVER_BUDGET` (84/240) |
| `v0_7b` | 7B Base ReAct / FC Baseline (`--prompt-version v0`) | `Qwen2.5-7B-Instruct` | 10.0% | — | 0.3267 | 4.79 | 7640.0 | `PRICE_MISMATCH` (33) |
| **`v2_sft_cot_7b`** | **7B Clean CoT SFT（`100%` 解析，vs 3B `+13.8pp`）** | `Qwen2.5-7B-Instruct` | **60.0%** | — | **0.7802** | 5.58 | 17016.1 | `OVER_BUDGET` (29) |
| `v2_sft_cot_7b_pass3` | `v2_sft_cot_7b` 稳定性评测（`temp=0.6`, 240 条） | `Qwen2.5-7B-Instruct` | 54.6% | 36.2% | 0.7498 | 5.48 | 16820.5 | `OVER_BUDGET` (99/240) |
| `v3_grpo_cot_7b` | 7B Online GRPO 20 steps（`hard: 35.7%→50.0%`, `kl=0.0005`） | `Qwen2.5-7B-Instruct` | 58.8% | — | 0.7762 | 5.59 | 17329.9 | `OVER_BUDGET` (31) |
| **`v3_grpo_cot_7b_pass3`** | **7B GRPO 稳定性评测（`pass^3 +15.0pp`，`pass^2=54.6%`）** | `Qwen2.5-7B-Instruct` | **61.3%** | **51.2%** | **0.7889** | 5.61 | 17554.0 | `OVER_BUDGET` (85/240) |
| **`v5_bandit (λ=0.05)`** | **3B↔7B 跨尺寸 Contextual Router（全场最高）** | **混合路由 (`3B/7B`)** | **65.0%** | — | **0.8079** | 5.54 | 16983.3 | — |
| **`v5_bandit (λ=0.10)`** | **3B↔7B 均衡路由（延迟 `-9.6%`，双口径帕累托最优）** | **混合路由 (`3B/7B`)** | **63.7%** | — | **0.8010** | 5.53 | **16918.7** | — |
| **`v36_dapo_7b`** | **GRPO 2.0：DAPO + 连续预算 Shaping + 600 题防泄露（`hard 89.3%`，Tokens `-8.7%`）** | `Qwen2.5-7B-Instruct` | **88.8%** | — | **0.9271** | 5.38 | **15530.5** | `EXCESSIVE_TOOL_CALLS` (17) |
| **`v36_dapo_7b_pass3`** | **GRPO 2.0 稳定性评测（`temp=0.6`, 240 条，`pass^2=84.6%`）** | `Qwen2.5-7B-Instruct` | **86.2%** | **83.8%** | **0.9135** | 5.35 | 15543.5 | `EXCESSIVE_TOOL_CALLS` (45) |
| `v6_bandit_dapo (λ=0.50)` | 3B↔7B 省本帕累托点（单模 `v36_dapo_7b` 距 Oracle `90.0%` 仅 `1.2pp`） | 混合路由 (`3B/7B`) | 78.8% | — | 0.8419 | 4.89 | **13051.4** | — |
