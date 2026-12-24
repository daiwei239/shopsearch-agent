# 系统架构、接口规范与 3 账号 Colab Pro 协作方案

## 一、总体架构（执行与训练解耦）

参考 `OpenPipe/ART` 与 `microsoft/agent-lightning` 的核心理念：**业务沙盒 & 工具循环** 与 **RL 训练引擎** 完全解耦。

```mermaid
flowchart LR
    U["Task Pool (train/eval JSONL)"] --> AG["Agent Policy (Baseline / SFT / GRPO)"]
    AG -->|"Tool Call JSON"| TK["SandboxToolkit (6 tools)"]
    TK -->|"SQL + BM25 + Checkout"| DB["SQLite Sandbox (products/notes/coupons/users)"]
    DB -->|"Observation"| TK
    TK -->|"Trace + retrieved_ids"| AG
    AG -->|"AgentRecommendation"| VF["RLVR Verifier (verifier.py)"]
    DB --> VF
    VF -->|"passed (pass^k) + scalar reward + badcase_tags"| LOG["Eval Reports & GRPO Trainer"]
    LOG -->|"OpenPipe/ART + Unsloth"| AG
```

---

## 二、6 大业务工具规范（`SandboxToolkit`）

| 工具名 | 核心参数 | 返回内容 | 对应的搜推/业务能力 |
| :--- | :--- | :--- | :--- |
| `search_products` | `query, category, max_price, min_rating, required_tags, in_stock_only, limit` | 符合过滤条件的候选商品列表 | 多条件结构化召回 |
| `get_product_detail` | `product_id` | 完整规格、标签、库存与描述（**不含隐藏雷点**） | 商品详情页查询 |
| `search_notes` | `query, product_id, sentiment, limit` | 中文 BM25 排序的种草/避坑笔记列表 | 非结构化社区口碑检索 |
| `get_user_profile` | `user_id` | `preferences` / `avoids` / `budget_tier` / 历史摘要 | 用户长期记忆读取 |
| `list_coupons` | `category` | 适用券列表、满减门槛与叠加规则 | 促销活动召回 |
| `calc_checkout` | `product_ids, coupon_ids` | 原价、优惠、实付价与告警信息 | 确定性交易精算引擎 |

> **关键设计**：`is_pitfall` 和 `pitfall_reason` 仅存在 DB 内部供 Verifier 使用，**绝不通过 `search_products` 或 `get_product_detail` 泄露给 Agent**。Agent 必须通过 `search_notes` 发现避坑信息。

---

## 三、Verifier 评分与 Badcase 分类体系

### 1. 严格通过条件（用于 `pass^1` / `pass^k`）
所有硬约束必须同时满足：`passed = True` 且无严重违规标签：
- 推荐商品数量满足 `[min_items, max_items]`，全部存在、不重复、有库存且覆盖要求品类；
- 经 `calc_checkout` 重算的实付价 `<= max_budget`，优惠券合法，且模型报告价格误差 `<= ¥1.0`；
- 满足全部 `required_tags`，未触发 `forbidden_tags`（含 `require_user_profile=True` 时的用户 `avoids`）；
- `avoid_pitfalls=True` 时未选任何 `is_pitfall=1` 商品；
- `require_note_citations=True` 时至少有 1 条真实存在且（如提供了检索日志）实际检索过的关联笔记引用。

### 2. 标准 Badcase 标签
- 真实性与状态：`HALLUCINATED_PRODUCT`、`OUT_OF_STOCK`、`HALLUCINATED_CITATION`
- 预算与交易：`OVER_BUDGET`、`INVALID_COUPON`、`PRICE_MISMATCH`
- 约束与画像：`MISSING_REQUIRED_TAG`、`VIOLATED_FORBIDDEN_TAG`、`MISSED_USER_PROFILE`
- 避坑与证据：`PICKED_PITFALL_ITEM`、`MISSING_CITATIONS`
- 效率与工程：`EXCESSIVE_TOOL_CALLS`、`TOOL_ERROR`

### 3. `pass^k` 一致性指标
对齐 `tau-bench` / `tau2-bench` 无偏估计公式，衡量多次采样**每次都稳过**的能力：
$$\text{pass}^k = \frac{1}{N}\sum_{i=1}^{N} \frac{\binom{c_i}{k}}{\binom{n_i}{k}}$$
其中 $n_i$ 为任务 $i$ 的采样次数，$c_i$ 为通过次数。

---

## 四、3 个 Google AI Pro（Colab Pro）账号并行策略

把 **代码仓库** 托管在私有/公开 GitHub（本地只开发纯 Python 模块），把 **权重、轨迹 JSONL 与评测日志** 存放在各自挂载的 Google Drive（或 HuggingFace 私有仓库）：

| 账号 | 建议 GPU | 分工定位 | 主要产出 |
| :--- | :---: | :--- | :--- |
| **Account 1** | L4 / T4 | 评测与轨迹 Rollout 主力 | `v0/v1` 基准评测、SFT/RFT 过滤轨迹生产、`eval.jsonl` 多次采样算 `pass^3` |
| **Account 2** | L4 / A100 | 主线训练账号 | `v2` SFT/RFT 冷启动 → `v3` 多轮在线 GRPO（主配方） |
| **Account 3** | L4 / A100 | 消融实验账号 | 对比不同 Reward 权重（无效率惩罚 vs 有惩罚、无引用核验 vs 有核验、3B vs 4B） |

> **防断连建议**：每次训练每 `25~50` steps 自动将 LoRA Adapter 和 `metrics.jsonl` 写入 `/content/drive/MyDrive/shopsearch_agent/runs/<run_name>/`，确保单次 Colab 会话断开也不会丢失进度。
