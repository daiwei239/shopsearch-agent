# 实验记录与排障复盘日志

> 记录 `ShopSearch-Agent` 在 Colab Pro 上的实测指标、典型工程 Bug 定位链路与修复验证，便于版本回溯与算法岗面试复盘。

---

## 一、Step 2（16K vLLM）基线与护栏消融实测记录

评测环境：`Qwen/Qwen2.5-3B-Instruct` + vLLM 16K 上下文 + `data/tasks/eval.jsonl`（80 题）。

| 策略 | 模型 | Prompt | `pass^1` | `pass^3` | Avg Reward | 解析率 | 平均工具调用 | 护栏干预 | 平均 Tokens | Top Badcase |
| :--- | :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `v0_baseline` | `Qwen/Qwen2.5-3B-Instruct` | `v0` | 31.2% | — | 0.3361 | 91.2% | 4.53 | 0.00 | 9816.5 | `PICKED_PITFALL_ITEM` (37) |
| `v1_prompt` | `Qwen/Qwen2.5-3B-Instruct` | `v1` | 20.0% | — | 0.2580 | 71.2% | 4.83 | 0.00 | 10006.5 | `PICKED_PITFALL_ITEM` (27) |
| `v1_harness` | `Qwen/Qwen2.5-3B-Instruct` | `v1` | 27.5% | — | 0.3320 | 85.0% | 7.08 | 1.73 | 23589.7 | `EXCESSIVE_TOOL_CALLS` (26) |

**核心观察**：
- 3B 底座模型在 Zero-shot 下难以稳定遵循复杂多步 `v1` Prompt，格式解析率从 `91.2%` 掉到 `71.2%`，导致 `pass^1` 反而下降到 `20.0%`。
- 开启可观测提交前护栏（`v1_harness`）后，解析率拉回 `85.0%`、`pass^1` 恢复到 `27.5%`，但平均 Token 飙升至 `23589.7`（约 `v0` 的 **2.4 倍**），且仍落后于 `v0_baseline`。
- 这直接说明单靠 Prompt + 护栏不足以让 3B 模型学会稳健的多跳核查与避坑，必须推进 **Step 3：`v2_sft` 冷启动 + `v3_grpo` 多轮在线强化学习**。

---

## 二、Step 3 `v2_sft` 首次试跑排障复盘（Case #001：Qwen2.5 `chat_template` 双重 JSON 序列化）

### 1. 训练日志快照（NVIDIA L4, 22GB VRAM）

- **配置**：`Qwen/Qwen2.5-3B-Instruct` | `dtype=torch.bfloat16` | `load_in_4bit=False` | LoRA `r=16, alpha=32`
- **参数量**：`trainable params: 29,933,568 || all params: 3,115,872,256 || trainable%: 0.9607`
- **Observation Token Masking 实测统计**：
  - 样本数：`train=217, val=23`（`kept_train=217`）
  - 总 Token：`913,498`，其中 **`assistant_tokens=77,488`（仅占 `8.5%` 参与梯度计算）**
  - **关键启示**：多轮工具调用轨迹中约 **91.5%** 是数据库 JSON 与社区笔记等环境 Observation；若不做 Observation Token Masking，绝大部分梯度都会浪费在拟合工具返回值上。
- **Loss 曲线（3 Epochs，总耗时 `2405.7s ≈ 40.1 分钟`）**：
  - Epoch 1：`train_loss=0.2263`, `val_loss=0.0281`, `lr=1.59e-04`, `elapsed=800.2s`
  - Epoch 2：`train_loss=0.0196`, `val_loss=0.0189`, `lr=5.46e-05`, `elapsed=1604.5s`
  - Epoch 3：`train_loss=0.0147`, `val_loss=0.0158`, `lr=0.00e+00`, `elapsed=2405.7s`

### 2. 异常评测现象（80 题 `eval.jsonl`）

| 策略 | 模型 | Prompt | `pass^1` | Avg Reward | 解析率 | 平均工具调用 | 护栏干预 | 平均 Tokens | Top Badcase |
| :--- | :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `v2_sft` | `v2_sft` | `v1` | 0.0% | -0.5994 | 35.0% | 10.84 | 0.00 | 16054.0 | `TOOL_ERROR` (80) |
| `v2_sft_harness` | `v2_sft` | `v1` | 0.0% | -0.5797 | 30.0% | 11.59 | 0.00 | 17129.8 | `EXCESSIVE_TOOL_CALLS` (76) |

- 训练 `val_loss` 降到了 `0.0158`，但评测 `pass^1 = 0.0%`；最显眼的异常信号是 **`TOOL_ERROR (80)`（80/80 全量报错）**。

### 3. 日志实证（抽样 `EVAL_002`）

```text
task: EVAL_002 terminated: final_answer
badcases: ['HALLUCINATED_PRODUCT', 'INVALID_COUPON', 'MISSED_USER_PROFILE', 'HALLUCINATED_CITATION', 'TOOL_ERROR']
first 2 tool_calls: [
  {
    "turn": 1,
    "tool_name": "get_user_profile",
    "arguments": {},
    "result_summary": "工具参数必须是 JSON 对象，实际为 str",
    "success": false,
    "error": "工具参数必须是 JSON 对象，实际为 str",
    "latency_ms": 0.0
  },
  ...
]
first assistant msg: {
  "role": "assistant",
  "content": "",
  "tool_calls": [
    {
      "id": "chatcmpl-tool-baf93782d6ba7949",
      "type": "function",
      "function": {
        "name": "get_user_profile",
        "arguments": "\"{\\\"user_id\\\": \\\"U005\\\"}\""
      }
    }
  ]
}
```

模型在第一轮**已经准确做出了正确的工具决策（先查用户画像 `get_user_profile`）**，但输出的参数被包了双重引号与转义符：`"\"{\\\"user_id\\\": \\\"U005\\\"}\""`。

### 4. 根因分析（Train-Inference Skew）

1. `src/shopsearch_agent/train/sft_data.py` 按 **OpenAI Function Calling 规范**，把 `tool_calls[].function.arguments` 存为 JSON 字符串（`json.dumps(arguments)`）。
2. `src/shopsearch_agent/train/masking.py` 直接将上述 `messages` 传给 HuggingFace `Qwen/Qwen2.5-3B-Instruct` 的 `tokenizer.apply_chat_template(...)`。
3. Qwen2.5 官方 Jinja 模板假设 `tool_call.arguments` 是 **Python `dict`**，会无条件执行 `{{ tool_call.arguments | tojson }}`。于是原本已是 `str` 的参数被**二次序列化（Double-Encoding）**：
   - 期望渲染：`{"name": "get_user_profile", "arguments": {"user_id": "U005"}}`
   - 实际渲染：`{"name": "get_user_profile", "arguments": "{\"user_id\": \"U005\"}"}`
4. 模型以 `val_loss=0.0158` 高精度学到了这套错误协议；推理时 `runner.py` 执行一次 `json.loads` 后得到的仍是 `str` 而非 `dict`，导致 80/80 题全部工具报错、拿不到结果反复重试至 `10.84 ~ 11.59` 次。

> 同步排查发现：`scripts/train_grpo.py` 中的 `LocalHFChatClient.chat` 同样直接向 `apply_chat_template` 传入了 OpenAI 风格字符串 `arguments`，已一并修复。

### 5. 修复方案与防呆机制

- **`src/shopsearch_agent/train/masking.py`**：
  - 新增 `normalize_messages_for_hf_template(messages)`：克隆消息而不修改调用方数据，在送入 HF 模板前将合法的 JSON 对象字符串 `arguments`（兼容 `function.arguments` 与顶层 `tool_call.arguments`）解析回 `dict`；非 JSON 字符串安全保留。
  - `_apply_template()` 统一调用归一化函数。
  - 新增 `assert_no_double_encoded_tool_args(tokenizer, messages, tools)`：以 `tokenize=False` 渲染后用正则 `r'"arguments"\s*:\s*"\s*\{'` 检查，命中即抛出 `ValueError`（fail-fast）。
- **`scripts/train_sft.py`**：加载训练集后、开始训练前先对 `train_raw[0]` 运行 `assert_no_double_encoded_tool_args()` 并打印首个 `<tool_call>...</tool_call>` 块，肉眼确认无二次转义再占用 GPU。
- **`scripts/train_grpo.py`**：`LocalHFChatClient.chat` 调用 `tokenizer.apply_chat_template(...)` 前统一经过 `normalize_messages_for_hf_template(messages)`。
- **`tests/test_train_step3.py`**：新增 `test_hf_template_normalization_prevents_double_encoded_tool_args` 回归单元测试；全量测试 **23/23 通过（0.741s）**。

### 6. Colab 重跑检查清单

1. 先执行 **Step 7** 停掉后台旧 `vLLM` 进程，释放显存。
2. 本地提交并 `git push` 后，在 Colab 运行 **Step 2**（`git pull` 拉取最新代码与单测）。
3. **重跑 Step 5 前务必清理旧的 0% 评测目录**，避免 `--resume` 直接复用旧轨迹：
   ```python
   import shutil
   for name in ["v2_sft", "v2_sft_harness"]:
       shutil.rmtree(EVAL_DIR / name, ignore_errors=True)
   ```
4. 重跑 **Step 4** 时检查首段输出是否出现：
   `Template sanity check OK. First tool_call:`，且内部形如 `{"name": "...", "arguments": {"user_id": "U..."}}`（无多余反斜杠转义）。
5. 完成后重跑 **Step 5 → Step 6**，将修复后的 `v2_sft` 与 `v2_sft_harness` 指标补录到本文件与 `README.md`。

### 7. 面试复盘要点（STAR 提炼）

- **Situation / Task**：在 L4 上完成 `Qwen2.5-3B-Instruct` 多跳 Agent LoRA SFT 后，`val_loss` 平滑收敛至 `0.0158`，但 80 题端到端评测 `pass^1` 却跌到 `0.0%`。
- **Action**：没有盲目调学习率或增加 epoch，而是直接从评测归因表抓异常——`TOOL_ERROR = 80/80` 指向工具调用协议问题；抽查单条轨迹 `EVAL_002` 发现首轮工具决策正确但 `arguments` 被双重 JSON 转义；顺着数据流定位到 OpenAI `str` 规范与 Qwen2.5 HF Jinja 模板 `| tojson` 的冲突（Train-Inference Skew）。随后在 `masking.py` 做统一归一化、在 `train_sft.py` 植入 fail-fast 模板断言，并同步修复 `train_grpo.py` 与补充回归单测。
- **Result & Engineering Takeaway**：
  1. 实测验证了 Observation Token Masking 的必要性（217 条多跳轨迹共 913K tokens，真正属于 `assistant` 输出的仅 **8.5%**）；
  2. 通过端到端渲染断言杜绝了同类协议漂移再次白烧 GPU。

---

## 三、Step 3-A `v2_sft` 修复后正式实测结果（80 题 `eval.jsonl`，16K vLLM）

> 数据来源：Colab 执行提交 `1d66984`（`notebooks/02_colab_v2_sft_coldstart.ipynb`）。

### 1. 训练日志快照（NVIDIA L4, 22.0 GB VRAM）

- **配置**：`Qwen/Qwen2.5-3B-Instruct` | `dtype=torch.bfloat16` | `load_in_4bit=False` | LoRA `r=16, alpha=32`
- **参数量**：`trainable params: 29,933,568 || all params: 3,115,872,256 || trainable%: 0.9607`
- **数据构建**：`train.jsonl` 240 题 **100.0%** 通过 Verifier 校验（`train=217` / `val=23`，平均 Reward `0.9983`，平均工具调用 `5.54`，含避坑淘汰示范 `78` 条 / `32.5%`）。
- **Observation Token Masking 实测统计**：
  - `kept_train=217`，`total_tokens=910,877`，`assistant_tokens=74,867`（**仅占 `8.2%` 参与梯度**）。
  - 对比修复前（`913,498 / 77,488`）：两边精确减少了 **`2,621` tokens**，100% 来自去除双重转义 `\"` 与多余外层引号。
- **Loss 曲线（3 Epochs，总耗时 `2191.0s ≈ 36.5 分钟`）**：
  - Epoch 1：`train_loss=0.1932`, `val_loss=0.0287`, `lr=1.59e-04`, `elapsed=731.8s`
  - Epoch 2：`train_loss=0.0206`, `val_loss=0.0186`, `lr=5.46e-05`, `elapsed=1463.1s`
  - Epoch 3：`train_loss=0.0147`, `val_loss=0.0166`, `lr=0.00e+00`, `elapsed=2191.0s`

### 2. 完整 5 组消融对比表

| 策略 | 模型 | Prompt | `pass^1` | `pass^3` | Avg Reward | 解析率 | 平均工具调用 | 护栏干预 | 平均 Tokens | Top Badcase |
| :--- | :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `v0_baseline` | `Qwen/Qwen2.5-3B-Instruct` | `v0` | 31.2% | — | 0.3361 | 91.2% | 4.53 | 0.00 | 9816.5 | `PICKED_PITFALL_ITEM` (37) |
| `v1_prompt` | `Qwen/Qwen2.5-3B-Instruct` | `v1` | 20.0% | — | 0.2580 | 71.2% | 4.83 | 0.00 | 10006.5 | `PICKED_PITFALL_ITEM` (27) |
| `v1_harness` | `Qwen/Qwen2.5-3B-Instruct` | `v1` | 27.5% | — | 0.3320 | 85.0% | 7.08 | 1.73 | 23589.7 | `EXCESSIVE_TOOL_CALLS` (26) |
| **`v2_sft`** | **`v2_sft`** | `v1` | **48.8%** | — | **0.7254** | **100.0%** | **5.50** | 0.00 | **16538.8** | `OVER_BUDGET` (30) |
| **`v2_sft_harness`** | **`v2_sft`** | `v1` | **50.0%** | — | **0.7188** | 97.5% | 6.42 | 0.94 | 25593.8 | `TOOL_ERROR` (32) |

### 3. 分难度拆解与工具覆盖率

| 难度 | 题量 | `v2_sft` `pass^1` | `v2_sft` Avg Reward | `v2_sft` 平均调用 | `v2_sft_harness` `pass^1` | `v2_sft_harness` Avg Reward | `v2_sft_harness` 平均调用 |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `easy` | 24 | 66.7% | 0.8354 | 3.00 | 66.7% | 0.8104 | 3.42 |
| `medium` | 28 | 60.7% | 0.7839 | 5.21 | 57.1% | 0.7696 | 5.96 |
| `hard` | 28 | **21.4%** | **0.5725** | 7.93 | **28.6%** | **0.5893** | 9.46 |

- **`v2_sft` 工具覆盖率**：`search_products` `100.0%`（108 次）、`calc_checkout` `100.0%`（80 次）、`list_coupons` `97.5%`（78 次）、`search_notes` `70.0%`（121 次）、`get_user_profile` `35.0%`（28 次）、`get_product_detail` `31.2%`（25 次）。
- **`v2_sft` 终止原因**：`final_answer: 80`（**100% 正常完结与解析**），`HALLUCINATED_PRODUCT` / `PRICE_MISMATCH` / `MISSING_CITATIONS` 全部清零。

### 4. 核心结论与下一步动机

1. **修复效果显著**：`v2_sft` 从 `0.0%`（Reward `-0.5994`）跃升至 **`48.8%`（Reward `0.7254`）**，相对 `v0_baseline` 提升 **`+17.6pp`**、Avg Reward 翻倍以上；核心业务指标 **`PICKED_PITFALL_ITEM` 从 `37` 骤降到 `4`**（叠加护栏后降至 **`0`**）。
2. **SFT 模仿学习天花板（`OVER_BUDGET` 占 30/80）**：专家轨迹每次 `calc_checkout` 一次算对就交卷，缺乏“超预算 → 回溯换品/换券”的纠偏示范。`v2_sft` 因此几乎每题只调用 1 次 `calc_checkout` 就提交（80/80），导致多商品 `hard` 题 `pass^1` 仅 `21.4%`。
3. **护栏的分布偏移代价**：`v2_sft_harness` 虽将 `PICKED_PITFALL_ITEM` 压到 `0`、`OVER_BUDGET` 从 `30 → 22`、`hard` 拉升 `+7.2pp`，但因 SFT 训练未见过护栏追问消息（OOD），导致 **`TOOL_ERROR` 从 `12 → 32`**、`EXCESSIVE_TOOL_CALLS` 从 `0 → 19`、**平均 Tokens 暴涨 `+55%`（`16.5K → 25.6K`）**，Avg Reward 反而微降（`0.7254 → 0.7188`）。
4. **`v3_grpo` 黄金冷启动起点**：`48.8%` 基础通过率 + `100.0%` 格式解析 + 错题高度集中在 `OVER_BUDGET`，使 GRPO `G=4` 组内采样方差最饱满，非常适合直接进入 **Step 3-B：`notebooks/03_colab_v3_grpo_rl.ipynb`**，让 RLVR 奖励驱动模型学会超预算回溯纠偏。

---

## 四、Step 3-B `v3_grpo` 多轮在线 GRPO 与 `pass^3` 实测结果（A100-40GB）

> 数据来源：Colab 执行提交 `c0ee6ff`（`notebooks/03_colab_v3_grpo_rl.ipynb`）。

### 1. 训练日志快照与工程复盘（Case #002：Batched 并行 Rollout & 40GB A100 显存阈值）

- **硬件与配置**：`NVIDIA A100-SXM4-40GB`（`39.5 GB`）| `dtype=torch.bfloat16` | `load_in_4bit=False` | `init_lora=v2_sft_qwen25_3b` | `steps=30, batch=2, G=4, lr=5e-6, kl_beta=0.04, optim=PagedAdamW8bit`
- **参数量**：`trainable params: 29,933,568 || all params: 3,145,805,824 || trainable%: 0.9515`
- **Case #002 性能优化与踩坑**：
  1. **串行 → Batched 左填充并行采样（提速 4.1×）**：初版串行 `batch=1` `model.generate` 单步耗时 `399.8s / 297.8s`（均速 ~`349s/step`）；在 `AgentRunner.run_episodes_batch()` 与 `LocalHFChatClient.chat_batch()` 中实现左填充锁步批量多轮 Rollout 后，单步降至 **`98.9s`**（最终 30 步总耗时 **`2830.7s ≈ 47.2 分钟`**，均速 **`94.4s/step`**）。
  2. **40GB A100 关闭 `grad_ckpt` 触发 OOM**：`vram_gb >= 35GB` 自动关闭 `gradient_checkpointing` 时，6K 长轨迹反传在 MLP 层激活值顶爆 `39.49 GiB`。将 `auto` 阈值提高至 **`>= 65GB`**（仅 A100-80GB/H100 免重算）后，30 步全程 **0 OOM 警告**，且每步仅多 ~3 秒，保留几乎全部并行加速红利。
- **训练过程健康度**：
  - 模板断言 `GRPO template sanity check OK (no double-encoded tool args).` 首次 rollout 即通过；
  - 绝大多数 step 保持 `active_g = 1/2 ~ 2/2`，KL 散度平滑维持在 `0.0000 ~ 0.0022`，无策略崩塌。
  - *注：Cell 4 `Logged 67 GRPO steps` 为此前断联前写入 Drive 同名 `grpo_metrics.jsonl` 的旧记录，正式保存的 `final/` 来自最后干净跑完的 30 步。*

### 2. `v3_grpo` 与 `v3_grpo_pass3` 核心指标（80 题 `eval.jsonl`，16K vLLM）

| 策略 | 采样设置 | `pass^1` | `pass^2` | `pass^3` | Avg Reward | 解析率 | 平均调用 | 平均 Tokens | 延迟 (ms, A100) | Top Badcase |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `v3_grpo` | `temp=0.0`, 1 trial | 47.5% | — | — | 0.7245 | **100.0%** | 5.44 | 16429.5 | 3939.5 | `OVER_BUDGET` (31) |
| `v3_grpo_pass3` | `temp=0.6`, 3 trials (240) | 42.1% | 27.5% | **21.2%** | 0.7014 | **100.0%** | 5.42 | 16354.5 | — | `OVER_BUDGET` (94/240) |

- **`v3_grpo` 分难度对比（核心发现：结构性跃迁！）**：

| 难度 | 题量 | `v2_sft` `pass^1` | `v2_sft_harness` `pass^1` | **`v3_grpo` `pass^1`** | `v3_grpo` Avg Reward | `v3 vs v2_sft` |
| :--- | :---: | ---: | ---: | ---: | ---: | :---: |
| `easy` | 24 | 66.7% | 66.7% | **66.7%** | 0.8396 | 0.0pp |
| `medium` | 28 | **60.7%** | 57.1% | 42.9% | 0.7011 | -17.8pp |
| **`hard`** | 28 | 21.4% | 28.6% | **35.7%** | **0.6493** | **+14.3pp** |

- **工具覆盖率与 Badcase 改善**：`search_products` `100.0%`、`calc_checkout` `100.0%`、`list_coupons` `97.5%`、`search_notes` `70.0%`、`get_user_profile` `35.0%`、`get_product_detail` `33.8%`；终止原因 `final_answer: 80`（100%）。相比 `v2_sft`，`TOOL_ERROR` 从 **`12 → 9`**，`PICKED_PITFALL_ITEM` 从 **`4 → 3`**。
- **关键归因**：
  1. **Curriculum 分布偏移效应**：`easy:0.15 / medium:0.40 / hard:0.45` 在仅 30 步小步数下显著拉高了最难跨品类 `hard` 题（`21.4% → 35.7%`，且 Token 比 `v2_sft_harness` 少 **36%**），但轻微牺牲了 `medium` 单品类题。
  2. **`pass^k` 稳定性缺口**：240 条采样上 `100%` 格式解析，但 `pass^1=42.1% → pass^2=27.5% → pass^3=21.2%`，真实复现 `tau-bench` 揭示的「单次能过 ≠ 每次稳过」核心痛点。

---

## 五、Step 4 `v4_bandit` Contextual Bandit 动态路由与帕累托前沿实测结果

- **实验设置**：80 题严格对齐；候选 Arm = `v0_baseline` / `v2_sft` / `v2_sft_harness` / `v3_grpo`；**8 维纯 query 文本可观测特征**（零隐藏 `difficulty`/`constraints` 泄露）；`alpha=0.25, ridge=1.0, folds=5, online_seeds=5, latency_weight=0.0`。

### 1. 代表性路由策略对比表

| 策略 | `pass^1` | Avg Reward | Avg Tokens | Avg Latency (ms) | Avg Calls | Pareto (`pass^1`) | Pareto (Reward) | Arm 分配比例 |
| :--- | ---: | ---: | ---: | ---: | ---: | :---: | :---: | :--- |
| `static:v0_baseline` | 31.2% | 0.3361 | 9816.5 | 53978.7* | 4.53 | ✅ | ✅ | `v0_baseline:100%` |
| `static:v2_sft` | 48.8% | 0.7254 | 16538.8 | 11582.8 | 5.50 | — | — | `v2_sft:100%` |
| `static:v2_sft_harness` | 50.0% | 0.7188 | 25593.8 | 14533.0 | 6.42 | — | — | `v2_sft_harness:100%` |
| `static:v3_grpo` | 47.5% | 0.7245 | 16429.5 | 3939.5* | 5.44 | — | ✅ | `v3_grpo:100%` |
| `rule_router` | 53.8% | 0.7398 | 16629.4 | 20894.9 | 5.51 | — | ✅ | `v0_baseline:24% / v2_sft:76%` |
| `linucb_online(λ=0.05)` | 52.0% | 0.7298 | 17337.5 | 13041.1 | 5.55 | — | — | `v0:8% / v2:65% / v2h:9% / v3:18%` |
| `linucb_online(λ=0.20)` | 50.7% | 0.7180 | 16413.2 | 11297.3 | 5.44 | ✅ | ✅ | `v0:8% / v2:51% / v2h:2% / v3:39%` |
| **`contextual_cv(λ=0.10)`** | **53.8%** | **0.7379** | **16520.0** | 16817.2 | **5.46** | ✅ | ✅ | `v0:24% / v2:32% / v3:44%` |
| `contextual_cv(λ=0.50)` | 42.5% | 0.5646 | 13665.6 | 28515.9 | 5.30 | ✅ | ✅ | `v0:44% / v2:28% / v3:29%` |
| `oracle(λ=0.10)` *(上限)* | 70.0% | 0.8430 | 16663.5 | 16893.6 | 5.46 | — | — | `v0:20% / v2:60% / v2h:2% / v3:18%` |

> *科学严谨性备注（跨硬件延迟口径）*：`static:v0_baseline` 的延迟（`53978.7 ms`）录自早期较慢 GPU/并发配置，而 `static:v3_grpo`（`3939.5 ms`）录自 A100。因此帕累托前沿主成本轴应以与硬件无关的 **`Avg Tokens`** 为准，延迟仅作同卡参考。

### 2. 均衡路由器 `contextual_cv(λ=0.10)` 自动学出的三层分工

| 难度 | 题量 | `pass^1` | Avg Reward | Avg Tokens | Arm 路由比例 |
| :--- | :---: | ---: | ---: | ---: | :--- |
| `easy` | 24 | **83.3%** | 0.8833 | **9051.8** | **`v0_baseline:79%`** / `v2_sft:8%` / `v3_grpo:12%` |
| `medium` | 28 | 46.4% | 0.7018 | 15711.0 | **`v2_sft:86%`** / `v3_grpo:14%` |
| **`hard`** | 28 | **35.7%** | 0.6493 | 23730.4 | **`v3_grpo:100%`** |

**终局结论**：
- **严格支配全部单策略**：`contextual_cv(λ=0.10)` 达到 **`53.8%` / Reward `0.7379` / `16,520` Tokens**，完全淘汰高成本 `v2_sft_harness`（分配 **`0%`**）——相对 `v0_baseline` **`+22.6pp`**、相对 `v2_sft` **`+5.0pp`（Token `-0.1%`）**、相对 `v3_grpo` **`+6.3pp`**、相对 `v2_sft_harness` **`+3.8pp` 且节省 `35.5%` Tokens**。
- **在线探索同样有效**：`linucb_online(λ=0.05)` 达 `52.0%`，`linucb_online(λ=0.20)` 以 `16,413` Tokens 达 `50.7%` 并入选双口径帕累托前沿。
- 距 `oracle(λ=0.10)` 上限（`70.0%`）仍有清晰优化空间，后续可探索：均衡课程 + 更长 GRPO、SFT 注入“超预算回溯换品/换券”反例数据、或升级 `Qwen3-4B / 7B` 底座。

---

## 六、Route A 负例回溯对照实验（Notebook 04，A100-80GB）

> 数据来源：Colab 执行提交 `5c30cfa`–`b03dd6b`（`notebooks/04_colab_v25_v35_route_a_upgrade.ipynb`），80 题 `eval.jsonl` + 16K vLLM。

### 1. 训练配置与过程快照

- **SFT 数据集（`sft_v25_backtrack`）**：严格仅用 `train.jsonl` 240 题，校验通过率 **100.0%**（`train=217 / val=23`，平均 Reward `0.9920`，平均工具调用 `5.94`）；含避坑淘汰示范 `68` 条（`28.3%`），含 **超预算回溯纠偏示范 `106` 条（`44.2%`**：`coupon_backtrack: 83`, `swap_backtrack: 23`）。
- **`v25_sft` 训练（A100-80GB BF16 LoRA，关闭 `grad_ckpt`）**：`assistant_tokens=80,497 / 918,599`（**`8.8%`**）；3 Epochs 总耗时 **`372.6s`**（`train_loss: 0.2282 → 0.0161`, `val_loss: 0.0303 → 0.0193`）。
- **`v35_grpo` 训练（均衡课程，30 steps）**：耗时 **`4096.3s ≈ 68.3 分钟`**，`kl` 收敛在 `0.0004 ~ 0.0027`。

### 2. Route A 评测与同卡对比表（80 题）

| 策略 | 采样设置 | `pass^1` | `pass^2` | `pass^3` | Avg Reward | 解析率 | 平均调用 | 平均 Tokens | 延迟 (ms, A100) | Top Badcase |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `v0_baseline_a100` | `temp=0.0`, 1 trial | 27.5% | — | — | 0.2906 | 88.8% | 4.69 | 10411.6 | 7127.7 | `PICKED_PITFALL_ITEM` (39) |
| `v25_sft` | `temp=0.0`, 1 trial | 41.2% | — | — | 0.6951 | **100.0%** | 5.69 | 17502.2 | 3811.3 | `OVER_BUDGET` (41) |
| `v25_sft_pass3` | `temp=0.6`, 3 trials | 43.3% | — | 23.8% | 0.6966 | 99.6% | 5.78 | 17868.9 | — | `OVER_BUDGET` (108/240) |
| `v35_grpo` | `temp=0.0`, 1 trial | 41.2% | — | — | 0.7031 | **100.0%** | 5.69 | 17568.0 | 3774.7 | `OVER_BUDGET` (44) |
| **`v35_grpo_pass3`** | `temp=0.6`, 3 trials | **46.7%** | 35.8% | **31.2%** | **0.7254** | **100.0%** | 5.72 | 17710.4 | — | `OVER_BUDGET` (111/240) |
| `contextual_cv(λ=0.10)` | 同卡 Bandit 路由 | 43.8% | — | — | 0.6986 | — | 5.50 | 16798.1 | 4046.9 | 相对 `v35_grpo` 省 `4.4%` tokens |

- **分难度拆解（`temp=0.0`）**：

| 难度 | 题量 | `v25_sft` `pass^1` | `v35_grpo` `pass^1` | `v35_grpo` Avg Reward |
| :--- | :---: | ---: | ---: | ---: |
| `easy` | 24 | 58.3% | 66.7% | 0.8312 |
| `medium` | 28 | 28.6% | 25.0% | 0.6393 |
| `hard` | 28 | 39.3% | 35.7% | 0.6571 |

### 3. 核心复盘：负例回溯 SFT 污染假说（Case #003）

1. **反直觉现象**：`PICKED_PITFALL_ITEM` 虽降至 **`0`**、且 `v35_grpo_pass3` 稳定性从 `21.2% → 31.2%`（**`+10.0pp`**），但贪婪 `pass^1` 从 `v2_sft` 的 `48.8%` 回落至 `41.2%`，`OVER_BUDGET` 反而从 `30 → 41/44`，同时新引入 `HALLUCINATED_PRODUCT`（`v25_sft: 5`, `v35_grpo: 8`）。
2. **根因分析**：未对首轮超预算错误步骤做 Mask，直接把“先选超预算商品 → 被打回 → 再换品”喂给 SFT。交叉熵 Loss 会同时强化“第一次选贵/选错商品”的概率分布，导致**贪婪解码直接模仿了错误起步动作**（`calc_checkout` 调用涨到 `109/130` 次，却在预算裁剪上陷入反复超支与幻觉商品）。
3. **纠偏方案**：停止在 SFT 中混入无 Mask 负例回溯，改为 **Clean CoT**（零负例污染 + 调用 `calc_checkout` 前先写 2 行筛查与预算心算草稿），并升级至 `Qwen2.5-7B-Instruct`（见 Section 七）。

---

## 七、Clean CoT + 3B→7B Scaling + 7B GRPO + 3B↔7B 跨尺寸路由（Notebook 05，A100-80GB）

> 数据来源：Colab 执行提交 `6bdc503` / `4215278`（`notebooks/05_colab_cot_and_7b_scaling.ipynb`），80 题 `eval.jsonl` + 16K vLLM。

### 1. 训练配置与过程快照

- **Clean CoT 数据集（`sft_v26_clean_cot`）**：`train.jsonl` 240 题 **100.0%** 校验通过（`train=217 / val=23`，平均 Reward **`0.9983`**，平均工具调用 `5.53`，含避坑淘汰示范 `78` 条 / `32.5%`，**`240/240` 条含 2 行 Clean CoT 筛查与预算心算草稿**，0 条负例回溯）。
- **`v2_sft_cot_3b`（A100-80GB BF16 LoRA，`grad_ckpt=False`）**：`assistant_tokens=98,179 / 926,970`（**`10.6%`**）；3 Epochs 耗时 **`385.7s`**（`train_loss: 0.2805 → 0.0109`, `val_loss: 0.0200 → 0.0123`）。
- **`v2_sft_cot_7b`（A100-80GB BF16 LoRA，`grad_ckpt=True`）**：`trainable params: 40,370,176 / 7,655,986,688`（`0.5273%`）；3 Epochs 耗时 **`859.5s`**（`train_loss: 0.2459 → 0.0103`, `val_loss: 0.0210 → 0.0122`）。
- **`v3_grpo_cot_7b`（Online GRPO，`steps=20, batch=4, G=4, lr=5e-6, kl_beta=0.04, temp=0.7, max_turns=8`）**：耗时 **`2795.2s ≈ 46.6 分钟`**；`kl` 全程极低（峰值 `0.0026`，终步 **`0.0005`**），说明策略主要收紧了采样方差而未充分探索新动作链。

### 2. 完整 7 组评测结果（80 题 `eval.jsonl`，16K vLLM）

| 策略 | 模型 | 采样设置 | `pass^1` | `pass^2` | `pass^3` | Avg Reward | 解析率 | 平均调用 | 平均 Tokens | 延迟 (ms) | Top Badcase |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `v2_sft_cot_3b` | `v2_sft_cot_3b` | `temp=0.0`, 1 trial | 46.2% | — | — | 0.7060 | 98.8% | 5.12 | 15608.3 | 4708.2 | `OVER_BUDGET` (27) |
| `v2_sft_cot_3b_pass3` | `v2_sft_cot_3b` | `temp=0.6`, 3 trials | 49.2% | 37.9% | 32.5% | 0.7208 | 98.3% | 5.04 | 15313.4 | — | `OVER_BUDGET` (84) |
| `v0_7b` | `Qwen2.5-7B-Instruct` | `v0`, `temp=0.0` | 10.0% | — | — | 0.3267 | 97.5% | 4.79 | 7640.0 | 10612.1 | `PRICE_MISMATCH` (33) |
| **`v2_sft_cot_7b`** | `v2_sft_cot_7b` | `temp=0.0`, 1 trial | **60.0%** | — | — | **0.7802** | **100.0%** | 5.58 | 17016.1 | 7334.6 | `OVER_BUDGET` (29) |
| `v2_sft_cot_7b_pass3` | `v2_sft_cot_7b` | `temp=0.6`, 3 trials | 54.6% | 42.5% | 36.2% | 0.7498 | **100.0%** | 5.48 | 16820.5 | — | `OVER_BUDGET` (99) |
| `v3_grpo_cot_7b` | `v3_grpo_cot_7b` | `temp=0.0`, 1 trial | 58.8% | — | — | 0.7762 | **100.0%** | 5.59 | 17329.9 | 6508.5 | `OVER_BUDGET` (31) |
| **`v3_grpo_cot_7b_pass3`** | `v3_grpo_cot_7b` | `temp=0.6`, 3 trials | **61.3%** | **54.6%** | **51.2%** | **0.7889** | **100.0%** | 5.61 | 17554.0 | — | `OVER_BUDGET` (85) |

- **分难度拆解（`temp=0.0`）**：

| 难度 | 题量 | `v2_sft_cot_3b` | `v2_sft_cot_7b` | **`v3_grpo_cot_7b`** | `7B GRPO vs 7B SFT` |
| :--- | :---: | ---: | ---: | ---: | :---: |
| `easy` | 24 | 75.0% | 79.2% | **83.3%** | **+4.1pp** |
| `medium` | 28 | 25.0% | **67.9%** | 46.4% | -21.5pp |
| **`hard`** | 28 | 42.9% | 35.7% | **50.0%** | **+14.3pp** |

- **Badcase 与工具覆盖亮点（`v3_grpo_cot_7b` vs `v2_sft_cot_7b`）**：
  - `list_coupons` 覆盖率 **`95.0% → 100.0%`**，`search_products / calc_checkout` 维持 **`100.0%`**；
  - `VIOLATED_FORBIDDEN_TAG: 4 → 1`、`MISSED_USER_PROFILE: 4 → 1`、`PICKED_PITFALL_ITEM` 保持 **`2`**、`final_answer: 80/80`；
  - 剩余错题高度收敛至 **`OVER_BUDGET`（29~31 题）**。

### 3. 3B ↔ 7B 跨尺寸 Contextual Bandit 路由（`v5_bandit_3b_7b`）

- 候选 Arm：`v2_sft_cot_3b`, `v0_7b`, `v2_sft_cot_7b`, `v3_grpo_cot_7b`（8 维纯 query 文本特征）。

| 策略 | `pass^1` | Avg Reward | Avg Tokens | Avg Latency (ms) | Pareto (`pass^1`/Reward) | 分配比例 / 说明 |
| :--- | ---: | ---: | ---: | ---: | :---: | :--- |
| `static:v2_sft_cot_7b` | 60.0% | 0.7803 | 17016.1 | 7334.6 | — / — | 最强贪婪单策略基线 |
| `static:v3_grpo_cot_7b` | 58.8% | 0.7763 | 17329.9 | 6508.5 | — / — | `hard` 最强单策略 |
| `linucb_online(λ=0.20)` | 57.8% | 0.7596 | 16518.3 | 6785.0 | ✅ / ✅ | 在线探索帕累托点 |
| **`contextual_cv(λ=0.05)`** | **65.0%** | **0.8079** | 16983.3 | 6695.4 | ✅ / ✅ | **全场最高 `pass^1` 与 Reward** |
| **`contextual_cv(λ=0.10)`** | **63.7%** | **0.8010** | **16918.7** | **6631.3** | ✅ / ✅ | **vs `v2_sft_cot_7b`：`+3.7pp`、延迟 `-9.6%`、Token `-0.6%`** |
| `oracle(λ=0.10)` *(上限)* | 77.5% | 0.8865 | 15383.9 | 6573.1 | — / — | 理论上限参考 |

- `contextual_cv(λ=0.10)` 自动学出的分工：`easy` **83.3%**（`v3_grpo_cot_7b:62% / v2_sft_cot_7b:29% / v2_sft_cot_3b:8%`） / `medium` **67.9%**（**`v2_sft_cot_7b:100%`**） / `hard` **42.9%**（**`v3_grpo_cot_7b:86%`** `/ v2_sft_cot_3b:14%`）。

---

## 八、GRPO 2.0（DAPO + 连续预算 Shaping + 600 题防泄露专训集，已完成并验收）

> 数据来源：Colab 执行提交 `54a98b6`（代码提交 `49357c4`，`notebooks/06_colab_grpo2_dapo_7b.ipynb`，A100-SXM4-80GB），直接复用 `v2_sft_cot_qwen25_7b`，严格沿用原 `eval.jsonl`（80 题）16K vLLM 评测标尺。

### 1. 针对 Notebook 05 定位的 5 个瓶颈与升级方案

1. **策略几乎未走动**（`20 steps`, `kl=0.0005`）→ 升级为 `50 steps, lr=1e-5, mu=2, kl_beta=0.008`；
2. **`OVER_BUDGET` 0/1 台阶制造零方差死组** → 新增训练期 `dense_budget_shaping=True`（`passed` 判定严格不变，超预算按 `0.75 * exp(-3.0 * overshoot_ratio)` 连续塑形）；
3. **回溯步数顶满 & 采样探索偏窄** → 放宽 `max_turns=10, max_efficient_calls=10`, `G=6, temp=0.85`；
4. **经典对称 Clip & 样本级 Loss** → 升级 **DAPO 三件套**：非对称 `Clip-Higher [0.20, 0.28]` + `Token-level Policy Loss` + `dynamic_resample_rounds=1`（动态重采样补齐零方差组）+ 可选 Dr.GRPO（`--adv-norm-by-std false`）；
5. **168 道中高难题不够 50 步刷** → `scripts/build_grpo_tasks.py` 生成 **`600` 题防泄露 GRPO 专训集**（`easy:60 / medium:240 / hard:300`，与 `eval.jsonl` `signature` 与 `query` **0 重合**）+ `AdaptiveHardTaskSampler` 在线难例聚焦。

### 2. 训练日志快照（A100-80GB，总耗时约 4h11m）

- **防泄露数据构建**：`train_grpo_large.jsonl` 600 条，`signature 重合=0, query 重合=0, 非 train=0 -> PASS`。
- **GRPO 2.0 训练（50/50 steps，`rollout_bs=24`, `grad_ckpt=True`）**：耗时 **`13903.4s ≈ 3h52m`**（均速 `4.6 min/step`，全程 **0 OOM**）；
  - `kl` 平滑从 `0.0002` 爬升至 **`0.0253`**（健康探索甜点区 `0.005~0.03`）；
  - `clip_frac` 维持非零（`0.001~0.002`），验证 `mu=2` 下 `Clip-Higher` 真实生效；
  - `resamp=1` 高频激活，绝大多数 step 保持 `active_g = 4/4`。

### 3. 终局评测结果（80 题 `eval.jsonl`，16K vLLM）

| 策略 | 采样设置 | `pass^1` | `pass^2` | `pass^3` | Avg Reward | 解析率 | 平均调用 | 平均 Tokens | 延迟 (ms) | Top Badcase |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| **`v36_dapo_7b`** | `temp=0.0`, 1 trial | **88.8%** | — | — | **0.9271** | **100.0%** | **5.38** | **15530.5** | **6141.1** | `EXCESSIVE_TOOL_CALLS` (17) |
| **`v36_dapo_7b_pass3`** | `temp=0.6`, 3 trials (240) | **86.2%** | **84.6%** | **83.8%** | **0.9135** | 99.6% | **5.35** | 15543.5 | — | `EXCESSIVE_TOOL_CALLS` (45) |
| `v6_bandit_dapo` (`contextual_cv(λ=0.10)`) | 跨尺寸 5-arm 路由 | 87.5% | — | — | 0.9209 | — | 5.39 | 15569.2 | 6181.7 | `medium/hard` 100%→`v36_dapo_7b` |
| `v6_bandit_dapo` (`contextual_cv(λ=0.50)`) | 省本帕累托点 | 78.8% | — | — | 0.8419 | — | 4.89 | **13051.4** | 6811.3 | 双口径帕累托最优 |
| `oracle(λ=0.10)` *(5-arm 上限)* | — | 90.0% | — | — | 0.9446 | — | 5.16 | 14330.0 | 6509.3 | `v36_dapo_7b` 距上限仅 **1.2pp** |

- **分难度跃迁（`temp=0.0`，vs `v2_sft_cot_7b` / `v3_grpo_cot_7b`）**：

| 难度 | 题量 | `v2_sft_cot_7b` | `v3_grpo_cot_7b` | **`v36_dapo_7b`** | `vs 7B SFT` |
| :--- | :---: | ---: | ---: | ---: | :---: |
| `easy` | 24 | 79.2% | 83.3% | **87.5%** | **+8.3pp** |
| `medium` | 28 | 67.9% | 46.4% | **89.3%** | **+21.4pp** |
| **`hard`** | 28 | 35.7% | 50.0% | **89.3%** | **+53.6pp** |

- **Badcase 清零与 ROI 收益**：
  - `OVER_BUDGET` 从 **`29~31` 骤降至 `9`（-70%）**；`TOOL_ERROR: 13`, `EXCESSIVE_TOOL_CALLS: 17`；
  - 其余全部硬性业务错误（`PICKED_PITFALL_ITEM`、`HALLUCINATED_PRODUCT`、`PRICE_MISMATCH`、`VIOLATED_FORBIDDEN_TAG`、`MISSED_USER_PROFILE`、`MISSING_REQUIRED_TAG`、`INVALID_COUPON`、`OUT_OF_STOCK`、`HALLUCINATED_CITATION`、`MISSING_CITATIONS`）**全部降至 `0`**；
  - 对比 `v2_sft_cot_7b`：**`pass^1 +28.8pp`**、**`pass^3 +47.6pp`**（`36.2% → 83.8%`），同时 **Tokens `-8.7%`**（`17016.1 → 15530.5`）、**延迟 `-16.3%`**（`7334.6 → 6141.1 ms`）。

> *科学严谨性说明*：`train_grpo_large.jsonl`（600 题）与 `eval.jsonl`（80 题）在剔除预算后的 `task_leakage_signature` 与 `query` 上均为 **0 重合**；但由于 72 款商品与 12 张优惠券池在沙盒内共享，该成绩反映的是**同沙盒域内（in-domain）泛化**。后续若推进线上落地，应补充 **OOD 新商品冷启动泛化评测**（并适当加强工具调用步数效率约束以压低 `EXCESSIVE_TOOL_CALLS`）。
