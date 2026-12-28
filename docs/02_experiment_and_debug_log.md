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
