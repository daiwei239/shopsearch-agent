# Step 0：面向业务 Agent 算法的精简 RL 底座笔记

这份笔记**刻意砍掉了** Atari、MuJoCo、表格 Q-learning 等与业务 Agent 无关的传统 RL 内容，只保留你在 **ShopSearch-Agent** 项目和大厂面试里真正会用到的 5 个核心概念。

---

## 1. MDP vs POMDP：把多轮工具交互建模成决策问题

- **MDP（马尔可夫决策过程）**：由 $(S, A, P, R, \gamma)$ 组成。
  - 在本项目中：
    - **状态 $S_t$**：截至第 $t$ 轮的完整对话上下文（用户 Query + 历史思考 + 工具调用与返回结果）。
    - **动作 $A_t$**：模型生成的下一个 **工具调用**（如 `search_notes`）或 **最终推荐 JSON**。
    - **转移 $P(S_{t+1} \mid S_t, A_t)$**：离线 SQLite 沙盒执行工具并返回观察结果（Observation）。
    - **奖励 $R(\tau)$**：整条轨迹结束后的 **Verifier 可验证奖励**（见 `src/shopsearch_agent/eval/verifier.py`）。
- **为什么本质上是 POMDP（部分可观测）？**
  - Agent 开始时**看不到**隐藏的用户画像 `avoids`、**看不到**商品的真实避坑原因（只在社区笔记里）、也**看不到**最优满减组合。
  - 因此，“多跳搜索 + 查画像 + 算优惠券”在 RL 视角下就是**主动信息收集（Information Gathering）动作**，用来逐步缩小隐藏状态的不确定性。

---

## 2. Policy Gradient → PPO → GRPO

### (1) Policy Gradient / REINFORCE
目标是最大化期望回报 $J(\theta) = \mathbb{E}_{\tau \sim \pi_\theta}[R(\tau)]$。
$$\nabla_\theta J(\theta) = \mathbb{E}_{\tau \sim \pi_\theta}\left[\sum_{t} \nabla_\theta \log \pi_\theta(a_t \mid s_t) \cdot (R(\tau) - b)\right]$$
- 减掉 baseline $b$ 可以降低梯度方差，而不引入偏差。
- 直观理解：**好轨迹（$R > b$）提高生成概率，差轨迹（$R < b$）压低生成概率。**

### (2) PPO（Proximal Policy Optimization）
On-policy 直接更新步长太大会“训崩”，PPO 用重要性采样比率 $r_t(\theta) = \frac{\pi_\theta(a_t \mid s_t)}{\pi_{\theta_{\text{old}}}(a_t \mid s_t)}$ 和裁剪（clip）约束策略变化幅度：
$$L^{\text{CLIP}}(\theta) = \mathbb{E}\left[\min\left(r_t(\theta)\hat{A}_t,\ \text{clip}(r_t(\theta), 1-\epsilon, 1+\epsilon)\hat{A}_t\right)\right]$$
- 缺点：需要额外维护一个 **Critic / Value 网络**，显存开销翻倍，对 Colab 单卡不友好。

### (3) GRPO（Group Relative Policy Optimization）
DeepSeek-R1 与 `OpenPipe/ART` 的主力算法。核心创新是**去掉 Critic 网络**，对同一个 Query 采样一组 $G$ 条轨迹 $\{\tau_1, \dots, \tau_G\}$，直接用组内相对回报做 Advantage：
$$\hat{A}_i = \frac{R(\tau_i) - \text{mean}(\{R(\tau_j)\})}{\text{std}(\{R(\tau_j)\}) + \delta}$$
- 加上对参考策略 $\pi_{\text{ref}}$ 的 KL 散度惩罚，防止语言退化或 Reward Hacking。
- **为什么最适合本项目？**
  1. 省掉 Critic 显存，**L4 24G 就能轻松训 Qwen2.5-3B / Qwen3-4B LoRA**；
  2. 本项目 Verifier 是确定性代码，可以对 1 组 4~8 条 rollout 在毫秒内给出精确分数；
  3. 同一题有的轨迹踩雷/超预算、有的避坑并算对券，**组内方差天然存在**，梯度信号很干净！

---

## 3. 多轮 Agentic RL 的核心陷阱：Observation Token Masking

在单轮问答里，整段 Completion 都是模型自己生成的；但在**多轮工具调用**里，上下文序列交替出现：

```text
[System + User] -> [Assistant ToolCall #1] -> [Tool Output #1] -> [Assistant ToolCall #2] -> [Tool Output #2] -> [Assistant Final]
    mask = 0             mask = 1                 mask = 0             mask = 1                 mask = 0             mask = 1
```

- **必须只对 `mask = 1` 的 Assistant tokens 计算策略梯度 loss！**
- 如果把工具返回的 `[Tool Output]` 也算进 loss，模型会试图“拟合环境返回文本”，严重污染策略并浪费梯度（参考 `PeterGriffinJin/Search-R1` 的 Retrieved Token Masking 做法）。
- 在 `OpenPipe/ART` 中，框架通过结构化 `messages_and_choices` 区分 `Choice`（模型输出）与环境消息，自动只对模型输出 token 回传梯度。

---

## 4. RLVR 与 Reward Shaping（防 Reward Hacking 清单）

本项目采用 **RLVR（可验证奖励）**，见 `verifier.py`：

| 维度 | 设计目的 | 防 Hacking 措施 |
| :--- | :--- | :--- |
| 存在性 & 库存 | 防止推荐不存在或已断货商品 | 全部直查 SQLite 主键与 `stock > 0` |
| 预算 & 优惠券精算 | 防止瞎报折后价 | 服务端用 `calc_checkout` 独立重算，误差 > ¥1 判 `PRICE_MISMATCH` |
| 硬约束 & 画像忌口 | 防止漏查 `get_user_profile` | 强制合并任务标签与 DB 中用户 `avoids` |
| 避坑校验 | 迫使模型查社区笔记而非盲选低价 | 雷品缺陷只在笔记中出现，选中即重罚 |
| 引用忠实度 | 防止胡编 `note_id` 骗取引用分 | **同时核验 `note_id` 存在于 DB 且出现在本轮 `retrieved_note_ids` 中** |
| 效率惩罚 | 防止无脑狂调工具碰运气 | 超过阈值步数扣分 + 工具报错扣分 |

> **实战口诀**：永远先用单元测试和坏例注入攻击自己的 Reward 函数（参见 `tests/test_sandbox_and_verifier.py`），再上 GPU 训 RL！

---

## 5. Step 4 预告：Contextual Bandit 与线上 ROI

当 Step 3 训好垂类小模型后，业务里不是所有请求都要走 6 步强模型 Agent。**Contextual Bandit** 把路由决策建模为单步决策：
- **上下文 $x$**：Query 长度、约束词数量、是否提及历史偏好、预估多品类/优惠券复杂度。
- **动作 $a$**：`{轻量小模型直答, GRPO 3B/4B 多步 Agent, 强模型多步 Agent}`。
- **收益 $R$**：
  $$R(x, a) = \alpha \cdot \text{Success}(x, a) - \beta \cdot \text{Cost}(x, a) - \gamma \cdot \text{Latency}(x, a)$$
通过 LinUCB / 轻量 MLP 策略学习在不同流量下权衡效果与成本，最终画出**帕累托前沿曲线**。
