"""Multi-turn online GRPO trainer with Observation Token Masking (v3_grpo)."""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from shopsearch_agent.agent.client import LLMResponse
from shopsearch_agent.agent.parser import extract_xml_tool_calls, strip_xml_tool_calls
from shopsearch_agent.agent.runner import AgentRunner
from shopsearch_agent.eval.tasks import load_tasks_jsonl
from shopsearch_agent.sandbox.schema import init_db
from shopsearch_agent.sandbox.tools import SandboxToolkit
from shopsearch_agent.train.grpo_core import (
    AdaptiveHardTaskSampler,
    append_metrics_jsonl,
    compute_group_advantages,
    select_curriculum_tasks,
)
from shopsearch_agent.train.masking import (
    _to_id_list,
    assert_no_double_encoded_tool_args,
    normalize_messages_for_hf_template,
    tokenize_chat_with_assistant_mask,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run multi-turn online GRPO training with Observation Token Masking."
    )
    parser.add_argument("--db", default="data/sandbox.db", help="Path to SQLite sandbox DB.")
    parser.add_argument(
        "--tasks",
        default="data/tasks/train.jsonl",
        help="Path to training tasks JSONL (strictly split='train').",
    )
    parser.add_argument("--base-model", default="Qwen/Qwen2.5-3B-Instruct", help="Base HF model.")
    parser.add_argument("--init-lora", default="", help="Optional path to v2_sft LoRA adapter.")
    parser.add_argument("--output-dir", required=True, help="Output directory for checkpoints & metrics.")
    parser.add_argument("--steps", type=int, default=30, help="Number of GRPO rollout/update steps.")
    parser.add_argument("--batch-size", type=int, default=2, help="Tasks sampled per step.")
    parser.add_argument("--group-size", type=int, default=4, help="Rollouts per task (G).")
    parser.add_argument("--max-turns", type=int, default=8, help="Max LLM turns per rollout.")
    parser.add_argument("--max-new-tokens", type=int, default=512, help="Max generated tokens per turn.")
    parser.add_argument("--max-length", type=int, default=6144, help="Max sequence tokens for gradient.")
    parser.add_argument("--max-tool-output-chars", type=int, default=2000, help="Tool JSON truncation.")
    parser.add_argument("--temperature", type=float, default=0.7, help="Rollout sampling temperature.")
    parser.add_argument("--lr", type=float, default=5e-6, help="GRPO learning rate.")
    parser.add_argument("--clip-eps", type=float, default=0.2, help="PPO/GRPO lower clip epsilon.")
    parser.add_argument(
        "--clip-eps-high",
        type=float,
        default=-1.0,
        help="DAPO Clip-Higher upper clip epsilon (<=0 falls back to --clip-eps).",
    )
    parser.add_argument(
        "--loss-aggregation",
        choices=["sample", "token"],
        default="sample",
        help="Loss normalization mode: 'sample' (legacy per-trajectory mean) or 'token' (DAPO token-level).",
    )
    parser.add_argument("--kl-beta", type=float, default=0.04, help="Schulman k3 KL penalty weight.")
    parser.add_argument("--mu", type=int, default=1, help="Inner PPO update epochs per rollout batch.")
    parser.add_argument(
        "--dense-budget-shaping",
        action="store_true",
        help="Enable training-only continuous budget overshoot reward shaping to break zero-variance OVER_BUDGET groups.",
    )
    parser.add_argument(
        "--max-efficient-calls",
        type=int,
        default=8,
        help="Tool call count threshold before efficiency penalty applies during rollout scoring.",
    )
    parser.add_argument(
        "--hard-task-mining",
        action="store_true",
        help="Enable online AdaptiveHardTaskSampler to focus rollouts on mixed/informative tasks.",
    )
    parser.add_argument(
        "--dynamic-resample-rounds",
        type=int,
        default=0,
        help="Extra DAPO dynamic sampling rounds to replace zero-variance groups within a step.",
    )
    parser.add_argument(
        "--adv-norm-by-std",
        choices=["true", "false"],
        default="true",
        help="Normalize group advantages by std ('false' uses Dr.GRPO mean-centering only).",
    )
    parser.add_argument("--save-every", type=int, default=10, help="Save LoRA checkpoint every N steps.")
    parser.add_argument("--prompt-version", choices=["v0", "v1"], default="v1", help="Prompt version.")
    parser.add_argument(
        "--curriculum-weights",
        default="",
        help="Optional difficulty sampling weights e.g. 'easy:0.20,medium:0.40,hard:0.40'.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument(
        "--rollout-batch-size",
        type=int,
        default=0,
        help="Parallel trajectories per GPU generate batch (0=auto: 16 on >=35GB A100, 8 on >=20GB L4, 2 on T4).",
    )
    parser.add_argument(
        "--gradient-checkpointing",
        choices=["auto", "true", "false"],
        default="auto",
        help="Enable gradient checkpointing during backward ('auto' disables it on >=65GB GPUs like A100-80GB/H100 and keeps it enabled on <=40GB GPUs to avoid 6K-token backward OOM).",
    )
    parser.add_argument(
        "--load-in-4bit",
        choices=["auto", "true", "false"],
        default="auto",
        help="Enable NF4 4-bit QLoRA ('auto' turns it on for <20GB GPUs like Tesla T4).",
    )
    parser.add_argument(
        "--allow-non-train",
        action="store_true",
        help="Override anti-leakage check (testing only).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    # Lazy-import GPU dependencies so `--help` works on CPU-only dev machines
    import torch
    import torch.nn.functional as F
    from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    db_path = Path(args.db)
    tasks_path = Path(args.tasks)
    if not db_path.exists():
        raise SystemExit(f"错误: 找不到沙盒数据库 {db_path}")
    if not tasks_path.exists():
        raise SystemExit(f"错误: 找不到任务文件 {tasks_path}")

    tasks = load_tasks_jsonl(tasks_path)
    if not args.allow_non_train:
        non_train = [t.task_id for t in tasks if t.split != "train"]
        if non_train:
            raise SystemExit(
                f"防泄露检查失败: 拒绝使用非训练集任务 {non_train[:5]}！"
            )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = (
        torch.cuda.is_available()
        and torch.cuda.get_device_capability(0)[0] >= 8
        and torch.cuda.is_bf16_supported()
    )
    compute_dtype = (
        torch.bfloat16 if use_bf16 else (torch.float16 if torch.cuda.is_available() else torch.float32)
    )
    vram_gb = (
        torch.cuda.get_device_properties(0).total_memory / 1024**3
        if torch.cuda.is_available()
        else 0.0
    )
    if args.load_in_4bit == "auto":
        use_4bit = torch.cuda.is_available() and vram_gb < 20.0
    else:
        use_4bit = args.load_in_4bit == "true"

    if args.rollout_batch_size <= 0:
        if vram_gb >= 35.0:
            rollout_batch_size = 16
        elif vram_gb >= 20.0:
            rollout_batch_size = 8
        else:
            rollout_batch_size = 2
    else:
        rollout_batch_size = max(1, int(args.rollout_batch_size))

    if args.gradient_checkpointing == "auto":
        use_grad_ckpt = not (not use_4bit and vram_gb >= 65.0)
    else:
        use_grad_ckpt = args.gradient_checkpointing == "true"

    print(
        f"=== Loading model={args.base_model} | init_lora={args.init_lora or 'None'} | "
        f"dtype={compute_dtype} | load_in_4bit={use_4bit} | vram={vram_gb:.1f}GB | "
        f"rollout_bs={rollout_batch_size} | grad_ckpt={use_grad_ckpt} ==="
    )
    tokenizer = AutoTokenizer.from_pretrained(
        args.init_lora if args.init_lora else args.base_model,
        trust_remote_code=False,
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    load_kwargs: dict[str, Any] = {
        "device_map": "auto" if torch.cuda.is_available() else None,
        "trust_remote_code": False,
    }
    if use_4bit:
        load_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=compute_dtype,
        )
    else:
        load_kwargs["torch_dtype"] = compute_dtype

    base_model = AutoModelForCausalLM.from_pretrained(args.base_model, **load_kwargs)
    if use_4bit:
        base_model = prepare_model_for_kbit_training(base_model, use_gradient_checkpointing=False)
    base_model.enable_input_require_grads()

    has_ref_adapter = False
    if args.init_lora:
        model = PeftModel.from_pretrained(base_model, args.init_lora, is_trainable=True)
        # Load a second frozen copy of init_lora as "ref" on the SAME base model (0 extra base VRAM!)
        model.load_adapter(args.init_lora, adapter_name="ref")
        for name, param in model.named_parameters():
            if ".ref." in name or name.endswith(".ref"):
                param.requires_grad = False
        model.set_adapter("default")
        has_ref_adapter = True
    else:
        lora_cfg = LoraConfig(
            r=16,
            lora_alpha=32,
            lora_dropout=0.05,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=[
                "q_proj",
                "k_proj",
                "v_proj",
                "o_proj",
                "gate_proj",
                "up_proj",
                "down_proj",
            ],
        )
        model = get_peft_model(base_model, lora_cfg)

    model.print_trainable_parameters()

    try:
        from bitsandbytes.optim import PagedAdamW8bit

        optimizer = PagedAdamW8bit(
            [p for p in model.parameters() if p.requires_grad],
            lr=args.lr,
            weight_decay=0.0,
        )
        optim_name = "PagedAdamW8bit"
    except Exception:
        optimizer = torch.optim.AdamW(
            [p for p in model.parameters() if p.requires_grad],
            lr=args.lr,
            weight_decay=0.0,
        )
        optim_name = "AdamW"

    class LocalHFChatClient:
        """In-process batched ChatClient wrapping HF `model.generate` for online GRPO rollouts."""

        def chat_batch(
            self,
            batch_messages: list[list[dict[str, Any]]],
            tools: list[dict[str, Any]] | None = None,
            temperature: float | None = None,
            max_tokens: int | None = None,
        ) -> list[LLMResponse]:
            if not batch_messages:
                return []
            temp = args.temperature if temperature is None else float(temperature)
            max_new = int(max_tokens or args.max_new_tokens)
            pad_id = int(tokenizer.pad_token_id)
            results: list[LLMResponse] = []

            for start in range(0, len(batch_messages), rollout_batch_size):
                chunk = batch_messages[start : start + rollout_batch_size]
                t0 = time.perf_counter()

                id_seqs: list[list[int]] = []
                for msgs in chunk:
                    kwargs: dict[str, Any] = {
                        "tokenize": True,
                        "add_generation_prompt": True,
                    }
                    if tools:
                        kwargs["tools"] = tools
                    encoded = tokenizer.apply_chat_template(
                        normalize_messages_for_hf_template(msgs), **kwargs
                    )
                    id_seqs.append(_to_id_list(encoded))

                max_prompt_len = max(len(seq) for seq in id_seqs)
                padded_ids: list[list[int]] = []
                attn_masks: list[list[int]] = []
                prompt_lens: list[int] = []
                for seq in id_seqs:
                    pad_len = max_prompt_len - len(seq)
                    padded_ids.append([pad_id] * pad_len + seq)
                    attn_masks.append([0] * pad_len + [1] * len(seq))
                    prompt_lens.append(len(seq))

                input_ids = torch.tensor(padded_ids, dtype=torch.long, device=device)
                attention_mask = torch.tensor(attn_masks, dtype=torch.long, device=device)

                gen_kwargs: dict[str, Any] = {
                    "attention_mask": attention_mask,
                    "max_new_tokens": max_new,
                    "pad_token_id": pad_id,
                    "eos_token_id": tokenizer.eos_token_id,
                    "do_sample": temp > 0.0,
                }
                if temp > 0.0:
                    gen_kwargs["temperature"] = temp
                    gen_kwargs["top_p"] = 0.95

                with torch.no_grad():
                    with torch.amp.autocast("cuda", dtype=compute_dtype, enabled=(device.type == "cuda")):
                        out_ids = model.generate(input_ids=input_ids, **gen_kwargs)
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                per_item_latency = round(elapsed_ms / max(1, len(chunk)), 2)

                gen_matrix = out_ids[:, max_prompt_len:]
                for row_idx in range(len(chunk)):
                    gen_ids = gen_matrix[row_idx].tolist()
                    while gen_ids and gen_ids[-1] == pad_id:
                        gen_ids.pop()
                    comp_len = len(gen_ids)
                    text = tokenizer.decode(gen_ids, skip_special_tokens=True)
                    tool_calls = extract_xml_tool_calls(text) if tools else []
                    # Strip <tool_call> XML blocks so apply_chat_template won't duplicate them,
                    # while preserving any concise pre-call Clean CoT reasoning for GRPO logprobs.
                    clean_content = strip_xml_tool_calls(text) if tool_calls else text
                    results.append(
                        LLMResponse(
                            content=clean_content,
                            tool_calls=tool_calls,
                            prompt_tokens=prompt_lens[row_idx],
                            completion_tokens=comp_len,
                            total_tokens=prompt_lens[row_idx] + comp_len,
                            latency_ms=per_item_latency,
                        )
                    )
            return results

        def chat(
            self,
            messages: list[dict[str, Any]],
            tools: list[dict[str, Any]] | None = None,
            temperature: float | None = None,
            max_tokens: int | None = None,
        ) -> LLMResponse:
            return self.chat_batch(
                [messages],
                tools=tools,
                temperature=temperature,
                max_tokens=max_tokens,
            )[0]

    def _seq_token_logps(encoded_item: dict[str, list[int]]) -> torch.Tensor:
        """Compute 1D logprobs ONLY on active assistant tokens (cuts 6K logits VRAM by ~90%)."""
        in_ids = torch.tensor([encoded_item["input_ids"]], dtype=torch.long, device=device)
        attn = torch.tensor([encoded_item["attention_mask"]], dtype=torch.long, device=device)
        asst_mask = torch.tensor([encoded_item["assistant_mask"]], dtype=torch.bool, device=device)
        shift_mask = asst_mask[0, 1:]
        if not shift_mask.any():
            return torch.empty(0, dtype=torch.float32, device=device)

        with torch.amp.autocast("cuda", dtype=compute_dtype, enabled=(device.type == "cuda")):
            base = model.get_base_model() if hasattr(model, "get_base_model") else model
            lm_head = model.get_output_embeddings()
            if hasattr(base, "model") and lm_head is not None:
                hidden = base.model(input_ids=in_ids, attention_mask=attn).last_hidden_state
                active_hidden = hidden[0, :-1, :][shift_mask]
                active_targets = in_ids[0, 1:][shift_mask]
                active_logits = lm_head(active_hidden).float()
                return F.log_softmax(active_logits, dim=-1).gather(
                    -1, active_targets.unsqueeze(-1)
                ).squeeze(-1)

            logits = model(input_ids=in_ids, attention_mask=attn).logits
            shift_logits = logits[0, :-1, :][shift_mask].float()
            active_targets = in_ids[0, 1:][shift_mask]
            return F.log_softmax(shift_logits, dim=-1).gather(
                -1, active_targets.unsqueeze(-1)
            ).squeeze(-1)

    tool_schemas = SandboxToolkit.get_openai_tool_schemas()
    runner = AgentRunner(
        client=LocalHFChatClient(),
        model_name="grpo_policy",
        prompt_version=args.prompt_version,
        policy_name="v3_grpo",
        max_turns=args.max_turns,
        temperature=args.temperature,
        max_tokens=args.max_new_tokens,
        max_efficient_calls=args.max_efficient_calls,
        max_tool_output_chars=args.max_tool_output_chars,
        max_tool_calls_per_turn=4,
        dense_budget_shaping=args.dense_budget_shaping,
    )

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = out_dir / "grpo_metrics.jsonl"
    conn = init_db(db_path)
    rng = random.Random(args.seed)

    curriculum_weights: dict[str, float] | None = None
    if args.curriculum_weights.strip():
        parsed_w: dict[str, float] = {}
        for part in args.curriculum_weights.split(","):
            part = part.strip()
            if not part or ":" not in part:
                continue
            k, v = part.split(":", 1)
            parsed_w[k.strip()] = float(v.strip())
        if parsed_w:
            curriculum_weights = parsed_w

    clip_high = args.clip_eps if args.clip_eps_high <= 0.0 else float(args.clip_eps_high)
    adv_norm_by_std = args.adv_norm_by_std == "true"
    sampler = (
        AdaptiveHardTaskSampler(tasks, curriculum_weights=curriculum_weights)
        if args.hard_task_mining
        else None
    )

    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda" and not use_bf16))
    print(
        f"=== Starting Online GRPO: steps={args.steps} batch={args.batch_size} "
        f"G={args.group_size} optim={optim_name} 4bit={use_4bit} kl_beta={args.kl_beta} "
        f"lr={args.lr} mu={args.mu} temp={args.temperature} "
        f"clip=[{args.clip_eps:.2f}, {clip_high:.2f}] loss_agg={args.loss_aggregation} "
        f"adv_std_norm={adv_norm_by_std} dense_budget={args.dense_budget_shaping} "
        f"hard_mining={args.hard_task_mining} resample={args.dynamic_resample_rounds} "
        f"max_turns={args.max_turns} max_eff_calls={args.max_efficient_calls} "
        f"curriculum={curriculum_weights or 'default'} ==="
    )
    t_start = time.time()
    checked_template = False

    def _run_and_score_tasks(
        step_tasks: list[Any],
    ) -> tuple[list[dict[str, Any]], int, int, list[float], list[bool], list[int], list[bool]]:
        nonlocal checked_template
        rollout_jobs = [
            (task, g)
            for task in step_tasks
            for g in range(args.group_size)
        ]
        flat_trajs = runner.run_episodes_batch(conn, rollout_jobs)
        if device.type == "cuda":
            torch.cuda.empty_cache()

        found_items: list[dict[str, Any]] = []
        n_active_groups = 0
        n_skipped = 0
        rewards_out: list[float] = []
        passed_out: list[bool] = []
        calls_out: list[int] = []
        over_budget_out: list[bool] = []

        for t_idx, task in enumerate(step_tasks):
            group_trajs = flat_trajs[t_idx * args.group_size : (t_idx + 1) * args.group_size]
            group_rewards: list[float] = []
            group_passed: list[bool] = []
            for traj in group_trajs:
                if not checked_template and any(
                    isinstance(m, dict) and m.get("tool_calls") for m in traj.messages
                ):
                    assert_no_double_encoded_tool_args(
                        tokenizer, traj.messages, tools=tool_schemas
                    )
                    print("GRPO template sanity check OK (no double-encoded tool args).", flush=True)
                    checked_template = True
                r = float(traj.verification.get("reward", 0.0))
                p = bool(traj.verification.get("passed", False))
                tags = traj.verification.get("badcase_tags") or []
                group_rewards.append(r)
                group_passed.append(p)
                rewards_out.append(r)
                passed_out.append(p)
                calls_out.append(int(traj.metrics.get("num_tool_calls", len(traj.tool_calls))))
                over_budget_out.append("OVER_BUDGET" in tags)

            advs, is_zero = compute_group_advantages(
                group_rewards, norm_by_std=adv_norm_by_std
            )
            if sampler is not None:
                sampler.update(task.task_id, group_passed, is_zero)
            if is_zero:
                n_skipped += 1
                continue
            n_active_groups += 1
            for traj, adv in zip(group_trajs, advs):
                enc = tokenize_chat_with_assistant_mask(
                    tokenizer, traj.messages, tools=tool_schemas, max_length=args.max_length
                )
                if sum(enc["assistant_mask"][1:]) == 0:
                    continue
                found_items.append({"enc": enc, "adv": float(adv)})
        return (
            found_items,
            n_active_groups,
            n_skipped,
            rewards_out,
            passed_out,
            calls_out,
            over_budget_out,
        )

    try:
        for step in range(1, args.steps + 1):
            if sampler is not None:
                batch_tasks = sampler.sample(args.batch_size, rng)
            else:
                batch_tasks = select_curriculum_tasks(
                    tasks, args.batch_size, rng, weights=curriculum_weights
                )

            # 1. Rollout phase (eval mode + KV cache ON)
            model.eval()
            model.config.use_cache = True
            if has_ref_adapter:
                model.set_adapter("default")

            (
                active_items,
                active_groups,
                skipped_zero_var,
                all_rewards,
                all_passed,
                all_calls,
                all_over_budget,
            ) = _run_and_score_tasks(batch_tasks)

            resample_rounds_used = 0
            seen_step_ids = {t.task_id for t in batch_tasks}
            while (
                resample_rounds_used < max(0, args.dynamic_resample_rounds)
                and active_groups < args.batch_size
                and skipped_zero_var > 0
            ):
                need = min(args.batch_size - active_groups, skipped_zero_var)
                if need <= 0:
                    break
                resample_rounds_used += 1
                if sampler is not None:
                    extra_tasks = sampler.sample(need, rng, exclude_ids=seen_step_ids)
                else:
                    extra_pool = [t for t in tasks if t.task_id not in seen_step_ids]
                    if len(extra_pool) < need:
                        extra_pool = list(tasks)
                    extra_tasks = select_curriculum_tasks(
                        extra_pool, need, rng, weights=curriculum_weights
                    )
                if not extra_tasks:
                    break
                seen_step_ids.update(t.task_id for t in extra_tasks)
                (
                    ex_items,
                    ex_active,
                    ex_skipped,
                    ex_rewards,
                    ex_passed,
                    ex_calls,
                    ex_over_budget,
                ) = _run_and_score_tasks(extra_tasks)
                all_rewards.extend(ex_rewards)
                all_passed.extend(ex_passed)
                all_calls.extend(ex_calls)
                all_over_budget.extend(ex_over_budget)
                skipped_zero_var += ex_skipped
                room = args.batch_size - active_groups
                if ex_active > 0 and room > 0:
                    add_groups = min(ex_active, room)
                    active_groups += add_groups
                    max_add_items = add_groups * args.group_size
                    active_items.extend(ex_items[:max_add_items])

            step_loss = 0.0
            step_kl = 0.0
            step_clip_frac = 0.0
            total_active_tokens = 0
            if active_items:
                # 2. Precompute detached old_logps & ref_logps (zero extra base VRAM!)
                with torch.no_grad():
                    if has_ref_adapter:
                        model.set_adapter("default")
                    for item in active_items:
                        old_lp = _seq_token_logps(item["enc"])
                        item["old_lp"] = old_lp.detach()

                    if has_ref_adapter:
                        model.set_adapter("ref")
                        for item in active_items:
                            ref_lp = _seq_token_logps(item["enc"])
                            item["ref_lp"] = ref_lp.detach()
                        model.set_adapter("default")
                    else:
                        with model.disable_adapter():
                            for item in active_items:
                                ref_lp = _seq_token_logps(item["enc"])
                                item["ref_lp"] = ref_lp.detach()

                # 3. Policy update phase (train mode; gradient checkpointing controlled by --gradient-checkpointing)
                model.config.use_cache = False
                if use_grad_ckpt:
                    model.gradient_checkpointing_enable()
                model.train()

                valid_items = [it for it in active_items if it["old_lp"].numel() > 0]
                n_active = len(valid_items)
                total_active_tokens = sum(int(it["old_lp"].numel()) for it in valid_items)
                loss_vals: list[float] = []
                kl_vals: list[float] = []
                total_loss_sum = 0.0
                total_kl_sum = 0.0
                total_clipped_toks = 0.0
                total_seen_toks = 0
                if n_active > 0 and total_active_tokens > 0:
                    for _ in range(max(1, args.mu)):
                        optimizer.zero_grad(set_to_none=True)
                        for item in valid_items:
                            new_lp = _seq_token_logps(item["enc"])
                            log_ratio = torch.clamp(new_lp - item["old_lp"], -20.0, 20.0)
                            ratio = torch.exp(log_ratio)
                            clipped = torch.clamp(ratio, 1.0 - args.clip_eps, 1.0 + clip_high)
                            adv = item["adv"]
                            surr1 = ratio * adv
                            surr2 = clipped * adv
                            delta = torch.clamp(item["ref_lp"] - new_lp, -20.0, 20.0)
                            kl = torch.exp(delta) - delta - 1.0
                            tok_loss = -torch.minimum(surr1, surr2) + args.kl_beta * kl

                            is_clipped = (ratio < (1.0 - args.clip_eps)) | (ratio > (1.0 + clip_high))
                            total_clipped_toks += float(is_clipped.float().sum().item())
                            total_seen_toks += int(new_lp.numel())

                            if args.loss_aggregation == "token":
                                scaler.scale(tok_loss.sum() / total_active_tokens).backward()
                                total_loss_sum += float(tok_loss.sum().item())
                                total_kl_sum += float(kl.sum().item())
                            else:
                                traj_loss = tok_loss.mean()
                                traj_kl = kl.mean()
                                scaler.scale(traj_loss / n_active).backward()
                                loss_vals.append(float(traj_loss.item()))
                                kl_vals.append(float(traj_kl.item()))
                        scaler.unscale_(optimizer)
                        torch.nn.utils.clip_grad_norm_(
                            [p for p in model.parameters() if p.requires_grad], 1.0
                        )
                        scaler.step(optimizer)
                        scaler.update()

                if use_grad_ckpt:
                    model.gradient_checkpointing_disable()
                if args.loss_aggregation == "token":
                    step_loss = total_loss_sum / max(1, total_seen_toks)
                    step_kl = total_kl_sum / max(1, total_seen_toks)
                else:
                    step_loss = sum(loss_vals) / max(1, len(loss_vals))
                    step_kl = sum(kl_vals) / max(1, len(kl_vals))
                step_clip_frac = total_clipped_toks / max(1, total_seen_toks)

            rec = {
                "step": step,
                "reward_mean": round(sum(all_rewards) / max(1, len(all_rewards)), 4),
                "pass_rate": round(sum(1 for x in all_passed if x) / max(1, len(all_passed)), 4),
                "over_budget_rate": round(
                    sum(1 for x in all_over_budget if x) / max(1, len(all_over_budget)), 4
                ),
                "avg_tool_calls": round(sum(all_calls) / max(1, len(all_calls)), 2),
                "active_groups": active_groups,
                "skipped_zero_var_groups": skipped_zero_var,
                "resample_rounds_used": resample_rounds_used,
                "active_tokens": total_active_tokens,
                "clip_frac": round(step_clip_frac, 4),
                "loss": round(step_loss, 5),
                "kl": round(step_kl, 5),
                "elapsed_sec": round(time.time() - t_start, 1),
            }
            append_metrics_jsonl(rec, metrics_path)
            print(
                f"[GRPO {step}/{args.steps}] reward={rec['reward_mean']:.4f} "
                f"pass={rec['pass_rate'] * 100:.1f}% over_b={rec['over_budget_rate'] * 100:.1f}% "
                f"calls={rec['avg_tool_calls']:.2f} active_g={active_groups}/{args.batch_size} "
                f"resamp={resample_rounds_used} tok={total_active_tokens} "
                f"clip={rec['clip_frac']:.3f} loss={rec['loss']:.4f} "
                f"kl={rec['kl']:.4f} t={rec['elapsed_sec']}s",
                flush=True,
            )

            if args.save_every > 0 and step % args.save_every == 0:
                ckpt_dir = out_dir / f"ckpt_step_{step}"
                ckpt_dir.mkdir(parents=True, exist_ok=True)
                if has_ref_adapter:
                    model.set_adapter("default")
                    model.save_pretrained(ckpt_dir, selected_adapters=["default"])
                else:
                    model.save_pretrained(ckpt_dir)
                tokenizer.save_pretrained(ckpt_dir)
    finally:
        conn.close()

    final_dir = out_dir / "final"
    final_dir.mkdir(parents=True, exist_ok=True)
    if has_ref_adapter:
        model.set_adapter("default")
        model.save_pretrained(final_dir, selected_adapters=["default"])
    else:
        model.save_pretrained(final_dir)
    tokenizer.save_pretrained(final_dir)
    print(f"Saved final v3_grpo LoRA adapter -> {final_dir}")
    print(f"Training metrics log -> {metrics_path}")


if __name__ == "__main__":
    main()
