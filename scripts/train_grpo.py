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
from shopsearch_agent.agent.parser import extract_xml_tool_calls
from shopsearch_agent.agent.runner import AgentRunner
from shopsearch_agent.eval.tasks import load_tasks_jsonl
from shopsearch_agent.sandbox.schema import init_db
from shopsearch_agent.sandbox.tools import SandboxToolkit
from shopsearch_agent.train.grpo_core import (
    append_metrics_jsonl,
    compute_group_advantages,
    select_curriculum_tasks,
)
from shopsearch_agent.train.masking import tokenize_chat_with_assistant_mask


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
    parser.add_argument("--clip-eps", type=float, default=0.2, help="PPO/GRPO clip epsilon.")
    parser.add_argument("--kl-beta", type=float, default=0.04, help="Schulman k3 KL penalty weight.")
    parser.add_argument("--mu", type=int, default=1, help="Inner PPO update epochs per rollout batch.")
    parser.add_argument("--save-every", type=int, default=10, help="Save LoRA checkpoint every N steps.")
    parser.add_argument("--prompt-version", choices=["v0", "v1"], default="v1", help="Prompt version.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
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
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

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
    use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    dtype = torch.bfloat16 if use_bf16 else (torch.float16 if torch.cuda.is_available() else torch.float32)

    print(f"=== Loading model={args.base_model} | init_lora={args.init_lora or 'None'} | dtype={dtype} ===")
    tokenizer = AutoTokenizer.from_pretrained(
        args.init_lora if args.init_lora else args.base_model,
        trust_remote_code=False,
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    base_model = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        torch_dtype=dtype,
        device_map="auto" if torch.cuda.is_available() else None,
        trust_remote_code=False,
    )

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
        """In-process ChatClient wrapping HF `model.generate` for online GRPO rollouts."""

        def chat(
            self,
            messages: list[dict[str, Any]],
            tools: list[dict[str, Any]] | None = None,
            temperature: float | None = None,
            max_tokens: int | None = None,
        ) -> LLMResponse:
            t0 = time.perf_counter()
            kwargs: dict[str, Any] = {
                "tokenize": True,
                "add_generation_prompt": True,
                "return_tensors": "pt",
            }
            if tools:
                kwargs["tools"] = tools
            encoded = tokenizer.apply_chat_template(messages, **kwargs)
            if isinstance(encoded, dict) or hasattr(encoded, "keys"):
                input_ids = encoded["input_ids"].to(device)
            else:
                input_ids = encoded.to(device)

            prompt_len = int(input_ids.shape[1])
            temp = args.temperature if temperature is None else float(temperature)
            gen_kwargs: dict[str, Any] = {
                "max_new_tokens": int(max_tokens or args.max_new_tokens),
                "pad_token_id": tokenizer.pad_token_id,
                "eos_token_id": tokenizer.eos_token_id,
                "do_sample": temp > 0.0,
            }
            if temp > 0.0:
                gen_kwargs["temperature"] = temp
                gen_kwargs["top_p"] = 0.95

            with torch.no_grad():
                out_ids = model.generate(input_ids=input_ids, **gen_kwargs)
            gen_ids = out_ids[0, prompt_len:]
            text = tokenizer.decode(gen_ids, skip_special_tokens=True)
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

            tool_calls = extract_xml_tool_calls(text) if tools else []
            # Keep content empty when tool_calls extracted so apply_chat_template won't duplicate XML
            clean_content = "" if tool_calls else text
            return LLMResponse(
                content=clean_content,
                tool_calls=tool_calls,
                prompt_tokens=prompt_len,
                completion_tokens=int(gen_ids.shape[0]),
                total_tokens=prompt_len + int(gen_ids.shape[0]),
                latency_ms=latency_ms,
            )

    def _seq_token_logps(encoded_item: dict[str, list[int]]) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute shifted per-token logprobs & float mask (assistant tokens only)."""
        in_ids = torch.tensor([encoded_item["input_ids"]], dtype=torch.long, device=device)
        attn = torch.tensor([encoded_item["attention_mask"]], dtype=torch.long, device=device)
        asst_mask = torch.tensor([encoded_item["assistant_mask"]], dtype=torch.float32, device=device)
        logits = model(input_ids=in_ids, attention_mask=attn).logits
        shift_logits = logits[:, :-1, :].float()
        shift_targets = in_ids[:, 1:]
        shift_mask = asst_mask[:, 1:]
        log_probs = F.log_softmax(shift_logits, dim=-1).gather(
            -1, shift_targets.unsqueeze(-1)
        ).squeeze(-1)
        return log_probs[0], shift_mask[0]

    tool_schemas = SandboxToolkit.get_openai_tool_schemas()
    runner = AgentRunner(
        client=LocalHFChatClient(),
        model_name="grpo_policy",
        prompt_version=args.prompt_version,
        policy_name="v3_grpo",
        max_turns=args.max_turns,
        temperature=args.temperature,
        max_tokens=args.max_new_tokens,
        max_tool_output_chars=args.max_tool_output_chars,
        max_tool_calls_per_turn=4,
    )

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = out_dir / "grpo_metrics.jsonl"
    conn = init_db(db_path)
    rng = random.Random(args.seed)

    print(
        f"=== Starting Online GRPO: steps={args.steps} batch={args.batch_size} "
        f"G={args.group_size} optim={optim_name} kl_beta={args.kl_beta} lr={args.lr} ==="
    )
    t_start = time.time()

    try:
        for step in range(1, args.steps + 1):
            batch_tasks = select_curriculum_tasks(tasks, args.batch_size, rng)

            # 1. Rollout phase (eval mode + KV cache ON)
            model.eval()
            model.config.use_cache = True
            if has_ref_adapter:
                model.set_adapter("default")

            all_rewards: list[float] = []
            all_passed: list[bool] = []
            all_calls: list[int] = []
            active_items: list[dict[str, Any]] = []
            active_groups = 0
            skipped_zero_var = 0

            for task in batch_tasks:
                group_trajs = []
                group_rewards: list[float] = []
                for g in range(args.group_size):
                    traj = runner.run_episode(conn, task, trial_idx=g)
                    r = float(traj.verification.get("reward", 0.0))
                    p = bool(traj.verification.get("passed", False))
                    group_trajs.append(traj)
                    group_rewards.append(r)
                    all_rewards.append(r)
                    all_passed.append(p)
                    all_calls.append(int(traj.metrics.get("num_tool_calls", len(traj.tool_calls))))

                advs, is_zero = compute_group_advantages(group_rewards)
                if is_zero:
                    skipped_zero_var += 1
                    continue
                active_groups += 1
                for traj, adv in zip(group_trajs, advs):
                    enc = tokenize_chat_with_assistant_mask(
                        tokenizer, traj.messages, tools=tool_schemas, max_length=args.max_length
                    )
                    if sum(enc["assistant_mask"][1:]) == 0:
                        continue
                    active_items.append({"enc": enc, "adv": float(adv)})

            step_loss = 0.0
            step_kl = 0.0
            if active_items:
                # 2. Precompute detached old_logps & ref_logps (zero extra base VRAM!)
                with torch.no_grad():
                    if has_ref_adapter:
                        model.set_adapter("default")
                    for item in active_items:
                        old_lp, mask_t = _seq_token_logps(item["enc"])
                        item["old_lp"] = old_lp.detach()
                        item["mask_t"] = mask_t.detach()

                    if has_ref_adapter:
                        model.set_adapter("ref")
                        for item in active_items:
                            ref_lp, _ = _seq_token_logps(item["enc"])
                            item["ref_lp"] = ref_lp.detach()
                        model.set_adapter("default")
                    else:
                        with model.disable_adapter():
                            for item in active_items:
                                ref_lp, _ = _seq_token_logps(item["enc"])
                                item["ref_lp"] = ref_lp.detach()

                # 3. Policy update phase (train mode + gradient checkpointing ON)
                model.config.use_cache = False
                model.gradient_checkpointing_enable()
                model.train()

                n_active = len(active_items)
                loss_vals: list[float] = []
                kl_vals: list[float] = []
                for _ in range(max(1, args.mu)):
                    optimizer.zero_grad(set_to_none=True)
                    for item in active_items:
                        new_lp, _ = _seq_token_logps(item["enc"])
                        mask_t = item["mask_t"]
                        denom = mask_t.sum().clamp(min=1.0)
                        log_ratio = torch.clamp(new_lp - item["old_lp"], -20.0, 20.0)
                        ratio = torch.exp(log_ratio)
                        clipped = torch.clamp(ratio, 1.0 - args.clip_eps, 1.0 + args.clip_eps)
                        adv = item["adv"]
                        surr1 = ratio * adv
                        surr2 = clipped * adv
                        delta = torch.clamp(item["ref_lp"] - new_lp, -20.0, 20.0)
                        kl = torch.exp(delta) - delta - 1.0
                        tok_loss = -torch.minimum(surr1, surr2) + args.kl_beta * kl
                        traj_loss = (tok_loss * mask_t).sum() / denom
                        traj_kl = (kl * mask_t).sum() / denom
                        (traj_loss / n_active).backward()
                        loss_vals.append(float(traj_loss.item()))
                        kl_vals.append(float(traj_kl.item()))
                    torch.nn.utils.clip_grad_norm_(
                        [p for p in model.parameters() if p.requires_grad], 1.0
                    )
                    optimizer.step()

                model.gradient_checkpointing_disable()
                step_loss = sum(loss_vals) / max(1, len(loss_vals))
                step_kl = sum(kl_vals) / max(1, len(kl_vals))

            rec = {
                "step": step,
                "reward_mean": round(sum(all_rewards) / max(1, len(all_rewards)), 4),
                "pass_rate": round(sum(1 for x in all_passed if x) / max(1, len(all_passed)), 4),
                "avg_tool_calls": round(sum(all_calls) / max(1, len(all_calls)), 2),
                "active_groups": active_groups,
                "skipped_zero_var_groups": skipped_zero_var,
                "loss": round(step_loss, 5),
                "kl": round(step_kl, 5),
                "elapsed_sec": round(time.time() - t_start, 1),
            }
            append_metrics_jsonl(rec, metrics_path)
            print(
                f"[GRPO {step}/{args.steps}] reward={rec['reward_mean']:.4f} "
                f"pass={rec['pass_rate'] * 100:.1f}% calls={rec['avg_tool_calls']:.2f} "
                f"active_g={active_groups}/{len(batch_tasks)} loss={rec['loss']:.4f} "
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
