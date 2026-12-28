"""Assistant-masked LoRA SFT cold-start trainer for ShopSearch-Agent (v2_sft)."""

from __future__ import annotations

import argparse
import json
import math
import random
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from shopsearch_agent.sandbox.tools import SandboxToolkit
from shopsearch_agent.train.masking import (
    assert_no_double_encoded_tool_args,
    tokenize_chat_with_assistant_mask,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run assistant-only masked LoRA SFT cold-start training on Colab GPU."
    )
    parser.add_argument("--model", default="Qwen/Qwen2.5-3B-Instruct", help="Base HuggingFace model.")
    parser.add_argument("--train-file", required=True, help="Path to sft_train.jsonl.")
    parser.add_argument("--val-file", default="", help="Optional path to sft_val.jsonl.")
    parser.add_argument("--output-dir", required=True, help="Directory to save LoRA adapter & metrics.")
    parser.add_argument("--epochs", type=int, default=3, help="Number of training epochs.")
    parser.add_argument("--lr", type=float, default=2e-4, help="Peak learning rate.")
    parser.add_argument("--batch-size", type=int, default=1, help="Micro-batch size per step.")
    parser.add_argument("--grad-accum", type=int, default=8, help="Gradient accumulation steps.")
    parser.add_argument("--max-length", type=int, default=6144, help="Max token length.")
    parser.add_argument("--lora-r", type=int, default=16, help="LoRA rank.")
    parser.add_argument("--lora-alpha", type=int, default=32, help="LoRA alpha.")
    parser.add_argument("--lora-dropout", type=float, default=0.05, help="LoRA dropout.")
    parser.add_argument("--warmup-ratio", type=float, default=0.05, help="Cosine warmup ratio.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument(
        "--gradient-checkpointing",
        choices=["auto", "true", "false"],
        default="auto",
        help="Enable gradient checkpointing ('auto' disables it on >=65GB GPUs like A100-80GB/H100 for faster BF16 SFT).",
    )
    parser.add_argument(
        "--load-in-4bit",
        choices=["auto", "true", "false"],
        default="auto",
        help="Enable NF4 4-bit QLoRA ('auto' turns it on for <20GB GPUs like Tesla T4).",
    )
    parser.add_argument(
        "--save-merged-dir",
        default="",
        help="Optional directory to also save merged full weights.",
    )
    return parser.parse_args()


def _load_jsonl(path: Path) -> list[dict]:
    items: list[dict] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                items.append(json.loads(line))
    return items


def main() -> None:
    args = parse_args()

    # Lazy-import GPU dependencies so `--help` works on CPU-only dev machines
    import torch
    import torch.nn.functional as F
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        BitsAndBytesConfig,
        get_cosine_schedule_with_warmup,
    )

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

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

    if args.gradient_checkpointing == "auto":
        use_grad_ckpt = not (not use_4bit and vram_gb >= 65.0)
    else:
        use_grad_ckpt = args.gradient_checkpointing == "true"

    print(
        f"=== Loading tokenizer & model: {args.model} | dtype={compute_dtype} | "
        f"load_in_4bit={use_4bit} | grad_ckpt={use_grad_ckpt} | vram={vram_gb:.1f}GB | device={device} ==="
    )
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=False)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    tool_schemas = SandboxToolkit.get_openai_tool_schemas()
    train_raw = _load_jsonl(Path(args.train_file))
    val_raw = _load_jsonl(Path(args.val_file)) if args.val_file and Path(args.val_file).exists() else []

    if train_raw:
        rendered_preview = assert_no_double_encoded_tool_args(
            tokenizer, train_raw[0]["messages"], tools=tool_schemas
        )
        tc_match = re.search(
            r"<tool_call>\s*\{.*?\}\s*</tool_call>", rendered_preview, flags=re.DOTALL
        )
        if tc_match:
            print(f"Template sanity check OK. First tool_call:\n{tc_match.group(0)}")
        else:
            print("Template sanity check OK (no JSON <tool_call> block in first sample).")

    print(f"Tokenizing with assistant-only observation masking: train={len(train_raw)}, val={len(val_raw)}")
    train_ds = [
        tokenize_chat_with_assistant_mask(
            tokenizer, rec["messages"], tools=tool_schemas, max_length=args.max_length
        )
        for rec in train_raw
    ]
    train_ds = [x for x in train_ds if any(m == 1 for m in x["assistant_mask"])]
    val_ds = [
        tokenize_chat_with_assistant_mask(
            tokenizer, rec["messages"], tools=tool_schemas, max_length=args.max_length
        )
        for rec in val_raw
    ]
    val_ds = [x for x in val_ds if any(m == 1 for m in x["assistant_mask"])]

    total_tok = sum(len(x["input_ids"]) for x in train_ds)
    asst_tok = sum(sum(x["assistant_mask"]) for x in train_ds)
    print(
        f"Masked stats: kept_train={len(train_ds)}, total_tokens={total_tok}, "
        f"assistant_tokens={asst_tok} ({asst_tok / max(1, total_tok) * 100:.1f}% trained)"
    )

    load_kwargs: dict = {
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

    model = AutoModelForCausalLM.from_pretrained(args.model, **load_kwargs)
    model.config.use_cache = False
    if use_4bit:
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=use_grad_ckpt)
    elif use_grad_ckpt:
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()
    else:
        model.enable_input_require_grads()

    def _compute_masked_ce_loss(in_ids: torch.Tensor, attn: torch.Tensor, lbls: torch.Tensor) -> torch.Tensor:
        """Project lm_head ONLY on valid assistant tokens (cuts 6K logits VRAM by ~90%)."""
        base = model.get_base_model() if hasattr(model, "get_base_model") else model
        lm_head = model.get_output_embeddings()
        if hasattr(base, "model") and lm_head is not None:
            hidden = base.model(input_ids=in_ids, attention_mask=attn).last_hidden_state
            shift_hidden = hidden[:, :-1, :]
            shift_labels = lbls[:, 1:]
            valid = shift_labels != -100
            if valid.any():
                active_logits = lm_head(shift_hidden[valid]).float()
                return F.cross_entropy(active_logits, shift_labels[valid])
        return model(input_ids=in_ids, attention_mask=attn, labels=lbls).loss

    lora_cfg = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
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
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    # Use 8-bit AdamW if bitsandbytes is available to save VRAM
    try:
        import bitsandbytes as bnb  # noqa: F401
        from bitsandbytes.optim import PagedAdamW8bit

        optimizer = PagedAdamW8bit(
            [p for p in model.parameters() if p.requires_grad],
            lr=args.lr,
            weight_decay=0.01,
        )
        optim_name = "PagedAdamW8bit"
    except Exception:
        optimizer = torch.optim.AdamW(
            [p for p in model.parameters() if p.requires_grad],
            lr=args.lr,
            weight_decay=0.01,
        )
        optim_name = "AdamW"

    steps_per_epoch = math.ceil(len(train_ds) / max(1, args.batch_size * args.grad_accum))
    total_opt_steps = max(1, steps_per_epoch * args.epochs)
    warmup_steps = int(total_opt_steps * args.warmup_ratio)
    scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_opt_steps)

    def _collate(batch: list[dict[str, list[int]]]):
        max_len = max(len(x["input_ids"]) for x in batch)
        pad_id = tokenizer.pad_token_id
        in_ids, attn, lbls = [], [], []
        for x in batch:
            pad_len = max_len - len(x["input_ids"])
            in_ids.append(x["input_ids"] + [pad_id] * pad_len)
            attn.append(x["attention_mask"] + [0] * pad_len)
            lbls.append(x["labels"] + [-100] * pad_len)
        return (
            torch.tensor(in_ids, dtype=torch.long, device=device),
            torch.tensor(attn, dtype=torch.long, device=device),
            torch.tensor(lbls, dtype=torch.long, device=device),
        )

    def _eval_loss() -> float | None:
        if not val_ds:
            return None
        model.eval()
        losses = []
        with torch.no_grad():
            for i in range(0, len(val_ds), args.batch_size):
                in_ids, attn, lbls = _collate(val_ds[i : i + args.batch_size])
                with torch.amp.autocast("cuda", dtype=compute_dtype, enabled=(device.type == "cuda")):
                    loss = _compute_masked_ce_loss(in_ids, attn, lbls)
                losses.append(float(loss.item()))
        model.train()
        return round(sum(losses) / max(1, len(losses)), 4)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda" and not use_bf16))
    history: list[dict] = []
    t_start = time.time()
    global_step = 0
    best_val = float("inf")

    model.train()
    for epoch in range(1, args.epochs + 1):
        rng = random.Random(args.seed + epoch)
        indices = list(range(len(train_ds)))
        rng.shuffle(indices)
        epoch_losses: list[float] = []
        optimizer.zero_grad(set_to_none=True)

        micro_count = 0
        for i in range(0, len(indices), args.batch_size):
            batch_items = [train_ds[idx] for idx in indices[i : i + args.batch_size]]
            in_ids, attn, lbls = _collate(batch_items)
            with torch.amp.autocast("cuda", dtype=compute_dtype, enabled=(device.type == "cuda")):
                loss = _compute_masked_ce_loss(in_ids, attn, lbls)
            scaler.scale(loss / args.grad_accum).backward()
            epoch_losses.append(float(loss.item()))
            micro_count += 1

            is_boundary = (micro_count % args.grad_accum == 0) or (i + args.batch_size >= len(indices))
            if is_boundary:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1

        train_loss = round(sum(epoch_losses) / max(1, len(epoch_losses)), 4)
        val_loss = _eval_loss()
        cur_lr = float(scheduler.get_last_lr()[0])
        elapsed = round(time.time() - t_start, 1)
        rec = {
            "epoch": epoch,
            "global_step": global_step,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "lr": round(cur_lr, 8),
            "elapsed_sec": elapsed,
        }
        history.append(rec)
        print(f"[Epoch {epoch}/{args.epochs}] train_loss={train_loss:.4f} val_loss={val_loss} lr={cur_lr:.2e} elapsed={elapsed}s", flush=True)

        if val_loss is not None and val_loss < best_val:
            best_val = val_loss
            model.save_pretrained(out_dir)
            tokenizer.save_pretrained(out_dir)

    if not val_ds or best_val == float("inf"):
        model.save_pretrained(out_dir)
        tokenizer.save_pretrained(out_dir)

    metrics = {
        "model": args.model,
        "optimizer": optim_name,
        "load_in_4bit": use_4bit,
        "dtype": str(compute_dtype),
        "epochs": args.epochs,
        "lr": args.lr,
        "lora_r": args.lora_r,
        "lora_alpha": args.lora_alpha,
        "train_samples": len(train_ds),
        "val_samples": len(val_ds),
        "total_tokens": total_tok,
        "assistant_tokens_ratio": round(asst_tok / max(1, total_tok), 4),
        "best_val_loss": None if best_val == float("inf") else round(best_val, 4),
        "history": history,
    }
    (out_dir / "train_metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"Saved v2_sft LoRA adapter & train_metrics.json -> {out_dir}")

    if args.save_merged_dir:
        merged_dir = Path(args.save_merged_dir)
        merged_dir.mkdir(parents=True, exist_ok=True)
        print(f"Merging LoRA into base model -> {merged_dir} ...")
        merged = model.merge_and_unload()
        merged.save_pretrained(merged_dir)
        tokenizer.save_pretrained(merged_dir)


if __name__ == "__main__":
    main()
