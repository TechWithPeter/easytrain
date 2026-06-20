"""Argument parsing for the easytrain CLI."""

from __future__ import annotations

import argparse


def _bool_pair(parser, name, dest, help_text):
    """Add --flag / --no-flag with a default of None (meaning 'auto')."""
    group = parser.add_mutually_exclusive_group()
    group.add_argument(f"--{name}", dest=dest, action="store_true", default=None, help=help_text)
    group.add_argument(f"--no-{name}", dest=dest, action="store_false", help=f"disable {name}")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="train.py",
        description="easytrain — speedy, reliable finetuning for open-source text-gen LLMs.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # --- core (the documented interface) ---
    p.add_argument("--model", required=True, help="HF model name or local path.")
    p.add_argument("--dataset", required=True, help="HF Hub dataset name or local path.")
    p.add_argument("--epochs", type=float, default=3.0, help="Number of training epochs.")
    p.add_argument("--gradient_accumulation_steps", type=int, default=8)
    p.add_argument("--warmup_steps", type=int, default=0)
    p.add_argument("--logs_dir", default="./logs", help="Directory for logs + tensorboard.")
    p.add_argument("--output_dir", default="./output", help="Directory for checkpoints/model.")

    # --- dataset ---
    d = p.add_argument_group("dataset")
    d.add_argument("--dataset_split", default="train")
    d.add_argument("--dataset_config", default=None, help="Dataset config/subset name.")
    d.add_argument("--text_field", default=None, help="Force a specific text column.")
    d.add_argument("--system_prompt", default="You are an AI assistant",
                   help="System prompt prepended to every example. Pass '' to disable.")
    d.add_argument("--streaming", action="store_true", help="Stream the dataset (huge datasets).")
    d.add_argument("--shuffle_buffer", type=int, default=10_000, help="Shuffle buffer for streaming.")
    d.add_argument("--num_proc", type=int, default=None, help="Processes for dataset map().")

    # --- training ---
    t = p.add_argument_group("training")
    t.add_argument("--batch_size", type=int, default=1, help="Per-device train batch size.")
    t.add_argument("--max_steps", type=int, default=-1, help="Override epochs (required for --streaming).")
    t.add_argument("--learning_rate", type=float, default=2e-4)
    t.add_argument("--weight_decay", type=float, default=0.0)
    t.add_argument("--lr_scheduler_type", default="cosine")
    t.add_argument("--max_seq_length", type=int, default=2048)
    t.add_argument("--logging_steps", type=int, default=10)
    t.add_argument("--save_steps", type=int, default=200)
    t.add_argument("--save_total_limit", type=int, default=3)
    t.add_argument("--seed", type=int, default=42)
    t.add_argument("--optim", default=None, help="Optimizer (default: auto).")
    t.add_argument("--resume", dest="resume_from_checkpoint", default=None,
                   help="Path to a checkpoint, or 'true' to auto-resume from output_dir.")
    _bool_pair(t, "bf16", "bf16", "Use bfloat16 (default: auto by hardware).")
    _bool_pair(t, "fp16", "fp16", "Use float16 (default: auto by hardware).")
    _bool_pair(t, "gradient_checkpointing", "gradient_checkpointing",
               "Trade compute for memory (default: on).")

    # --- model / peft / quantization ---
    m = p.add_argument_group("model")
    m.add_argument("--full_finetune", action="store_true", help="Train all weights (no LoRA).")
    m.add_argument("--lora_r", type=int, default=16)
    m.add_argument("--lora_alpha", type=int, default=32)
    m.add_argument("--lora_dropout", type=float, default=0.05)
    m.add_argument("--lora_targets", nargs="*", default=None,
                   help="LoRA target module names (default: all-linear).")
    m.add_argument("--load_in_4bit", action="store_true", help="4-bit quantization (bitsandbytes).")
    m.add_argument("--load_in_8bit", action="store_true", help="8-bit quantization (bitsandbytes).")
    m.add_argument("--use_unsloth", action="store_true", help="Use unsloth fast-path when supported.")
    m.add_argument("--trust_remote_code", action="store_true")
    m.add_argument("--attn_implementation", default=None,
                   help="e.g. flash_attention_2, sdpa, eager.")

    # --- hardware ---
    h = p.add_argument_group("hardware")
    h.add_argument("--device_map", default=None,
                   help="'auto' (shard across GPUs), 'single', or explicit map.")
    h.add_argument("--gpus", type=int, default=None, help="Number of GPUs to use (default: all).")

    return p


def parse_args(argv=None) -> argparse.Namespace:
    args = build_parser().parse_args(argv)
    if args.resume_from_checkpoint == "true":
        args.resume_from_checkpoint = True
    if args.gradient_checkpointing is None:
        args.gradient_checkpointing = True
    return args
