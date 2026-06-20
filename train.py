#!/usr/bin/env python3
"""easytrain entry point.

Example:
    python3 train.py --model='meta-llama/Llama-3.2-1B' \
        --dataset='yahma/alpaca-cleaned' --epochs=3 \
        --gradient_accumulation_steps=500 --warmup_steps=100 \
        --logs_dir=./logs --output_dir=./output
"""

from __future__ import annotations

import os
import sys

# Make the package importable when run as `python3 train.py` from any cwd.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from easytrain.cli import parse_args
from easytrain.utils import setup_logging


def main(argv=None) -> int:
    args = parse_args(argv)
    logger = setup_logging(args.logs_dir)

    # Imports after logging is configured so backend banners are captured to file.
    from easytrain.backends import detect_backend
    from easytrain.data import DataConfig, load_and_prepare
    from easytrain.modeling import ModelConfig, load_model_and_tokenizer
    from easytrain.trainer import TrainConfig, build_trainer, run_training

    logger.info("easytrain starting")
    backend = detect_backend()
    logger.info("Hardware: %s", backend.summary())
    if backend.kind == "cpu":
        logger.warning("No GPU detected — training on CPU will be extremely slow.")

    num_gpus = args.gpus if args.gpus else max(backend.device_count, 1)
    if args.gpus and args.gpus > backend.device_count:
        logger.warning("Requested %d GPUs but only %d available.", args.gpus, backend.device_count)
        num_gpus = backend.device_count

    # --- model + tokenizer ---
    model_cfg = ModelConfig(
        model=args.model,
        max_seq_length=args.max_seq_length,
        full_finetune=args.full_finetune,
        load_in_4bit=args.load_in_4bit,
        load_in_8bit=args.load_in_8bit,
        use_unsloth=args.use_unsloth,
        gradient_checkpointing=args.gradient_checkpointing,
        device_map=args.device_map,
        num_gpus=num_gpus,
        trust_remote_code=args.trust_remote_code,
        attn_implementation=args.attn_implementation,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        lora_targets=args.lora_targets or [],
    )
    model, tokenizer = load_model_and_tokenizer(model_cfg, backend)
    quantized = args.load_in_4bit or args.load_in_8bit

    # --- data ---
    data_cfg = DataConfig(
        dataset=args.dataset,
        split=args.dataset_split,
        config_name=args.dataset_config,
        text_field=args.text_field,
        system_prompt=args.system_prompt or None,
        max_seq_length=args.max_seq_length,
        streaming=args.streaming,
        num_proc=args.num_proc,
        shuffle_buffer=args.shuffle_buffer,
        seed=args.seed,
    )
    train_dataset = load_and_prepare(data_cfg, tokenizer)

    # --- train ---
    train_cfg = TrainConfig(
        output_dir=args.output_dir,
        logs_dir=args.logs_dir,
        epochs=args.epochs,
        max_steps=args.max_steps,
        batch_size=args.batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        warmup_steps=args.warmup_steps,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        lr_scheduler_type=args.lr_scheduler_type,
        logging_steps=args.logging_steps,
        save_steps=args.save_steps,
        save_total_limit=args.save_total_limit,
        seed=args.seed,
        optim=args.optim,
        resume_from_checkpoint=args.resume_from_checkpoint,
        streaming=args.streaming,
        bf16=args.bf16,
        fp16=args.fp16,
    )
    trainer = build_trainer(model, tokenizer, train_dataset, train_cfg, backend, quantized)
    run_training(trainer, train_cfg, tokenizer)

    logger.info("Done. Model + tokenizer saved to %s", args.output_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
