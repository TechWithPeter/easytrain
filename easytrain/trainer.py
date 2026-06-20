"""Training orchestration built on the HuggingFace Trainer.

Kept dependency-light (no hard TRL requirement) so it runs anywhere torch runs.
"""

from __future__ import annotations

import inspect
from dataclasses import dataclass
from typing import Optional

import torch
from transformers import (
    DataCollatorForLanguageModeling,
    Trainer,
    TrainingArguments,
)

from .backends import Backend
from .utils import get_logger, is_available

logger = get_logger()


@dataclass
class TrainConfig:
    output_dir: str
    logs_dir: str
    epochs: float = 3.0
    max_steps: int = -1
    batch_size: int = 1
    gradient_accumulation_steps: int = 8
    warmup_steps: int = 0
    learning_rate: float = 2e-4
    weight_decay: float = 0.0
    lr_scheduler_type: str = "cosine"
    logging_steps: int = 10
    save_steps: int = 200
    save_total_limit: int = 3
    seed: int = 42
    optim: Optional[str] = None
    resume_from_checkpoint: Optional[str] = None
    streaming: bool = False
    bf16: Optional[bool] = None
    fp16: Optional[bool] = None


def _resolve_precision(cfg: TrainConfig, backend: Backend):
    if cfg.bf16 is None and cfg.fp16 is None:
        bf16 = backend.supports_bf16
        return bf16, (not bf16 and backend.is_gpu and backend.kind != "mps")
    return bool(cfg.bf16), bool(cfg.fp16)


def _resolve_optim(cfg: TrainConfig, backend: Backend, quantized: bool) -> str:
    if cfg.optim:
        return cfg.optim
    # Paged 8-bit optimizers need bitsandbytes; only safe to assume on CUDA/ROCm.
    if quantized and backend.kind in {"cuda", "rocm"} and is_available("bitsandbytes"):
        return "paged_adamw_8bit"
    return "adamw_torch"


def build_trainer(model, tokenizer, train_dataset, cfg: TrainConfig, backend: Backend, quantized: bool):
    bf16, fp16 = _resolve_precision(cfg, backend)
    optim = _resolve_optim(cfg, backend, quantized)

    report_to = ["tensorboard"] if is_available("tensorboard") else []

    if cfg.streaming and cfg.max_steps < 0:
        raise ValueError(
            "--streaming requires --max_steps to be set (a streamed dataset has no length)."
        )

    # DDP across multiple processes is only active under a launcher; in a plain
    # `python3 train.py` run we use a single process (model-parallel for big models).
    ta_kwargs = dict(
        output_dir=cfg.output_dir,
        logging_dir=cfg.logs_dir,
        num_train_epochs=cfg.epochs,
        max_steps=cfg.max_steps,
        per_device_train_batch_size=cfg.batch_size,
        gradient_accumulation_steps=cfg.gradient_accumulation_steps,
        warmup_steps=cfg.warmup_steps,
        learning_rate=cfg.learning_rate,
        weight_decay=cfg.weight_decay,
        lr_scheduler_type=cfg.lr_scheduler_type,
        logging_steps=cfg.logging_steps,
        save_steps=cfg.save_steps,
        save_total_limit=cfg.save_total_limit,
        save_strategy="steps",
        seed=cfg.seed,
        data_seed=cfg.seed,
        optim=optim,
        bf16=bf16,
        fp16=fp16,
        report_to=report_to,
        logging_first_step=True,
        ddp_find_unused_parameters=False,
        gradient_checkpointing=False,  # already enabled on the model where applicable
        remove_unused_columns=False,
    )
    # Only pass kwargs the installed transformers actually accepts (4.x vs 5.x drift).
    accepted = set(inspect.signature(TrainingArguments.__init__).parameters)
    dropped = [k for k in ta_kwargs if k not in accepted]
    if dropped:
        logger.debug("Dropping unsupported TrainingArguments: %s", dropped)
    args = TrainingArguments(**{k: v for k, v in ta_kwargs.items() if k in accepted})

    logger.info(
        "TrainingArguments: epochs=%s max_steps=%s bs=%s grad_accum=%s lr=%s optim=%s bf16=%s fp16=%s",
        cfg.epochs, cfg.max_steps, cfg.batch_size, cfg.gradient_accumulation_steps,
        cfg.learning_rate, optim, bf16, fp16,
    )

    collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)

    trainer_kwargs = dict(
        model=model,
        args=args,
        train_dataset=train_dataset,
        data_collator=collator,
    )
    # transformers>=4.46 renamed tokenizer -> processing_class.
    if "processing_class" in inspect.signature(Trainer.__init__).parameters:
        trainer_kwargs["processing_class"] = tokenizer
    else:
        trainer_kwargs["tokenizer"] = tokenizer

    trainer = Trainer(**trainer_kwargs)
    return trainer


def run_training(trainer, cfg: TrainConfig, tokenizer):
    logger.info("Starting training ...")
    result = trainer.train(resume_from_checkpoint=cfg.resume_from_checkpoint)

    logger.info("Training complete. Saving final model to %s", cfg.output_dir)
    trainer.save_model(cfg.output_dir)
    tokenizer.save_pretrained(cfg.output_dir)

    metrics = result.metrics
    trainer.save_metrics("train", metrics)
    trainer.save_state()
    logger.info("Saved. Final metrics: %s", metrics)
    return metrics
