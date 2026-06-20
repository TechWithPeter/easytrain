"""Model + tokenizer loading: quantization, LoRA/PEFT, and the optional unsloth path.

Strategy: try the unsloth fast-path only when it is actually supported (CUDA), and
otherwise fall back to the standard transformers + PEFT pipeline that runs reliably
on ROCm and Intel XPU. Either way the caller gets back a ready-to-train model.
"""

from __future__ import annotations

import inspect
from dataclasses import dataclass, field
from typing import List, Optional

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from .backends import Backend, quantization_supported, resolve_device_map, unsloth_supported
from .utils import get_logger, human_int, is_available

logger = get_logger()

# Architecture-agnostic default. peft expands "all-linear" to every linear layer,
# so this works for Llama, Qwen, Mistral, Gemma, Phi, GPT-NeoX, etc.
DEFAULT_LORA_TARGETS = "all-linear"


@dataclass
class ModelConfig:
    model: str
    max_seq_length: int = 2048
    full_finetune: bool = False
    load_in_4bit: bool = False
    load_in_8bit: bool = False
    use_unsloth: bool = False
    gradient_checkpointing: bool = True
    device_map: Optional[str] = None
    num_gpus: int = 1
    trust_remote_code: bool = False
    attn_implementation: Optional[str] = None
    # LoRA
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    lora_targets: List[str] = field(default_factory=list)


def _bnb_config(cfg: ModelConfig, compute_dtype):
    from transformers import BitsAndBytesConfig

    if cfg.load_in_4bit:
        return BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=compute_dtype,
        )
    return BitsAndBytesConfig(load_in_8bit=True)


def _load_tokenizer(cfg: ModelConfig):
    tok = AutoTokenizer.from_pretrained(
        cfg.model, trust_remote_code=cfg.trust_remote_code, use_fast=True
    )
    if tok.pad_token is None:
        # Causal LMs frequently ship without a pad token; reuse eos for padding.
        tok.pad_token = tok.eos_token
        logger.info("Tokenizer had no pad_token; set pad_token = eos_token")
    tok.padding_side = "right"
    return tok


def _maybe_unsloth(cfg: ModelConfig, backend: Backend, dtype):
    """Return (model, tokenizer) via unsloth, or None to signal fallback."""
    if not cfg.use_unsloth:
        return None
    if not is_available("unsloth"):
        logger.warning("--use_unsloth requested but unsloth is not installed; falling back.")
        return None
    if not unsloth_supported(backend):
        logger.warning(
            "unsloth is not supported on backend '%s' (CUDA-only); falling back to "
            "transformers + PEFT.", backend.kind,
        )
        return None

    from unsloth import FastLanguageModel

    logger.info("Loading via unsloth FastLanguageModel (fast-path)")
    model, tok = FastLanguageModel.from_pretrained(
        model_name=cfg.model,
        max_seq_length=cfg.max_seq_length,
        dtype=dtype,
        load_in_4bit=cfg.load_in_4bit,
    )
    if not cfg.full_finetune:
        model = FastLanguageModel.get_peft_model(
            model,
            r=cfg.lora_r,
            lora_alpha=cfg.lora_alpha,
            lora_dropout=cfg.lora_dropout,
            target_modules=cfg.lora_targets or None,
            use_gradient_checkpointing="unsloth" if cfg.gradient_checkpointing else False,
        )
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return model, tok


def load_model_and_tokenizer(cfg: ModelConfig, backend: Backend):
    dtype = backend.recommended_dtype()

    unsloth_result = _maybe_unsloth(cfg, backend, dtype)
    if unsloth_result is not None:
        model, tok = unsloth_result
        _log_trainable(model)
        return model, tok

    tok = _load_tokenizer(cfg)

    quant_config = None
    if cfg.load_in_4bit or cfg.load_in_8bit:
        if not quantization_supported(backend):
            logger.warning(
                "Quantization requested but bitsandbytes is unreliable on backend '%s'. "
                "Disabling quantization; use LoRA + sharding instead.", backend.kind,
            )
        elif not is_available("bitsandbytes"):
            logger.warning("bitsandbytes not installed; disabling quantization.")
        else:
            quant_config = _bnb_config(cfg, dtype)
            logger.info("Quantization enabled (%s)", "4-bit nf4" if cfg.load_in_4bit else "8-bit")

    device_map = resolve_device_map(backend, cfg.device_map, cfg.num_gpus)
    logger.info("Loading model '%s' (dtype=%s, device_map=%s)", cfg.model, dtype, device_map)

    kwargs = dict(
        pretrained_model_name_or_path=cfg.model,
        device_map=device_map,
        trust_remote_code=cfg.trust_remote_code,
        low_cpu_mem_usage=True,
    )
    # transformers>=4.56 renamed torch_dtype -> dtype; support both.
    dtype_kw = "dtype" if "dtype" in inspect.signature(
        AutoModelForCausalLM.from_pretrained
    ).parameters else "torch_dtype"
    kwargs[dtype_kw] = dtype
    if quant_config is not None:
        kwargs["quantization_config"] = quant_config
    if cfg.attn_implementation:
        kwargs["attn_implementation"] = cfg.attn_implementation

    model = AutoModelForCausalLM.from_pretrained(**kwargs)
    model.config.use_cache = False  # incompatible with gradient checkpointing

    if quant_config is not None and not cfg.full_finetune:
        from peft import prepare_model_for_kbit_training

        model = prepare_model_for_kbit_training(
            model, use_gradient_checkpointing=cfg.gradient_checkpointing
        )

    if not cfg.full_finetune:
        model = _apply_lora(model, cfg)
    elif cfg.gradient_checkpointing:
        model.gradient_checkpointing_enable()

    # Enable naive model parallelism flags when the model is sharded across GPUs.
    if isinstance(device_map, str) and device_map == "auto" and backend.is_multi_gpu:
        model.is_parallelizable = True
        model.model_parallel = True

    _log_trainable(model)
    return model, tok


def _apply_lora(model, cfg: ModelConfig):
    from peft import LoraConfig, get_peft_model

    targets = cfg.lora_targets or DEFAULT_LORA_TARGETS
    lora_config = LoraConfig(
        r=cfg.lora_r,
        lora_alpha=cfg.lora_alpha,
        lora_dropout=cfg.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=targets,
    )
    logger.info("Applying LoRA (r=%d, alpha=%d, targets=%s)", cfg.lora_r, cfg.lora_alpha, targets)
    model = get_peft_model(model, lora_config)
    if cfg.gradient_checkpointing:
        model.gradient_checkpointing_enable()
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()
    return model


def _log_trainable(model):
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    pct = 100 * trainable / total if total else 0
    logger.info(
        "Parameters: %s trainable / %s total (%.2f%%)",
        human_int(trainable), human_int(total), pct,
    )
