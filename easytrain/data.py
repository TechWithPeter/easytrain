"""Dataset loading, schema auto-detection, formatting and tokenization.

Supports any dataset on the HuggingFace Hub. Large datasets are handled either by
Arrow memory-mapping (default) or true streaming (``--streaming``) so the dataset
never has to fit in RAM.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, List, Optional

from datasets import load_dataset

from .utils import get_logger

logger = get_logger()

# Column groups we know how to turn into a single training string, in priority order.
_CHAT_COLS = ("messages", "conversations", "conversation")
_ALPACA_COLS = ("instruction", "output")
_PROMPT_COMPLETION = ("prompt", "completion")
_PROMPT_RESPONSE = ("prompt", "response")
_PLAIN_TEXT = ("text", "content", "document", "body")


@dataclass
class DataConfig:
    dataset: str
    split: str = "train"
    config_name: Optional[str] = None
    text_field: Optional[str] = None
    system_prompt: Optional[str] = None
    max_seq_length: int = 2048
    streaming: bool = False
    num_proc: Optional[int] = None
    shuffle_buffer: int = 10_000
    seed: int = 42


def _first_present(columns, candidates):
    return next((c for c in candidates if c in columns), None)


def _prepend_system(system: Optional[str], text: str) -> str:
    """Prepend a system-prompt block to a flat (non-chat) training string."""
    if not system:
        return text
    return f"### System:\n{system}\n\n{text}"


def _build_formatter(
    columns: List[str], tokenizer, text_field: Optional[str], system: Optional[str] = None
) -> Callable:
    """Return a function mapping one example -> {"text": str} based on detected schema."""

    if system:
        logger.info("Using system prompt: %r", system)

    if text_field:
        if text_field not in columns:
            raise ValueError(
                f"--text_field='{text_field}' not in dataset columns {columns}"
            )
        logger.info("Using explicit text field: '%s'", text_field)
        return lambda ex: {"text": _prepend_system(system, ex[text_field] or "")}

    chat_col = _first_present(columns, _CHAT_COLS)
    if chat_col is not None and getattr(tokenizer, "chat_template", None):
        logger.info("Detected chat dataset (column '%s'); using tokenizer chat template", chat_col)

        def fmt_chat(ex):
            msgs = ex[chat_col]
            # Normalize ShareGPT-style {"from","value"} to {"role","content"}.
            norm = []
            for m in msgs:
                if "role" in m and "content" in m:
                    norm.append({"role": m["role"], "content": m["content"]})
                else:
                    role = m.get("from", "user")
                    role = {"human": "user", "gpt": "assistant"}.get(role, role)
                    norm.append({"role": role, "content": m.get("value", "")})
            # Inject a system message unless the conversation already starts with one.
            if system and not (norm and norm[0]["role"] == "system"):
                norm.insert(0, {"role": "system", "content": system})
            text = tokenizer.apply_chat_template(norm, tokenize=False, add_generation_prompt=False)
            return {"text": text}

        return fmt_chat

    if all(c in columns for c in _ALPACA_COLS):
        logger.info("Detected instruction dataset (instruction/input/output)")

        def fmt_alpaca(ex):
            instr = ex.get("instruction", "") or ""
            inp = ex.get("input", "") or ""
            out = ex.get("output", "") or ""
            if inp.strip():
                text = (
                    f"### Instruction:\n{instr}\n\n### Input:\n{inp}\n\n### Response:\n{out}"
                )
            else:
                text = f"### Instruction:\n{instr}\n\n### Response:\n{out}"
            return {"text": _prepend_system(system, text)}

        return fmt_alpaca

    for a, b in (_PROMPT_COMPLETION, _PROMPT_RESPONSE):
        if a in columns and b in columns:
            logger.info("Detected %s/%s dataset", a, b)
            return lambda ex, a=a, b=b: {
                "text": _prepend_system(system, f"{ex[a] or ''}{ex[b] or ''}")
            }

    plain = _first_present(columns, _PLAIN_TEXT)
    if plain is not None:
        logger.info("Detected plain-text dataset (column '%s')", plain)
        return lambda ex, plain=plain: {"text": _prepend_system(system, ex[plain] or "")}

    raise ValueError(
        "Could not auto-detect a text schema for this dataset. "
        f"Columns are {columns}. Pass --text_field=<column> to select one explicitly."
    )


def load_and_prepare(cfg: DataConfig, tokenizer):
    """Load, format and tokenize a dataset; returns a (possibly Iterable) HF dataset.

    Output examples have ``input_ids`` and ``attention_mask``; labels are added by the
    data collator at training time.
    """
    logger.info(
        "Loading dataset '%s' (split=%s, config=%s, streaming=%s)",
        cfg.dataset, cfg.split, cfg.config_name, cfg.streaming,
    )
    ds = load_dataset(
        cfg.dataset,
        cfg.config_name,
        split=cfg.split,
        streaming=cfg.streaming,
    )

    columns = list(ds.features.keys()) if ds.features else list(next(iter(ds)).keys())
    formatter = _build_formatter(columns, tokenizer, cfg.text_field, cfg.system_prompt)

    def tokenize(batch_text):
        out = tokenizer(
            batch_text["text"],
            truncation=True,
            max_length=cfg.max_seq_length,
            padding=False,
        )
        return out

    # 1) format -> {"text"}   2) tokenize -> {"input_ids","attention_mask"}
    if cfg.streaming:
        ds = ds.map(formatter)
        ds = ds.map(tokenize, batched=True, remove_columns=ds.column_names or columns)
        if cfg.shuffle_buffer > 0:
            ds = ds.shuffle(seed=cfg.seed, buffer_size=cfg.shuffle_buffer)
    else:
        ds = ds.map(formatter, num_proc=cfg.num_proc, desc="formatting")
        ds = ds.map(
            tokenize,
            batched=True,
            num_proc=cfg.num_proc,
            remove_columns=ds.column_names,
            desc="tokenizing",
        )
        ds = ds.shuffle(seed=cfg.seed)
        logger.info("Prepared %s examples", f"{len(ds):,}")

    return ds
