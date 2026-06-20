# easytrain

A speedy, reliable framework for finetuning open-source text-generation LLMs.

Built on **PyTorch**, **HuggingFace Transformers**, **Datasets** and **PEFT**, with an
optional **unsloth** fast-path and optional **bitsandbytes** quantization. Runs on:

- ✅ NVIDIA CUDA
- ✅ AMD ROCm (incl. dual-GPU)
- ✅ Intel XPU
- ✅ CPU (slow, for smoke-testing)

It is designed so you can finetune **any** text-gen model from the Hub regardless of
parameter count (via LoRA + multi-GPU sharding + optional quantization) on **any**
dataset regardless of size (via Arrow memory-mapping or true streaming).

## Quickstart

```bash
# 1) Install the torch build for YOUR accelerator first (see requirements.txt), then:
pip install -r requirements.txt

# 2) Train
python3 train.py \
    --model='meta-llama/Llama-3.2-1B' \
    --dataset='yahma/alpaca-cleaned' \
    --epochs=3 \
    --gradient_accumulation_steps=500 \
    --warmup_steps=100 \
    --logs_dir=./logs \
    --output_dir=./output
```

LoRA is the default (memory-efficient, fast). The result in `./output` is a LoRA
adapter + tokenizer; use `--full_finetune` to train all weights instead.

## How it scales

| Goal | Mechanism | Flag |
|------|-----------|------|
| Big models that don't fit on one GPU | shard across all GPUs | `--device_map auto` (default for multi-GPU) |
| Fit even bigger models | 4/8-bit quantization | `--load_in_4bit` / `--load_in_8bit` |
| Train cheaply | LoRA adapters | default (use `--full_finetune` to disable) |
| Datasets bigger than RAM | streaming | `--streaming --max_steps N` |
| Save VRAM | gradient checkpointing | on by default (`--no-gradient_checkpointing`) |
| Maximum speed (CUDA) | unsloth kernels | `--use_unsloth` |

## Dataset auto-detection

easytrain inspects the dataset columns and formats automatically:

- **Chat**: `messages` / `conversations` (ShareGPT or OpenAI style) → tokenizer chat template
- **Instruction**: `instruction` / `input` / `output` (Alpaca style)
- **Prompt/Completion**: `prompt` + `completion` / `response`
- **Plain text**: `text` / `content` / `document` / `body`

Override with `--text_field <column>` for anything non-standard.

## Notes for AMD ROCm / Intel XPU

`unsloth` and `bitsandbytes` are CUDA-first. On ROCm/XPU, easytrain detects this and
**falls back gracefully** to the standard transformers + PEFT pipeline — your training
still runs; you just don't get those specific accelerations. The recommended config on
ROCm/Intel is LoRA + bf16 + (for large models) `--device_map auto`.

## Monitoring

```bash
tensorboard --logdir ./logs
```

Plain-text logs are also written to `./logs/easytrain-<timestamp>.log`.

## Key arguments

Run `python3 train.py --help` for the full list. Most-used:

```
--model, --dataset                 (required)
--epochs / --max_steps             how long to train
--batch_size                       per-device batch size
--gradient_accumulation_steps      effective batch = batch_size * accum * num_gpus
--warmup_steps, --learning_rate, --lr_scheduler_type
--max_seq_length                   sequence truncation length
--lora_r, --lora_alpha, --lora_dropout, --lora_targets
--load_in_4bit / --load_in_8bit    quantization
--device_map auto|single           multi-GPU placement
--gpus N                           limit GPU count
--streaming                        stream huge datasets (needs --max_steps)
--resume true|<path>               resume from checkpoint
```
