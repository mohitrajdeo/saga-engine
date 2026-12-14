"""Kaggle GPU Script: Fine-tune Qwen3.5-4B on Master of Time via Unsloth QLoRA and export Q4_K_M GGUF."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path


def _pip_install() -> None:
    subprocess.check_call(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "-q",
            "unsloth",
            "unsloth_zoo",
            "bitsandbytes",
            "accelerate",
            "peft",
            "trl",
            "cut_cross_entropy",
            "sentencepiece",
            "protobuf",
            "datasets>=3.4.1",
            "huggingface_hub",
            "hf_transfer",
            "gguf>=0.10.0",
        ]
    )


def find_dataset_file() -> Path:
    for root in (Path("/kaggle/input"), Path("/content"), Path.cwd()):
        if root.exists():
            candidates = list(root.rglob("master_of_time_qlora.jsonl"))
            if candidates:
                return candidates[0]
    raise FileNotFoundError("master_of_time_qlora.jsonl not found in /kaggle/input, /content, or cwd")


def main() -> None:
    _pip_install()

    import torch
    from unsloth import FastLanguageModel, is_bfloat16_supported
    from datasets import load_dataset
    from trl import SFTConfig, SFTTrainer

    model_id = os.environ.get("BASE_MODEL", "HauhauCS/Qwen3.5-4B-Uncensored-HauhauCS-Aggressive")
    gguf_file = os.environ.get(
        "GGUF_FILE",
        "Qwen3.5-4B-Uncensored-HauhauCS-Aggressive-Q4_K_M.gguf" if "HauhauCS" in model_id else "",
    )
    max_seq_length = int(os.environ.get("MAX_SEQ_LENGTH", "8192"))
    epochs = int(os.environ.get("TRAIN_EPOCHS", "1"))

    data_path = find_dataset_file()
    print(f"Loading dataset: {data_path}")
    raw_ds = load_dataset("json", data_files=str(data_path), split="train")
    print(f"Dataset examples: {len(raw_ds)}")

    load_kwargs = dict(
        model_name=model_id,
        max_seq_length=max_seq_length,
        dtype=None,
        load_in_4bit=os.environ.get("LOAD_IN_4BIT", "1") != "0",
    )
    if gguf_file:
        load_kwargs["gguf_file"] = gguf_file
        load_kwargs["gguf_packed"] = True
        print(f"Loading GGUF packed base: {model_id} / {gguf_file}")

    model, tokenizer = FastLanguageModel.from_pretrained(**load_kwargs)

    # Diagnostics: bf16/fp32 base weights on a T4 blow past VRAM at long seq lengths,
    # so log exactly what got loaded before we burn11 minutes discovering it.
    try:
        inner = getattr(model, "model", model)
        q4 = getattr(model, "is_loaded_in_4bit", getattr(inner, "is_loaded_in_4bit", "?"))
        free_b, total_b = torch.cuda.mem_get_info()
        print(
            f"MODEL_DTYPE={model.dtype} loaded_in_4bit={q4} "
            f"vram_free={free_b / 1e9:.2f}GB vram_total={total_b / 1e9:.2f}GB "
            f"max_seq_length={max_seq_length}",
            flush=True,
        )
    except Exception as exc:
        print(f"MODEL_DIAG_FAILED: {exc}", flush=True)

    model = FastLanguageModel.get_peft_model(
        model,
        r=16,
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
        lora_alpha=32,
        lora_dropout=0,
        bias="none",
        use_gradient_checkpointing="unsloth",
        random_state=42,
        use_rslora=False,
    )

    def format_chat(batch):
        texts = []
        for msgs in batch["messages"]:
            txt = tokenizer.apply_chat_template(
                msgs,
                tokenize=False,
                add_generation_prompt=False,
            )
            texts.append(txt)
        return {"text": texts}

    train_ds = raw_ds.map(format_chat, batched=True, remove_columns=raw_ds.column_names)

    base_work = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path.cwd()
    out_dir = base_work / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)

    trainer = SFTTrainer(
        model=model,
        processing_class=tokenizer,
        train_dataset=train_ds,
        args=SFTConfig(
            dataset_text_field="text",
            max_seq_length=max_seq_length,
            dataset_num_proc=2,
            packing=False,
            per_device_train_batch_size=1,
            gradient_accumulation_steps=8,
            warmup_steps=10,
            num_train_epochs=epochs,
            learning_rate=2e-4,
            fp16=not is_bfloat16_supported(),
            bf16=is_bfloat16_supported(),
            logging_steps=5,
            optim="adamw_8bit",
            weight_decay=0.01,
            lr_scheduler_type="cosine",
            seed=42,
            output_dir=str(out_dir / "checkpoints"),
            report_to="none",
        ),
    )

    try:
        from unsloth.chat_templates import train_on_responses_only

        trainer = train_on_responses_only(
            trainer,
            instruction_part="<|im_start|>user\n",
            response_part="<|im_start|>assistant\n",
        )
        print("Enabled train_on_responses_only (loss computed strictly on assistant prose tokens).")
    except Exception as exc:
        print(f"train_on_responses_only skipped ({exc}); training on full ChatML sequence.")

    stats = trainer.train()
    print("Training finished:", stats.metrics)

    lora_dir = out_dir / "lora_adapter"
    model.save_pretrained(str(lora_dir))
    tokenizer.save_pretrained(str(lora_dir))

    if os.environ.get("SKIP_GGUF", "0") != "1":
        gguf_dir = out_dir / "gguf"
        print("Exporting Q4_K_M GGUF for llama-server/Ollama deployment...")
        model.save_pretrained_gguf(
            str(gguf_dir),
            tokenizer,
            quantization_method="q4_k_m",
        )
        print("Exported files:", [p.name for p in gguf_dir.rglob("*") if p.is_file()])

    if os.environ.get("RUN_FTPO", "1") == "1":
        if str(data_path.parent) not in sys.path:
            sys.path.insert(0, str(data_path.parent))
        from train_ftpo_antislop import run_ftpo_stage

        print("Running Rank 6 FTPO Antislop refinement...")
        run_ftpo_stage(model_dir=lora_dir, dataset_path=data_path, out_dir=out_dir)


if __name__ == "__main__":
    main()
