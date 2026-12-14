"""Standalone GGUF exporter for FTPO LoRA adapter (runs in a clean low-RAM process)."""

from __future__ import annotations

import os
from pathlib import Path


def main() -> None:
    from unsloth import FastLanguageModel

    outputs = Path(os.environ.get("OUTPUTS_DIR", "/content/outputs"))
    env_adapter = os.environ.get("ADAPTER_DIR")
    if env_adapter:
        adapter_dir = Path(env_adapter)
    elif (outputs / "ftpo_ok").exists() and (outputs / "ftpo_lora_adapter").exists():
        adapter_dir = outputs / "ftpo_lora_adapter"
    else:
        # FTPO absent or rejected by its coherence gate -> use the healthy SFT adapter
        adapter_dir = outputs / "lora_adapter"
    if not adapter_dir.exists():
        raise SystemExit(f"FATAL: adapter dir missing: {adapter_dir}")
    out_dir = Path(os.environ.get("GGUF_OUT_DIR", str(outputs / "gguf")))
    print(f"Selected adapter: {adapter_dir}", flush=True)

    print(f"Loading adapter from {adapter_dir}...")
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=str(adapter_dir),
        max_seq_length=8192,
        load_in_4bit=True,
    )
    print("Exporting Q4_K_M GGUF to", out_dir, "...")
    model.save_pretrained_gguf(str(out_dir), tokenizer, quantization_method="q4_k_m")
    # unsloth may write to <out_dir> or <out_dir>_gguf; report both, skip -mmproj
    found = [
        str(p)
        for p in outputs.rglob("*.gguf")
        if "mmproj" not in p.name
    ]
    print("Exported GGUF files:", found)
    if not found:
        raise SystemExit("FATAL: export produced no GGUF")


if __name__ == "__main__":
    main()
