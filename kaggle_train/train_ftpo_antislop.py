"""Rank 6: FTPO (Final Token Preference Optimization / Antislop) LoRA refinement on Kaggle T4/P100.

Applies margin-based preference loss strictly at the initiating token of banned slop phrases
and tense-drift triggers against authentic Ch. 1-226 human continuations, preserving ~97%+
lexical diversity while suppressing residual AI-isms.
"""

from __future__ import annotations

import json
import os
import re
from collections import Counter
from pathlib import Path

SLOP_TRIGGERS: list[tuple[str, str]] = [
    ("Not out of fear, ", "but"),
    ("Not because he cared, ", "but"),
    ("Silence stretched, ", "heavy"),
    ("A cold ", "testament"),
    ("The air ", "hung"),
    ("Time seemed to ", "stop"),
    ("My breath ", "hitched"),
    ("I couldn't ", "help"),
    ("I let out a ", "breath"),
    ("Before I knew ", "it"),
    ("With steely ", "resolve"),
    ("A piercing ", "gaze"),
    ("Blood ran ", "cold"),
    ("Knuckles turned ", "white"),
    ("I stepped forward, ", "casting"),
    ("Maxwell ", "walked"),
    ("Maxwell ", "thought"),
    ("He ", "looked"),
]


def _build_ftpo_pairs(jsonl_path: Path, max_pairs: int = 600) -> list[dict[str, str]]:
    """Construct (prompt, chosen_first_word, rejected_first_word) pairs from human Ch. 1-226 prose."""
    rows = [json.loads(ln) for ln in jsonl_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    pairs: list[dict[str, str]] = []
    for r in rows:
        msgs = r.get("messages", [])
        if len(msgs) < 3:
            continue
        prose = msgs[2]["content"].strip()
        sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", prose) if len(s.split()) >= 6]
        if len(sents) < 2:
            continue
        prefix_ctx = sents[0]
        next_words = sents[1].split()
        chosen_tok = next_words[0] if next_words else "I"
        for offset in range(len(SLOP_TRIGGERS)):
            trigger_prefix, bad_tok = SLOP_TRIGGERS[(len(pairs) + offset) % len(SLOP_TRIGGERS)]
            if len(pairs) >= max_pairs:
                return pairs
            if chosen_tok.lower() != bad_tok.lower():
                pairs.append(
                    {
                        "prompt": f"{prefix_ctx} {trigger_prefix.rstrip()}",
                        "chosen": f" {chosen_tok}",
                        "rejected": f" {bad_tok}",
                    }
                )
                break
    return pairs


def _degeneracy_reason(text: str) -> str:
    """Return '' if a sample looks like coherent prose, else the reason it is degenerate."""
    words = [w for w in re.split(r"\s+", text.strip()) if w]
    if len(words) < 20:
        return f"too short ({len(words)} words)"
    lower = [w.lower().strip(".,!?;:'\"") for w in words]
    uniq = len(set(lower)) / len(lower)
    if uniq < 0.45:
        return f"low lexical diversity ({uniq:.2f})"
    bigrams = list(zip(lower, lower[1:]))
    if bigrams:
        top = Counter(bigrams).most_common(1)[0][1] / len(bigrams)
        if top > 0.15:
            return f"bigram loop ({top:.0%} repetition)"
    return ""


def run_ftpo_stage(
    model_dir: Path,
    dataset_path: Path,
    out_dir: Path,
    max_seq_length: int = 1024,
    lr: float = 5e-6,
    beta: float = 0.25,
    epochs: int = 1,
) -> Path:
    """Run lightweight FTPO margin optimization over the SFT LoRA adapter.

    Safety: after training, a coherence gate samples the model. If FTPO degraded
    generation (as it did at lr=5e-5), the adapter is NOT saved and the original
    SFT adapter path is returned, so callers fall back to the healthy model.
    """
    import torch
    import torch.nn.functional as F
    from unsloth import FastLanguageModel

    pairs = _build_ftpo_pairs(dataset_path)
    print(f"FTPO pairs built: {len(pairs)}")
    if not pairs:
        return model_dir

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=str(model_dir),
        max_seq_length=max_seq_length,
        dtype=None,
        load_in_4bit=True,
    )
    FastLanguageModel.for_training(model)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr)

    device = model.device

    def _first_ids(text: str) -> list[int]:
        # transformers 5.17: unsloth returns Qwen3VLProcessor (no .encode(); positional arg = images)
        out = tokenizer(text=text, add_special_tokens=False)["input_ids"]
        if out and isinstance(out[0], list):
            out = out[0]
        return [int(x) for x in out]

    c0 = _first_ids(pairs[0]["chosen"])
    r0 = _first_ids(pairs[0]["rejected"])
    print(f"FTPO token sanity: {pairs[0]['chosen']!r}->{c0[:1]} vs {pairs[0]['rejected']!r}->{r0[:1]}", flush=True)
    if not c0 or not r0 or c0[0] == r0[0]:
        raise RuntimeError(f"tokenizer kwargs not honored (chosen={c0[:1]} rejected={r0[:1]})")

    for ep in range(epochs):
        total_loss = 0.0
        for step, item in enumerate(pairs, start=1):
            enc = tokenizer(text=item["prompt"], return_tensors="pt", truncation=True, max_length=max_seq_length - 4).to(device)
            c_ids = _first_ids(item["chosen"])
            r_ids = _first_ids(item["rejected"])
            if not c_ids or not r_ids:
                continue
            c_id, r_id = c_ids[0], r_ids[0]

            opt.zero_grad()
            logits = model(**enc).logits[:, -1, :]
            log_probs = F.log_softmax(logits, dim=-1)
            margin = log_probs[0, c_id] - log_probs[0, r_id]
            # Margin preference + gentle NLL anchor on chosen token
            loss = -F.logsigmoid(beta * margin) - 0.1 * log_probs[0, c_id]
            loss.backward()
            opt.step()
            total_loss += float(loss.detach().cpu())
            if step % 100 == 0:
                print(f"  FTPO epoch {ep+1} step {step}/{len(pairs)} avg_loss={total_loss / step:.4f}")

    # --- coherence gate: never ship a model that FTPO has degraded ---
    FastLanguageModel.for_inference(model)
    probe = tokenizer(text="Maxwell steps into the vault. The air",
                      return_tensors="pt", truncation=True, max_length=256).to(device)
    with torch.no_grad():
        gen = model.generate(**probe, max_new_tokens=96, do_sample=True,
                             temperature=0.7, top_p=0.9,
                             pad_token_id=tokenizer.eos_token_id)
    sample = tokenizer.decode(gen[0][probe["input_ids"].shape[1]:], skip_special_tokens=True)
    verdict = _degeneracy_reason(sample)
    print(f"FTPO coherence sample: {sample[:200]!r} -> {verdict or 'OK'}", flush=True)
    if verdict:
        print(f"FTPO REJECTED ({verdict}); keeping healthy SFT adapter at {model_dir}", flush=True)
        return model_dir

    ftpo_lora = out_dir / "ftpo_lora_adapter"
    model.save_pretrained(str(ftpo_lora))
    tokenizer.save_pretrained(str(ftpo_lora))
    (out_dir / "ftpo_ok").write_text("ok", encoding="utf-8")

    if os.environ.get("SKIP_GGUF", "0") != "1":
        gguf_dir = out_dir / "gguf_ftpo"
        print("Exporting FTPO Q4_K_M GGUF...")
        model.save_pretrained_gguf(str(gguf_dir), tokenizer, quantization_method="q4_k_m")
    return ftpo_lora


if __name__ == "__main__":
    base = Path(os.environ.get("FTPO_MODEL_DIR", "/kaggle/working/outputs/lora_adapter"))
    data = Path(os.environ.get("FTPO_DATA_PATH", "/kaggle/input/master-of-time-qlora-dataset/master_of_time_qlora.jsonl"))
    out = Path(os.environ.get("FTPO_OUT_DIR", "/kaggle/working/outputs"))
    run_ftpo_stage(base, data, out)
