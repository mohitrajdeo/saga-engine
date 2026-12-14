# Google Colab Training Guide (`Master of Time` Qwen3.5-4B QLoRA)

Use this if Kaggle stays queued too long.

> **IMPORTANT (updated Dec 2026):** FTPO is **disabled** (`RUN_FTPO=0`). It failed
> its coherence gate twice ("The The It..." loop) — the Kaggle v4 kernel skips it
> by default and so does this guide. Training runs **1 epoch** (script default).

## Step 1: Open Colab & Switch to GPU
1. Go to https://colab.research.google.com/ and click **New notebook**.
2. In the top menu: **Runtime -> Change runtime type -> T4 GPU -> Save**.

---

## Step 2: Upload the 3 Files (in the left sidebar **Files** tab, or via Cell 1)
Upload these 3 files from `d:\COURSE\novel\kaggle_train\`:
1. `master_of_time_qlora.jsonl` (14.3 MB — the training dataset)
2. `train_qwen35_master_of_time.py` (main QLoRA + GGUF export script)

*(FTPO is disabled — `train_ftpo_antislop.py` is **not** needed. You also do **not** need
`dataset-metadata.json`, `kernel-metadata.json`, or `README.md` for Colab.)*

### Cell 1 (Optional — upload directly from your PC into `/content`):
```python
from google.colab import files
uploaded = files.upload()
!ls -lh /content
```
When the file picker opens, select the 2 files above (`master_of_time_qlora.jsonl`, `train_qwen35_master_of_time.py`).

---

## Step 3: Run Training + GGUF Export (FTPO OFF)
### Cell 2 (Copy-paste exact):
```bash
%cd /content
!RUN_FTPO=0 python3 train_qwen35_master_of_time.py
```

What this does automatically:
1. Installs `unsloth`, `trl`, `peft`, `bitsandbytes`, etc.
2. Trains Qwen3.5-4B QLoRA (`r=16`, **1 epoch**) on the 785 beat examples in `master_of_time_qlora.jsonl`.
3. Exports the QLoRA `Q4_K_M` GGUF to `/content/outputs/gguf/`.
4. FTPO is **skipped** (`RUN_FTPO=0`) — it failed its coherence gate on every prior attempt.

---

## Step 4: Verify & Download the Final `.gguf`
### Cell 3 (Check output files):
```bash
!ls -lh /content/outputs/gguf/
```

### Cell 4 (Download the GGUF to your PC):
```python
import glob
from google.colab import files

ggufs = sorted(glob.glob("/content/outputs/gguf/*.gguf"))
print("Found:", ggufs)
files.download(ggufs[0])
```

Save the downloaded `.gguf` into `d:\COURSE\novel\kaggle_train\kaggle_output\` so it can be
smoke-tested on `llama-server` and used to generate the next chapters (Ch. 233+) from the
Ch. 229–232 state.
