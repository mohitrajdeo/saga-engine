# Phase 5: Fine-Tuning Qwen3.5-4B on *Master of Time* (Kaggle GPU -> RTX 3050 Ollama)

## 1. Export Training Data (after `ingest.py` finishes)
```powershell
cd D:\COURSE\novel
python export_training_data.py --require-summaries
Copy-Item training\master_of_time_qlora.jsonl kaggle_train\
```

## 2. Upload Private Dataset & Launch Kaggle GPU Training
```powershell
cd D:\COURSE\novel\kaggle_train
kaggle datasets create -p . --dir-mode zip
# (For future updates: kaggle datasets version -p . -m "Updated 226-ch dataset" --dir-mode zip)

kaggle kernels push -p .
kaggle kernels status mohitrajdeo/master-of-time-qwen35-4b-qlora
```

## 3. Download Trained Q4_K_M GGUF & Deploy to Remote RTX 3050 (`10.237.243.184`)
```powershell
kaggle kernels output mohitrajdeo/master-of-time-qwen35-4b-qlora -p .\kaggle_output
# Copy *.gguf to ~/models/master-of-time-4b/ on 10.237.243.184 and run:
# ollama create master-of-time-4b -f Modelfile
```
Then set `DEFAULT_OLLAMA_MODEL = "master-of-time-4b"` in `config.py` and run:
```powershell
python pipeline.py --count 1 --planner nvidia --writer ollama
```
