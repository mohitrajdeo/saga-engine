# Saga Engine

A **5-tier cognitive memory + 7-stage multi-agent narrative engine** designed to ingest existing long-form serialized fiction (`.txt`, `.md`, `.epub`) and scale story generation cleanly toward **5,000+ chapters** without context explosion, canon drift, POV leakage, or repetitive AI slop.

---

## Why Saga Engine?

Naive LLM story generation collapses within 30–80 chapters due to context-window overflow, forgotten character states, omniscience leakage across POVs, tense drift, and cosmic escalation fatigue. Saga Engine solves this with deterministic memory structures, graph/SQLite retrieval, and hybrid cloud + local routing:

- **5-Tier Cognitive Memory (`memory.py`)**
  1. **Working Memory:** Bounded recent raw chapters + cross-chapter n-gram/opener & snowclone tracking.
  2. **Dynamic Lorebook:** Mutable JSON entity sheets (`characters/`, `realms/`, `factions/`, `artifacts/`) with immutable `core_identity` / `core_secrets`, `relationship_stances`, `world_rules.md`, `power_ladder.json`, and `situation_state.json`.
  3. **GraphRAG (`StoryGraph`):** `networkx` relationship & causality graph (`story_graph.json`) with canonical alias merging, 2-hop subgraph retrieval, and HippoRAG-style Personalized PageRank (`_personalized_pagerank`) blended with recency.
  4. **Hierarchical Summaries:** Rolling `Chapter → Arc → Volume → Epoch` summaries + `act_spine.md`, with cold archival for old timeline events (`archived_timeline.jsonl`) and resolved threads (`archived_threads.jsonl`) while protecting `major_mystery` foreshadowing seeds.
  5. **SQLite Vector & Canon Ledger:** `vector_chunks.sqlite` (FTS5 BM25 pre-filter + dense/TF-IDF hybrid RAG with recency-calibrated RRF) and `canon_ledger.sqlite` (immutable canon laws, FTS5 chapter summaries, epistemic persona matrix, causal DAG obligations, and dual-axis `world_line_id` + `mc_loop_index` state patches).

- **7-Stage Generation Pipeline (`pipeline.py`)**
  1. **`[1/7]` Event-Driven Situation Brief & Architect:** `plan_next_situation` (50/30/20 Pressure Mixer + Cosmology Bridge Axioms + Situation Pivot Guard), `simulate_world_tick`, and `architect_beats` (Pacing Cadence Valve for decompression vs. crisis chapters + title motif cooldown).
  2. **`[2/7]` Character Voice Simulation + Context Assembly:** `assemble_context` (ranked entity matching + local/cloud budget control) paired with perspective-bounded `simulate_character_voices`.
  3. **`[3/7]` Recursive Beat-by-Beat Drafting:** `draft_chapter` with KV-cache-friendly static prefix reuse, Beat Gate paraphrase/snowclone overlap detection, cumulative beat ledger, per-beat dialogue-ratio tracking, and length enforcement.
  4. **`[4/7]` Deterministic Lint & Surgical Humanizer:** `analyze_prose_metrics` + `lint_present_tense_and_voice` + `humanize_prose` (surgical paragraph patching for tense, POV, banned slop, and low dialogue).
  5. **`[5/7]` Continuity Auditor & Post-Repair Lint:** `audit_continuity` checks Power Ladder, Realm Isolation, Timeline, Secrets, and POV Lock -> `repair_canon_issues` -> post-repair tense/POV lint enforcement.
  6. **`[6/7]` Artifact Scrub & Save:** Strips meta beat markers and em-dashes, computes 5-chapter Vendi diversity score, and saves `chapters/ch_XXXX.md`.
  7. **`[7/7]` State Extraction & Memory Commit:** `extract_and_commit_state` updates entities, GraphRAG, timeline, open threads, canon laws, epistemic links, vector index, and n-gram history.

- **Hybrid Cloud + Local Uncensored Routing (`llm_client.py`)**
  - Routes planning, continuity auditing, and JSON extraction to cloud reasoning models (**NVIDIA NIM**, **Groq**, **OpenRouter** with multi-key rotation and ordered `_fallback_chain`).
  - Routes voice-matched drafting and mature/dark scenes to a local **`llama-server`** (GGUF / QLoRA) or **Ollama** with `cache_prompt: true`, DRY sampling, and `logit_bias`.

---

## Project Structure

```text
saga-engine/
├── config.py                    # Paths, credential loader, anti-slop rules, scaling constants
├── llm_client.py                # Pooled httpx OpenAI-compatible router + fallback chain
├── memory.py                    # 5-tier MemoryStore, GraphRAG + PPR, SQLite FTS5/RAG, linters
├── pipeline.py                  # 7-stage chapter generation orchestrator
├── ingest.py                    # Book splitter (.txt/.md/.epub) + Lorebook/GraphRAG bootstrapper
├── export_book.py               # Export generated chapters to clean .md / .epub
├── export_training_data.py      # Format canon chapters into QLoRA training datasets
├── kaggle_train/                # Unsloth QLoRA + FTPO anti-slop training & GGUF export scripts
├── tests/
│   └── test_scaling_and_memory.py
├── PROJECT_EXPLANATION.txt      # Deep-dive technical & architectural walkthrough
├── SCALE_5000.md                # Scaling notes for 5,000+ chapter horizons
└── REVIEW_AND_5000_ROADMAP.md   # Engineering roadmap
```

---

## Quickstart

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Configure API Keys
Set environment variables (or create `CREDENTIALS.md` in the parent directory):
```bash
export NVIDIA_API_KEYS="nvapi-..."
export GROQ_API_KEY="gsk_..."
export OPENROUTER_API_KEY="sk-or-..."
export MOT_LLAMA_URL="http://127.0.0.1:11435/v1"
```

### 3. Ingest an Existing Book
```bash
python ingest.py path/to/book.epub --provider nvidia --batch-size 3
```

### 4. Generate Chapters
```bash
python pipeline.py --count 1 --planner nvidia --writer llama --direction "Continue naturally"
```

### 5. Export Manuscript
```bash
python export_book.py --start 1 --format epub
```

---

## Running Offline Tests

```bash
pytest tests/test_scaling_and_memory.py -v
```

---

## License

MIT License — see [LICENSE](LICENSE).
