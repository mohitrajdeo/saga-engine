# Master of Time — Deep Architecture Review & 5,000+ Chapter Scaling Roadmap

**Scope:** Line-by-line engineering & creative-writing audit of `pipeline.py`, `memory.py`, `llm_client.py`, `config.py`, `ingest.py`, `lorebook/*`, `kaggle_train/*`, and Chapters 225–230, plus verified code upgrades implemented directly in this repository.

---

## 1. Executive Summary: Why 226 -> 5,000+ Chapters Fails Today

At Chapter 226 (only **4.5%** of a 5,000-chapter target), the pipeline already exhibits both **severe prose degradation** (Chapter 229 collapsing to 698 words vs. canon 3,196 words) and **unbounded state explosion** (729 open threads with **0 resolved**, 1,521 graph edges with **0 superseded**, 240 fragmented power-ladder systems, and a 130 KB `world_rules.md`).

Eight concrete root causes drive these failures:

1. **Two-Pass Shrinkage Cascade (`0.60 × 0.60 = 0.36`):** `humanize_prose()` and `repair_canon_issues()` each rejected rewrites only if word count dropped below `60%`. Chained together, a 1,900-word draft could shrink to 1,150 words and then to 700 words without tripping either guard.
2. **Beat-Gate Length Collapse & Weak Beat Floor:** `draft_chapter()` only expanded beats below `50%` of target, and when `_beat_overlap > 0.34` triggered regeneration, it accepted any shorter replacement as long as overlap dropped—without checking word count.
3. **Previous-Chapter Verbatim Copy Attractor (`ch_0227.md`):** Putting 3,200–9,000 chars of `ch_{N-1}` raw prose at the end of the prompt caused the 4B LoRA writer to copy 30+ paragraphs of `ch_0226.md` verbatim (including its exact opening line twice).
4. **Middle-Slicing Context Truncation (`memory.py`):** When `compact_for_local=True` exceeded 10,500 chars (which happened on every chapter), `head = assembled[:6200]; tail = assembled[-4000:]` silently deleted the middle of the prompt—wiping out **Active Lorebook Sheets**, **Active Situation Brief**, **2-Hop GraphRAG**, and **Open Threads**.
5. **Over-Stacked 4B Samplers + Polluted `logit_bias`:** Combining `dry_multiplier=0.9` with `dry_allowed_length=2` (penalizing 2-token proper nouns like `"I am"` or `"Chrono Reserves"`), `xtc_probability=0.12`, `repeat_penalty=1.10`, `presence_penalty=0.12`, and `-1.8` `logit_bias` on words scraped from recent chapter openers/closings choked the 4B model into premature `<|im_end|>` stops and stiff generic prose.
6. **Monotonic State Leaks (`open_threads.json`, `story_graph.json`, `world_rules.md`, `power_ladder.json`):**
   - `add_open_threads()` matched only exact lowercased strings, so **0 of 729** threads ever resolved.
   - `StoryGraph.add_relation()` required `d.get("target") == tgt` to supersede `located_in`, so moving from Earth to Azula never superseded Earth (**0 of 1,521** edges superseded).
   - `assemble_context()` dumped the entire 130 KB `world_rules.md` and 81 KB `power_ladder.json` for cloud writers (`compact_for_local=False`).
7. **Hardcoded Windows Paths in `entity_index.json`:** All 374 entries stored `D:\COURSE\novel\lorebook\...`. On Kaggle/Linux workers, `Path(meta["path"]).exists()` returned `False` for every entity, silently blinding `find_matching_entities()`.
8. **1-Chapter Situation Whiplash & Uncalled Anti-Stagnation Hooks:** `plan_next_situation()` discarded any Situation whose status changed to `ESCALATE_MUTATE` on the very next chapter (burning `sit_007 -> sit_008 -> sit_009` in 4 chapters), while `record_arc_motif()`, `arc_pacing_stage()`, and `save_arc_plan()` were never called by `pipeline.py`.

---

## 2. Line-by-Line Architecture & Bottleneck Audit

### 2.1 Core Module Bottlenecks (`pipeline.py`, `memory.py`, `llm_client.py`, `config.py`, `ingest.py`)

| Module | Original Bottleneck / Bug | Complexity / Impact at 5,000 ch | Status |
|---|---|---|---|
| `memory.py` | `search_episodic_bm25()` globs and reads every `summaries/chapters/ch_*.md` from disk and rebuilds TF/DF in pure Python per chapter | `O(N)` disk I/O (~5,000 file opens + ~1.5s/call) | **Fixed** (SQLite FTS5 BM25, `3.22 ms` at 5,000 ch) |
| `memory.py` | `assemble_context()` dumps full `world_rules.md` (130 KB) and `power_ladder.json` (81 KB) for cloud models; middle-slices local context at 10,500 chars | Prompt overflow (>60K tokens by ch 1,000) & lost entities on local | **Fixed** (relevance-filtered retrieval + priority-tiered KV-friendly packing) |
| `memory.py` | `entity_index.json`, `exemplar_bank.json`, `open_threads.json`, `timeline.json`, `power_ladder.json` re-read & `json.loads()`-parsed 6–10× per chapter without caching; non-atomic `write_text()` | High CPU/IO overhead + JSON corruption risk on Kaggle preemption | **Fixed** (`mtime+size` cache + atomic `tmp -> os.replace` writes) |
| `memory.py` | `entity_index.json` stores absolute Windows paths (`D:\COURSE\novel\...`) & 50+ noisy categories (`character\|faction`, `artifact/AI`) | `find_matching_entities()` returns `[]` on Linux/Kaggle | **Fixed** (cross-OS path resolver + portable relative paths + category normalizer) |
| `memory.py` | `StoryGraph.add_relation()` checks `d.get("target") == tgt` for `located_in`; legacy edges lack `valid_until_ch` transitions | Characters accumulate 500+ simultaneous `located_in` edges | **Fixed** (singleton `located_in` superseding + edge endpoint `v` check + JSONL archival) |
| `memory.py` | `add_open_threads()` requires exact string match to resolve; `consolidate_arc_memory()` only flags dormant without archiving | 16,000+ open threads by ch 5,000 | **Fixed** (fuzzy token-Jaccard resolution + archival to `archived_threads.jsonl` + active cap) |
| `memory.py` | `search_hybrid_rag()` loads **all** rows & blobs from `vector_chunks.sqlite` into RAM and runs `np.vstack()` + pure-Python BM25 over every chunk | At 5,000 ch (~35,000 chunks × 384d fp16 ≈ 27 MB vectors + ~40 MB text), Python BM25 loop takes >3–5s per call | **Roadmap Phase 2** (SQLite FTS5 pre-filter + cached float16 memmap / FAISS-IVF) |
| `pipeline.py` | `draft_chapter()` beat floor `0.50`, no expansion after beat-gate retry, no previous-chapter copy detection | Verbatim copy of `ch_{N-1}` (`ch_0227`) & 700-word stubs (`ch_0229`) | **Fixed** (`0.72` floor up to 2 passes + pre-expansion copy gate + length-checked replacement) |
| `pipeline.py` | `humanize_prose()` & `repair_canon_issues()` allow `0.60` shrinkage independently (`0.36` combined) | Chapters collapse from 2,000w -> 1,087w -> 698w | **Fixed** (`0.80` single-pass + `0.78` cumulative raw floor) |
| `pipeline.py` | `plan_next_situation()` drops situation on 1-chapter `ESCALATE_MUTATE`; `record_arc_motif()` & `arc_pacing_stage()` never called | Plot whiplash (`sit_007 -> sit_009` in 4 ch) & dead motif cooldown | **Fixed** (`MIN_SITUATION_CHAPTERS = 4` + wired `record_arc_motif`, `arc_pacing_stage`, scene-turn rotation) |
| `llm_client.py` | New `httpx.Client` per request (no keep-alive); crashes if `CREDENTIALS.md` missing even for local `llama`; `last_finish_reason` not reset between calls; `tokenize_llama()` permanently caches `[]` on transient errors | Extra TLS handshakes, false truncation retries, local-only crashes | **Fixed** (pooled `httpx.Client`, `allow_missing=True`, finish-reason reset, non-sticky bounded tok cache) |
| `ingest.py` | Re-extracts `world_rules.md` with exact substring check (`r not in existing`), appends every batch without semantic dedup, and writes absolute OS paths to `entity_index.json` | Root cause of 130 KB `world_rules.md` & 240 `power_ladder.json` systems | **Mitigated** via upgraded `MemoryStore` methods (`add_world_rules`, fuzzy `update_power_ladder`, portable paths) |

### 2.2 Lorebook Data-Structure Scaling Projections (226 -> 500 -> 1,500 -> 5,000 Chapters)

Measured baseline at **Chapter 226** vs. unmitigated linear/superlinear growth:

| File | Current (Ch 226) | Unmitigated Ch 500 | Unmitigated Ch 1,500 | Unmitigated Ch 5,000 | Failure Mode & Fix |
|---|---|---|---|---|---|
| `story_graph.json` | 444 KB (757 nodes, 1,521 edges, **0 superseded**) | ~1.0 MB (~3,400 edges) | ~3.2 MB (~10,500 edges) | **~11–15 MB (~35,000+ edges)** | Every chapter rewrites multi-MB JSON; 2-hop traversal returns stale locations. **Fix:** singleton superseding + archival of superseded edges >200 ch to `archived_graph_edges.jsonl` (move to SQLite adjacency table past ch 1,500). |
| `open_threads.json` | 120 KB (**729 open, 0 resolved**) | ~265 KB (~1,600 open) | ~800 KB (~4,800 open) | **~2.7 MB (~16,000 open)** | Exact-string resolution never fires; active list swamps relevance scan. **Fix:** fuzzy Jaccard resolution + GC archival of resolved/dormant threads + hard active cap (`MAX_OPEN_THREADS_ACTIVE = 80`). |
| `world_rules.md` | 131 KB (961 lines, 19,502 words) | ~290 KB (~43K words) | ~870 KB (~130K words) | **~2.9 MB (~430K words)** | Dumped raw into cloud prompts (`compact_for_local=False`), blowing past 32K–128K context windows before ch 500! **Fix:** Jaccard-deduped `add_world_rules()` + relevance-scored `get_relevant_world_rules()` capped at 1,200–3,600 chars. |
| `power_ladder.json` | 81 KB (**240 systems**, 572 ranks) | ~180 KB (~530 systems) | ~540 KB (~1,600 systems) | **~1.8 MB (~5,300 systems)** | LLM coins a new system name per chapter; dumped raw into prompts. **Fix:** fuzzy-merged system canonicalization + relevance-ranked `get_power_ladder_text(max_chars=...)`. |
| `entity_index.json` | 162 KB (374 entities, 50+ categories) | ~350 KB (~800 entities) | ~1.0 MB (~2,400 entities) | **~3.5 MB (~8,000 entities)** | Linear scan + Windows paths + duplicate aliases (`protagonist`, `protagonist (narrator)`, `maxwell`). **Fix:** portable paths, normalized categories, mtime cache; migrate to SQLite `entities` table + FTS5 alias index before ch 1,500. |
| `timeline.json` | 118 KB (436 events) | ~260 KB (~960 events) | ~780 KB (~2,900 events) | **~2.6 MB (~9,600 events)** | Full JSON read/sort/rewrite every chapter even though prompts only read the last 6–20 events. **Fix:** mtime cache + atomic writes now; append-only JSONL or SQLite `timeline` table past ch 1,000. |
| `exemplar_bank.json` | 278 KB (Ch 1–226 human baseline) | 278 KB (static) | 278 KB (static) | **278 KB (static)** | Safe in size, but was re-parsed from disk 2–3× per chapter. **Fix:** mtime-cached in memory. |
| `cosmology_axioms.json` | 25 KB (70 axioms) | ~40 KB | ~80 KB | **~200 KB** | Bounded if only true canonical laws enter; prompt already slices `items[-limit:]`. |

---

## 3. Forensic Diagnosis: Canon (`ch_0225`–`ch_0226`) vs. Generated (`ch_0227`–`ch_0230`)

Measured directly from the repository chapters:

| Chapter | Source | Words | Paragraphs | Avg Sent Len | Burstiness (SD) | Dialogue Ratio | Primary Diagnosis |
|---|---|---|---|---|---|---|---|
| `ch_0225.md` | Canon | 2,829 | 86 | 14.24 | 8.81 | 0.017 | Authentic Maxwell voice: dry, casual, irreverent, short punchy paragraphs (~33w/para), sharp inner monologue. |
| `ch_0226.md` | Canon | 3,196 | 101 | 14.45 | 9.04 | 0.078 | Authentic Maxwell voice (~31w/para), seamless blend of cosmology exposition, Kozak dialogue, and mature canon progression. |
| `ch_0227.md` | Generated | 2,630 | 90 | 13.46 | 7.55 | 0.162 | **Verbatim copy-loop:** copies `ch_0226.md` opening sentence *twice* (lines 3 & 101) and lifts ~30 paragraphs of the Kozak/memory-stone/Planetary Engines scene directly from `recent_raw`. |
| `ch_0228.md` | Generated | **1,087** | **15** | **19.11** | 13.75 | 0.029 | **Prose shrinkage + voice collapse:** 15 bloated wall-of-text paragraphs (~72w/para), melodramatic AI-slop register (*"release the breath"*, *"computational substrate straining"*, *"protective wards flaring crimson"*), loses Maxwell's dry voice entirely. |
| `ch_0229.md` | Generated | **698** | **10** | 16.28 | 8.93 | 0.035 | **Severe collapse + beat leak:** shrinks to 698 words (22% of canon!), pastes raw 3rd-person beat/thread notes verbatim in paragraph 2 (*"all of Maxwell's recent gains will be erased"*), repeats the exact same "grid holds / wards flare crimson / Legion relaxes" beat from `ch_0228.md`. |
| `ch_0230.md` | Generated | 2,012 | 75 | 17.69 | 11.25 | 0.036 | **Circular ruminative looping:** regains paragraph cadence (75 paras), but lines 27–99 repeat the same "Karma domain vs. divine censure stalemate" thought 4+ times with near-identical phrasing (*"As for what happens when a divine censure get destroyed..."* repeated verbatim at lines 31 & 59). |

### Why These Four Failure Modes Happened Together
1. **Why `ch_0227` copied `ch_0226`:** `assemble_context()` placed raw `ch_0226` prose inside the prompt, and `draft_chapter()` only checked `_beat_overlap(part, written_beats)`—never against `prev_raw_text`. A 4B fine-tuned model naturally latches onto in-context canon prose as a continuation prefix.
2. **Why `ch_0228`–`ch_0229` shrank and lost voice:** When `humanize_prose()` or `repair_canon_issues()` triggered (often because of past-tense slips or audit issues), a cloud/fallback model rewrote the 4B draft into generic high-density AI prose, compressing 85 short webnovel paragraphs into 10–15 dense paragraphs while staying just above the `0.60` length guard. Stacking `dry_allowed_length=2` + XTC + `logit_bias` on local runs further truncated beats.
3. **Why `ch_0230` looped:** `situation_state.json` mutated on Ch 230 into an abstract metaphysical stalemate ("Karma domain vs. divine censure") with no concrete scene actors after Kozak left at line 25—so beats 2–4 had Maxwell alone in an office thinking in circles.

---

## 4. Optimization & Performance Architecture (<150ms Context Assembly at 5,000 Chapters)

### 4.1 Priority-Tiered Token Budget & KV-Prefix Cache Layout (Implemented)
Instead of concatenating unbounded sections and slicing out the middle (`head[:6200] + tail[-4000:]`), `assemble_context()` now uses a **3-priority budget packer** ordered specifically for **KV-prefix caching** across all 4–6 beats of a chapter:

1. **Prefix Block (Static/Semi-Static — Cached Across Beats 1–6):**
   - `ANTI_SLOP_SYSTEM_RULES` (system message)
   - Style Exemplar (P1, capped 1,800 local / 3,200 cloud)
   - Relevant World Rules (P2, BM25-scored, capped 1,200 / 3,600)
   - Immutable Canon Laws (P1)
   - Cosmology Axioms & Matrix (P3)
   - Relevant Power Ladder (P2, capped 1,000 / 2,600)
   - Macro Act Spine & Volume Summary (P3, cloud only)
2. **Mid Block (Chapter-Constant — Cached Across Beats 1–6):**
   - Active Situation Brief (P1 — never dropped)
   - Active Lorebook Sheets (P1 — never dropped)
   - Epistemic Persona Matrix & 2-Hop GraphRAG (P2)
   - Off-Screen World Threads & Arc Summaries (P3)
3. **Dynamic Tail (Changes per Beat):**
   - FTS5 Distant Recall & Hybrid Passage Recall (P2/P3)
   - Recent Timeline & Open Threads (P2)
   - Recent Chapter Summaries & Immediate Previous Chapter Ending (P1)
   - Per-beat `PROSE WRITTEN SO FAR` + `CURRENT BEAT TO WRITE` (appended in `draft_chapter()` so the entire `context` prefix gets **100% KV-cache reuse** in `llama-server` with `--cache-prompt` / OpenAI-compatible prefix caching!).

### 4.2 Verified 5,000-Chapter Latency Benchmark (Offline Sandbox)
Running `tests/test_scaling_and_memory.py` against **5,000 synthetic chapter summaries** in SQLite FTS5:
- **SQLite FTS5 BM25 recall (`search_episodic_bm25`):** **3.22 ms** (vs. >1,200 ms with 5,000 `.md` disk globs)
- **Full `assemble_context(5001, compact_for_local=True)`:** **4.14 ms** (35× under the 150 ms target)
- **Prompt size:** Strictly bounded to `<= 9,600` chars local / `<= 26,000` chars cloud with **zero middle-slicing**.

### 4.3 Phase-2 Storage Migration (Recommended Before Chapter 1,000)
Once the novel crosses ~800–1,000 chapters, move the remaining append-heavy JSON files into `canon_ledger.sqlite` (already present and indexed):
1. **Entities Table + FTS5 Alias Table:** Replace `entity_index.json` + 1,000+ individual `.json` sheets with a single SQLite `entities(id, canonical_name, category, status, power_tier, power_rank_index, location, json_blob, last_updated_chapter)` table + `entity_aliases(alias, entity_id)` index. Keep JSON export as a backup/audit command.
2. **Graph Adjacency Table:** Replace `story_graph.json` with `graph_edges(id, src, rel, tgt, chapter, valid_until_ch, world_line_id, detail)` indexed on `(src, valid_until_ch)` and `(tgt, valid_until_ch)`. 2-hop queries stay `<2 ms` at 100,000 edges.
3. **Hybrid Vector RAG Optimization:** In `search_hybrid_rag()`, pre-filter candidates with SQLite FTS5 (top 300 lexical candidates) OR maintain a single memory-mapped `float16` matrix (`vectors.npy`) updated incrementally instead of calling `np.vstack()` over 35,000 SQLite blobs on every chapter.
4. **Async / Batched LLM Pipeline:**
   - Run `simulate_character_voices()` in parallel with `assemble_context()` / `search_hybrid_rag()`.
   - When `--best-of > 1`, draft candidates concurrently with `httpx.AsyncClient` (or `ThreadPoolExecutor(max_workers=best_of)` on cloud providers).
   - Run `index_chapter_vectors()` + `record_chapter_ngrams()` concurrently with `extract_and_commit_state()` at Step `[7/7]`.

---

## 5. Long-Horizon Creativity & Anti-Stagnation Engine (Sustaining 5,000+ Great Chapters)

Technical scaling alone produces 5,000 chapters of repetitive filler. Sustaining *Master of Time* across 5,000 chapters requires structural story architecture that prevents plot exhaustion, trope looping, and power-scale collapse.

### 5.1 Six-Tier Hierarchical Story Planning
Replace pure rolling chapter-to-chapter planning with a 6-tier hierarchy where each tier constrains the one below it without micromanaging prose:

| Tier | Span | Artifact | Role & Cadence |
|---|---|---|---|
| **1. Saga / Mega-Arc** | 1,200–1,600 ch | `summaries/saga_bible.md` | 3–4 macro sagas spanning 5,000 ch (e.g., *Azula & Pantheon Ascent -> Synthetic/Silicon Multiverse Wars -> Dead Timelines & Cosmic Auditors -> Entropy Architects & Origin*). Defines irreversible paradigm shifts. |
| **2. Volume / Epoch** | 400 ch (10 arcs) | `summaries/volumes/vol_XXX.md` | Maps directly to `SCALE_5000.md` Waves W1–W7. Each Volume unlocks **1 Frontier Domain** from `cosmology_matrix.json` and retires at least 1 major antagonist faction. |
| **3. Arc / Situation** | 15–40 ch | `lorebook/situation_state.json` + `summaries/arcs/arc_XXX.md` | Event-driven collision with explicit `exit_conditions` and `MIN_SITUATION_CHAPTERS = 4` (prevents 1-chapter whiplash). Ends cleanly into `record_arc_motif()`. |
| **4. Mini-Arc** | 5–10 ch | `summaries/arc_plans/mini_XXX.md` | Concrete local objective (infiltration, heist, ritual, war campaign, court intrigue, or 2–4 ch Ensemble POV interlude) with a **guaranteed cast roster of 3–5 active characters** (eliminates solo-office rumination like `ch_0230`). |
| **5. Chapter Plan** | 1 ch | `architect_beats()` JSON | Enforces `arc_pacing_stage()`, scene-turn rotation, non-repeating `chapter_pattern`, and concrete physical/dialogue friction in every beat. |
| **6. Beat** | 350–500 w | `draft_chapter()` | Single dramatic unit with an explicit sensory anchor, active interlocutor (or external physical obstacle), and `BEAT_MIN_WORD_RATIO = 0.72` floor. |

### 5.2 Dynamic Power-Ladder & Realm Escalation (Preventing Power-Scale Inflation)
- **Canonical Macro-Tiers Only:** Consolidate the 240 fragmented systems in `power_ladder.json` into **6–8 canonical ladders** (e.g., *Azula Magic Circles*, *Divine/Godhood Hierarchy*, *Temporal/Aspect Sovereignty*, *Quantum/AI Legion Tech*, *Spiritual/Karma Resonance*, *Demonic Sins/Occult*).
- **Horizontal vs. Vertical Escalation:** Maxwell is already an Aspect of Time—raw "bigger explosion" escalation breaks tension by Ch 400. Alternate vertical power unlocks with **asymmetric constraints** from the Cosmology Matrix:
  - *Rule-bound arenas* (Anti-Magic Silicon zones where runic grids go dark),
  - *Information & epistemic asymmetry* (Outer-Dimensional Auditors who track karmic debt rather than raw firepower),
  - *Costly trade-offs* (Dead Timelines where rewinding resurrects past victims with counter-memories).

### 5.3 Scheduled Thread Retirement, Dormancy & Callback
- **4-State Thread Lifecycle:** `active` (0–199 ch) -> `dormant_flagged` (200–399 ch, surfaced as a high-priority callback opportunity to the Architect) -> `resolved` (closed via fuzzy match in `add_open_threads()`) -> `archived` (`archived_threads.jsonl`, searchable via FTS5 when an entity returns 1,500 chapters later).
- **Mandatory Thread Budget:** Keep `open_threads.json` under `80` active threads via `consolidate_arc_memory()`. Every 20-chapter GC pass forces at least 1 dormant thread into the next Situation Brief or retires it cleanly.

### 5.4 Character Rotation & Sub-Cast Lifecycle
- **Cast Tiers:** Maintain an explicit lifecycle per character (`active_spotlight`, `recurring_ally_or_rival`, `offscreen_thread_lead`, `dormant_realm_cast`, `retired_or_dead`).
- **Two-Person Minimum Rule:** Require at least 2 active characters (or 1 character + active external antagonist/environment pressure) in `>= 85%` of chapters. Solitary office-monologue chapters (`ch_0230`) should be capped at 1 per 10 chapters to prevent ruminative looping.
- **Ensemble POV Interludes (10–15% of chapters):** Use `ENSEMBLE_POV` (routed to the 30B+ cloud writer, never Maxwell's 1st-person 4B LoRA) for 1–3 chapter runs whenever an off-screen `story_threads.json` crisis hits `momentum >= 8`, giving Maxwell's return fresh stakes and preventing protagonist fatigue.

### 5.5 Novelty & Entropy Injection
1. **Active Motif Cooldown (Now Wired):** Every closed Situation records `(pressure_type, domains, resolution_mechanism, power_unlock)` via `record_arc_motif()`, and `plan_next_situation()` forbids reusing the last 5 shapes/domain-pairs.
2. **Scene-Turn Rotation (Now Wired):** Track `scene_turn` in `recent_patterns.json` and forbid back-to-back repeats across the 7 turn types (`cosmic_awe`, `quiet_dread`, `dark_humor`, `hard_cut_to_other_pov`, `escalation_rupture`, `intimate_aftermath`, `unintended_paradox`).
3. **Vendi-Score Entropy Trigger:** `pipeline.py` already computes `vendi_win` over the last 5 chapters—wire a threshold (`vendi_win < 2.2`) to automatically force a `horizon_intrusion` or `ENSEMBLE_POV` shift on the next chapter!

### 5.6 Balancing Anti-Slop Guardrails with Creative Freedom
- **Why Strict Gates Choked the 4B Writer:** Stacking 5 simultaneous repetition penalties (`dry_multiplier=0.9`, `dry_allowed_length=2`, `xtc_probability=0.12`, `repeat_penalty=1.10`, `presence_penalty=0.12`) plus `logit_bias` on normal story words destroyed the 4B model's probability mass on valid continuations, causing it to emit `<|im_end|>` early or output robotic prose.
- **Calibrated Guardrails (Implemented):**
  - Single clean DRY configuration (`dry_allowed_length=4`, `dry_multiplier=0.55`), `xtc_probability=0.0`, mild `repeat_penalty=1.04`, `presence_penalty=0.05`.
  - `logit_bias` restricted strictly to banned AI-slop trigger words and genuinely repeated cross-chapter trigrams (never words from chapter openers/closings).
  - **Targeted Paragraph Repair (Next Upgrade):** Instead of asking an LLM to echo an entire 2,500-word chapter in `humanize_prose()` or `repair_canon_issues()` (where any model risks compressing prose), identify only the offending paragraphs (those with past-tense slips, slop hits, or canon contradictions) and surgically rewrite **only those paragraphs**, splicing them back into the untouched draft. This guarantees **0% prose shrinkage** and preserves 100% of Maxwell's 4B voice!

---

## 6. Model, Sampler & LoRA / FTPO Strategy

### 6.1 Optimal Split Architecture (Local 4B LoRA vs. Frontier/30B+ Planner)
- **Planner / Architect / Auditor / Extractor / Ensemble POV (`30B–70B+` cloud or frontier model):** Needs strong instruction-following, strict JSON reliability, long-range multi-entity reasoning, and 3rd-person limited flexibility. Never use a 4B model for canon auditing or state extraction.
- **Maxwell 1st-Person Drafter (Fine-tuned local `Qwen3.5-4B` QLoRA via `llama-server`):** Ideal for authentic, uncensored, low-cost voice fidelity—**provided** context stays `<= 9,600` chars (~2,400 tokens) inside an 8,192-token `llama-server` window (`-c 8192 --cache-prompt`), leaving ~5,500 tokens of headroom for beat output + KV reuse.
- **Upgrade Path for Local Writer:** Moving from 4B to **8B–14B Q4_K_M** (e.g., Qwen3-8B / Qwen2.5-14B QLoRA on Kaggle T4/P100 or 12–16 GB local GPU) dramatically reduces both verbatim copying of `recent_raw` and circular rumination while keeping inference under 60–90s per chapter.

### 6.2 Critical Bug Found in `kaggle_train/train_ftpo_antislop.py`
Inspecting `train_ftpo_antislop.py` lines 53–65 reveals why FTPO previously degraded generation:
```python
"prompt": f"{prefix_ctx} {trigger_prefix.rstrip()}",
"chosen": f" {chosen_tok}",
"rejected": f" {bad_tok}",
```
It glues an **unrelated** `SLOP_TRIGGERS` prefix (e.g., `"My breath "`) onto the end of a random human sentence `sents[0]` and trains the model to predict `sents[1]`'s original first word (`chosen_tok`, e.g., `"Kozak"`)—creating ungrammatical training pairs like `"My breath Kozak"`!
- **Fix for Next Training Run:** Construct FTPO/DPO pairs from **real** slop occurrences generated by the SFT model vs. human-edited rewrites of the exact same continuation, OR mine real sentence prefixes from Ch. 1–226 that naturally end in `"Not "`, `"Silence "`, `"I "`, `"Maxwell "` so `chosen_tok` is always a grammatically valid human continuation!

---

## 7. Summary of Code Upgrades & Offline Verification

All high-leverage fixes were implemented directly in the workspace without breaking any existing CLI flags in `pipeline.py`:
- **`config.py`:** Added scaling budgets (`CONTEXT_BUDGET_LOCAL_CHARS`, `CONTEXT_BUDGET_CLOUD_CHARS`, `MAX_OPEN_THREADS_ACTIVE`, `BEAT_MIN_WORD_RATIO`, `REWRITE_MIN_WORD_RATIO`, `CUMULATIVE_MIN_WORD_RATIO`, `MIN_SITUATION_CHAPTERS`) and `allow_missing` env-var fallback in `load_credentials()`.
- **`llm_client.py`:** Added persistent `httpx.Client` connection pooling + `close()`, offline-safe credential loading, `last_finish_reason` reset per call, defensive `choices` checks, and bounded non-sticky `tokenize_llama()` caching.
- **`memory.py`:** Added SQLite FTS5 BM25 episodic search (`3.22 ms` at 5,000 ch), priority-tiered KV-cache-friendly `assemble_context()` (eliminating middle-slicing), cross-OS entity path resolution + category normalization, singleton `located_in` graph superseding + edge archival, fuzzy Jaccard thread resolution + `archived_threads.jsonl` GC, relevance-filtered `world_rules.md` & `power_ladder.json` retrieval, atomic JSON writes, mtime caching, and optional stdlib/numpy fallbacks when `networkx`/`sklearn` are absent.
- **`pipeline.py`:** Fixed the prose shrinkage cascade (`0.72` beat floor up to 2 passes, pre-expansion previous-chapter copy gate, `0.80` single-pass + `0.78` cumulative floor), relaxed over-stacked 4B samplers (`dry_allowed_length=4`, `dry_multiplier=0.55`, `xtc_probability=0.0`), restricted `logit_bias` to genuinely repeated trigrams, added `MIN_SITUATION_CHAPTERS = 4` anti-whiplash guard, and wired up `record_arc_motif()`, `arc_pacing_stage()`, and scene-turn rotation.
- **`tests/test_scaling_and_memory.py`:** Added 11 offline unit & 5,000-chapter scaling benchmark tests (`python3 -m unittest discover -s tests -v` — **11/11 passing in 0.28s**).
