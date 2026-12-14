# Master of Time — 5,000+ Chapter Scale Plan

**Goal:** grow the novel from current chapter ~230 to **5,000+ chapters** without quality
collapse, canon drift, or AI-slop accumulation.

**Why the backend can already do it (verified in code):**
- `config.py`: `VOLUME_SIZE = 400` — 10 arcs per Volume/Epoch, explicitly built "for 5,000+ chapter compression".
- Event-driven **Situation engine** (`plan_next_situation`): arcs are open-ended, auto-replanned
  when `exit_conditions` trigger — no fixed template to run out of.
- **Motif cooldown** (`record_arc_motif`): every finished arc records antagonist archetype /
  resolution mechanism / power unlock; future arcs must avoid them → anti-repetition at scale.
- **Story threads** (`story_threads.json`, momentum-ranked): off-screen world simulation keeps
  thousands of characters alive between appearances; 20% Thread-Convergence pressure mode
  periodically collides two of them.
- **Causal DAG obligations** + **invariant guard** (`validate_and_apply_state_patch`): hard
  canon rules block invalid state transitions automatically.
- **Arc GC** (`consolidate_arc_memory`, every 20 chapters) + **volume compression**
  (every 400 chapters): context stays bounded no matter how long the run gets.
- **Cosmology matrix** (`active_domains` / `frontier_domains` / `bridge_axioms` /
  `collision_history`): domain collisions are recorded as discovered canon — the multiverse
  literally expands as you write it.

---

## Genre inventory (from `cosmology_matrix.json`)

**8 Active domains (established/completed genres):**
1. Temporal_Mechanics
2. Quantum_AI_Tech
3. Magic_Runic_Theory
4. Spiritual_Samsara_Karma
5. Divine_Pantheons
6. Demonic_Sins_Occult
7. Alien_Origin_Titans
8. Alternate_History_Empire

**5 Frontier domains (unexplored — the expansion keys):**
1. Dead_Timelines
2. Synthetic_Gods
3. Anti_Magic_Silicon_Civilizations
4. Outer_Dimensional_Auditors
5. Entropic_Void_Architects

**3 bridge axioms discovered so far** (collision_history is empty — first collisions
will be recorded as canon events).

---

## Wave plan (my picks) — 5,000 chapters in 7 waves

| Wave | Chapters | Anchor | Story engine |
|---|---|---|---|
| **W1 — Close the board** | 227–400 | active domains | Resolve Heavenly Event countdown, Erosire/Primordial Sin of Lust, mother–daughter duo, Kozak soulmate scan, Venetia/Drake, Monalisa/Ingra curse. Threads move from *pending* to *converged*. |
| **W2 — Synthetic Gods** | 401–800 | **Synthetic_Gods** (Quantum_AI_Tech × Divine_Pantheons) | The AI/Godhood unlock: Chrono Reserves + Legion-class intelligences cross into divinity. First frontier domain entered → first `collision_history` entries. |
| **W3 — Silicon vs Runic** | 801–1,200 | **Anti_Magic_Silicon_Civilizations** (Magic_Runic_Theory × Alternate_History_Empire) | A machine civilization that *deletes* magic attacks the runic-industrial grid (extends the existing topological-routing axiom). |
| **W4 — Dead Timelines** | 1,201–1,600 | **Dead_Timelines** (Temporal_Mechanics) | Multiverse-collapse saga: erased timelines come back carrying grudges. Maxwell's kills resurrect as enemies. |
| **W5 — The Auditors** | 1,601–2,000 | **Outer_Dimensional_Auditors** (Divine_Pantheons × Spiritual_Samsara_Karma) | Higher-order beings audit gods and karma alike; Maxwell's accrued karmic debt becomes a cosmic liability. |
| **W6 — Entropy's Architects** | 2,001–2,400 | **Entropic_Void_Architects** (Spiritual_Samsara_Karma × Demonic_Sins_Occult) | End-of-entropy cosmology: the Void is *designed*, and the designers collect. |
| **W7 — Collision sequels + deep genre dives** | 2,401–5,000+ | all of the above | Frontier is fully discovered → sequels at higher stakes: Alternate-History empire campaigns, Titan homeworld war, remaining Demonic Sins, pantheon civil wars — driven by populated `collision_history` + motif cooldown (never repeats the same shape twice in a row). |

Each wave = ~10 arcs (40 chapters each) = one Volume at `VOLUME_SIZE = 400`.

---

## Batch mechanics (how we physically get there)

**One batch = 40 chapters (one arc) per Kaggle session:**
- setup ≈ 15 min (pip + GGUF export + serve + smoke)
- generation ≈ 40 × 2.5 min ≈ 100 min
- total ≈ **~2 h per 40-chapter batch**

**Batch cycle (repeat ~120 times to reach 5,000):**
1. Run kernel (`PIPELINE_COUNT=40`)
2. `kaggle kernels output` → download new chapters + summaries + lorebook state
3. **Audit** the batch: canon vs cosmology matrix / story threads / last chapters,
   Maxwell first-person voice, pacing, zero-slop scan; fix defects
4. Merge verified chapters into local `novel/`
5. Rebuild `novel_bundle.tgz`, upload dataset version
6. Re-push kernel → next batch starts
7. Watcher notifies on COMPLETE/ERROR

**Quality gates (three layers):**
- **per chapter (automatic):** anti-slop lint, present-tense/voice lint, Vendi-score
  diversity check, state-patch invariant guard — already in `pipeline.py`
- **per batch of 40:** manual audit pass (me) against canon + threads + summaries
- **per volume of 400:** `consolidate_arc_memory` GC (auto at ch % 20) + volume summary +
  user review checkpoint before the next wave opens

**Throughput estimate:** ~120 batches × 2 h ≈ 240 GPU-hours ≈ **~10 days of continuous
running**, or 3–6 weeks at 1–2 batches per day with audits.

---

## Status log

- 2026-12-10: plan created; batch-capable serve script prepared
  (`PIPELINE_COUNT`, dynamic chapter tracking, correct summary dumping).
- v5 run in flight: chapters 227–230 (arc W1 start) with `EntityState` coercion fix.
