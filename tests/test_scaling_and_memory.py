"""Offline unit & 5,000-chapter scaling tests for the Master of Time Novel Pipeline.

Runs with zero network access using synthetic/mocked LLM responses and isolated temp workspaces:
    python3 -m unittest discover -s tests -v
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

# Ensure project root is importable when invoked from any cwd
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import config
try:
    import llm_client
except ImportError:
    llm_client = None  # type: ignore[assignment]
import memory
import pipeline


class _MockLLM:
    """Deterministic offline mock matching the LLMClient interface used by pipeline.py."""

    def __init__(
        self,
        chat_responses: list[str] | None = None,
        json_responses: list[dict] | None = None,
    ) -> None:
        self._chat_q = list(chat_responses or [])
        self._json_q = list(json_responses or [])
        self.chat_calls: list[dict] = []
        self.json_calls: list[dict] = []
        self.last_finish_reason: str = "stop"
        self.tokenized: list[str] = []

    def tokenize_llama(self, text: str) -> list[int]:
        self.tokenized.append(text)
        return [abs(hash(text)) % 50000 + 1]

    def chat(self, messages, provider="llama", **kwargs) -> str:
        self.chat_calls.append({"messages": messages, "provider": provider, **kwargs})
        self.last_finish_reason = "stop"
        if self._chat_q:
            return self._chat_q.pop(0)
        return "I check the temporal anchor and adjust the grid before anyone else notices."

    def chat_json(self, messages, provider="nvidia", **kwargs) -> dict:
        self.json_calls.append({"messages": messages, "provider": provider, **kwargs})
        if self._json_q:
            return self._json_q.pop(0)
        return {}

    def close(self) -> None:
        pass


class _IsolatedWorkspaceMixin:
    """Redirect all config/memory/pipeline paths to a clean TemporaryDirectory."""

    def _enter_temp_workspace(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        base = Path(self._tmp.name)
        lore = base / "lorebook"
        sums = base / "summaries"
        self._path_overrides = {
            "NOVEL_DIR": base,
            "CHAPTERS_DIR": base / "chapters",
            "LOREBOOK_DIR": lore,
            "CHARACTERS_DIR": lore / "characters",
            "REALMS_DIR": lore / "realms",
            "FACTIONS_DIR": lore / "factions",
            "ARTIFACTS_DIR": lore / "artifacts",
            "SUMMARIES_DIR": sums,
            "CHAPTER_SUMMARIES_DIR": sums / "chapters",
            "ARC_SUMMARIES_DIR": sums / "arcs",
            "ARC_PLANS_DIR": sums / "arc_plans",
            "SITUATIONS_DIR": sums / "situations",
            "VOLUME_SUMMARIES_DIR": sums / "volumes",
            "DRAFTS_DIR": base / "drafts",
            "WORLD_RULES_PATH": lore / "world_rules.md",
            "STYLE_ANCHOR_PATH": lore / "style_anchor.txt",
            "GRAPH_PATH": lore / "story_graph.json",
            "ENTITY_INDEX_PATH": lore / "entity_index.json",
            "OPEN_THREADS_PATH": lore / "open_threads.json",
            "ARCHIVED_THREADS_PATH": lore / "archived_threads.jsonl",
            "ARCHIVED_GRAPH_EDGES_PATH": lore / "archived_graph_edges.jsonl",
            "TIMELINE_PATH": lore / "timeline.json",
            "POWER_LADDER_PATH": lore / "power_ladder.json",
            "RECENT_PATTERNS_PATH": lore / "recent_patterns.json",
            "RECENT_NGRAMS_PATH": lore / "recent_ngrams.json",
            "VECTOR_INDEX_DB_PATH": lore / "vector_chunks.sqlite",
            "CANON_LEDGER_DB_PATH": lore / "canon_ledger.sqlite",
            "STATE_PATCHES_PATH": lore / "state_patches.jsonl",
            "EPISTEMIC_LINKS_PATH": lore / "epistemic_links.json",
            "CAUSAL_DAG_PATH": lore / "causal_dag.json",
            "ARC_MOTIFS_PATH": lore / "arc_motifs.json",
            "EXEMPLAR_BANK_PATH": lore / "exemplar_bank.json",
            "COSMOLOGY_AXIOMS_PATH": lore / "cosmology_axioms.json",
            "COSMOLOGY_MATRIX_PATH": lore / "cosmology_matrix.json",
            "STORY_THREADS_PATH": lore / "story_threads.json",
            "SITUATION_STATE_PATH": lore / "situation_state.json",
            "CHAPTER_TYPES_PATH": lore / "chapter_types.json",
            "ACT_SPINE_PATH": sums / "act_spine.md",
        }
        self._saved: list[tuple[object, str, object]] = []
        for mod in (config, memory, pipeline):
            for attr, val in self._path_overrides.items():
                if hasattr(mod, attr):
                    self._saved.append((mod, attr, getattr(mod, attr)))
                    setattr(mod, attr, val)
        # Update MemoryStore.CATEGORY_DIRS class attribute for this temp workspace
        self._saved_cat_dirs = dict(memory.MemoryStore.CATEGORY_DIRS)
        memory.MemoryStore.CATEGORY_DIRS = {
            "character": self._path_overrides["CHARACTERS_DIR"],
            "realm": self._path_overrides["REALMS_DIR"],
            "faction": self._path_overrides["FACTIONS_DIR"],
            "artifact": self._path_overrides["ARTIFACTS_DIR"],
        }
        config.ensure_dirs()

    def _exit_temp_workspace(self) -> None:
        memory.MemoryStore.CATEGORY_DIRS = self._saved_cat_dirs
        for mod, attr, old_val in self._saved:
            setattr(mod, attr, old_val)
        self._tmp.cleanup()


class TestMemoryScaling(_IsolatedWorkspaceMixin, unittest.TestCase):
    def setUp(self) -> None:
        self._enter_temp_workspace()
        self.mem = memory.MemoryStore()

    def tearDown(self) -> None:
        self._exit_temp_workspace()

    def test_cross_platform_windows_entity_path_resolution(self) -> None:
        """Legacy Windows paths (D:\\COURSE\\novel\\lorebook\\...) resolve cleanly on Linux/tempdir."""
        sheet = memory.EntityState(
            name="Maxwell",
            aliases=["Aspect of Time"],
            category="character|protagonist",
            location="Azula",
            power_tier="Aspect",
            last_updated_chapter=226,
        )
        char_file = self._path_overrides["CHARACTERS_DIR"] / "maxwell.json"
        char_file.write_text(sheet.model_dump_json(indent=2), encoding="utf-8")

        # Simulate legacy Windows entity_index.json entry
        legacy_index = {
            "maxwell": {
                "name": "Maxwell",
                "aliases": ["Aspect of Time"],
                "category": "character|protagonist",
                "location": "Azula",
                "status": "active",
                "power_tier": "Aspect",
                "power_rank_index": 9,
                "last_updated_chapter": 226,
                "path": r"D:\COURSE\novel\lorebook\characters\maxwell.json",
            }
        }
        self._path_overrides["ENTITY_INDEX_PATH"].write_text(json.dumps(legacy_index), encoding="utf-8")
        self.mem._invalidate_cache(self._path_overrides["ENTITY_INDEX_PATH"])

        found = self.mem.find_matching_entities(["Aspect of Time"])
        self.assertEqual(len(found), 1)
        self.assertEqual(found[0].name, "Maxwell")

        # Re-upserting normalizes category and stores a portable relative path
        self.mem.upsert_entity(
            memory.EntityState(name="Maxwell", category="character|faction", location="Arcane Academy", last_updated_chapter=227)
        )
        idx = self.mem._load_entity_index()
        self.assertEqual(idx["maxwell"]["category"], "character")
        self.assertTrue(idx["maxwell"]["path"].startswith("lorebook/"))

    def test_story_graph_located_in_supersedes_different_targets_and_archives(self) -> None:
        """Singleton located_in edges must supersede old locations even when target changes."""
        g = self.mem.graph
        g.graph.clear()
        g.add_relation("Maxwell", "located_in", "Earth", chapter=10)
        g.add_relation("Maxwell", "located_in", "Azula", chapter=180)
        g.add_relation("Maxwell", "located_in", "Arcane Academy", chapter=226)
        g.add_relation("Maxwell", "allied_with", "Kozak", chapter=220)
        g.add_relation("Maxwell", "betrayed", "Kozak", chapter=225)
        g.save()

        active_edges = g.query_subgraph(["Maxwell"], max_edges=20, hops=1)
        # Only Arcane Academy should remain active for located_in
        loc_edges = [e for e in active_edges if "--[located_in]-->" in e]
        self.assertEqual(len(loc_edges), 1)
        self.assertIn("Arcane Academy", loc_edges[0])
        # allied_with Kozak should be superseded by betrayed
        self.assertFalse(any("--[allied_with]--> Kozak" in e for e in active_edges))

        # Arc GC at Ch 500 should archive superseded edges older than EDGE_ARCHIVE_AGE_CHAPTERS
        gc_stats = self.mem.consolidate_arc_memory(current_chapter=500)
        self.assertGreaterEqual(gc_stats["pruned_stale_edges"], 3)
        self.assertTrue(self._path_overrides["ARCHIVED_GRAPH_EDGES_PATH"].exists())

    def test_open_threads_fuzzy_resolution_and_archival(self) -> None:
        """Fuzzy resolution closes open threads despite wording drift; GC archives resolved & stale threads."""
        self.mem.add_open_threads([
            {"chapter": 120, "thread": "Gather rare ingredients for the Spiritual Potion during the Heavenly Event alignment", "status": "open"},
            {"chapter": 50, "thread": "Investigate the ancient alien Black Markers beneath the ocean floor", "status": "open"},
        ])
        # Resolve with rephrased summary (would have failed exact-match before)
        self.mem.add_open_threads([
            {"chapter": 235, "thread": "Spiritual Potion rare ingredients gathered at Heavenly Event alignment", "status": "resolved"},
        ])
        raw_threads = json.loads(self._path_overrides["OPEN_THREADS_PATH"].read_text(encoding="utf-8"))
        self.assertEqual(len(raw_threads), 2)
        resolved = [t for t in raw_threads if t.get("status") == "resolved"]
        self.assertEqual(len(resolved), 1)

        # Add 100 synthetic open threads to test hard cap + archival at Ch 500
        self.mem.add_open_threads([
            {"chapter": 300 + i, "thread": f"Plotline alpha{i} beta{i} gamma{i} delta{i} escalation in realm{i}", "status": "open"}
            for i in range(100)
        ])
        gc = self.mem.consolidate_arc_memory(current_chapter=500, max_active_threads=60)
        self.assertGreater(gc["archived_threads"], 40)
        kept = json.loads(self._path_overrides["OPEN_THREADS_PATH"].read_text(encoding="utf-8"))
        self.assertLessEqual(len(kept), 60)
        self.assertTrue(self._path_overrides["ARCHIVED_THREADS_PATH"].exists())

    def test_world_rules_and_power_ladder_bounded_relevance(self) -> None:
        """Relevance-filtered retrieval keeps prompt size bounded even with 150KB rules & 250 power systems."""
        # Populate 600 world rules (~80KB)
        rules = [
            f"Law alpha{i} beta{i} gamma{i}: domain{i} enforces constraint{i} over conduit{i}."
            for i in range(600)
        ]
        rules.append("Ingra Dragon God suppression requires fifth-circle mages and a Spiritual Potion.")
        added = self.mem.add_world_rules(rules)
        self.assertGreater(added, 500)
        # Re-adding near-duplicate should be deduplicated
        dup_added = self.mem.add_world_rules(["Ingra Dragon God suppression requires fifth-circle mages and Spiritual Potion."])
        self.assertEqual(dup_added, 0)

        rel_rules = self.mem.get_relevant_world_rules(["Ingra"], query="Spiritual Potion suppression", max_chars=1200)
        self.assertLessEqual(len(rel_rules), 1250)
        self.assertIn("Ingra Dragon God suppression", rel_rules)

        # Populate 120 power systems
        for i in range(120):
            self.mem.update_power_ladder(f"Minor Tech System {i}", [f"Tier {i}A", f"Tier {i}B"], [f"Rule {i}"])
        self.mem.update_power_ladder("Azula Magic Circles", ["1st Circle", "5th Circle", "Grand Archmage"], ["Mages sense cloaked drones above 5th Circle"])

        lad = self.mem.get_power_ladder_text(active_entities=["Azula"], query="Grand Archmage circle", max_chars=1000)
        self.assertLessEqual(len(lad), 1050)
        self.assertIn("Azula Magic Circles", lad)

    def test_fts5_bm25_and_assemble_context_speed_at_5000_chapters(self) -> None:
        """At 5,000 synthetic chapter summaries, FTS5 episodic recall and priority-tiered context assembly stay fast & bounded."""
        # Seed 5,000 summaries directly into FTS5 + meta (fast bulk insert) and 5 recent .md files
        conn = self.mem._ensure_canon_ledger_db()
        self.assertTrue(self.mem._ensure_summary_fts(conn))
        rows_fts = [
            (ch, f"Chapter {ch} chronicles faction politics and temporal research in Sector {ch % 97}.")
            for ch in range(1, 5001)
        ]
        rows_fts[1234] = (1235, "Maxwell shattered the Obsidian Chronometer inside the Dead Timeline Vault of Ingra.")
        with conn:
            conn.executemany("INSERT INTO chapter_summaries_fts (chapter, summary) VALUES (?, ?)", rows_fts)
            conn.executemany("INSERT INTO chapter_summaries_meta (chapter, mtime) VALUES (?, ?)", [(ch, 1.0) for ch in range(1, 5001)])
        conn.close()

        # Write 2 recent chapters + lorebook state so assemble_context does real work
        for ch in (4999, 5000):
            (self._path_overrides["CHAPTERS_DIR"] / f"ch_{ch:04d}.md").write_text(
                f"# Chapter {ch}: Final Test\n\nI step into the temporal chamber and check the alignment grid.\n",
                encoding="utf-8",
            )
            self.mem.save_chapter_summary(ch, f"Maxwell prepares the alignment grid in Chapter {ch}.")
        self.mem.upsert_entity(
            memory.EntityState(
                name="Maxwell",
                category="character",
                power_tier="Aspect of Time",
                location="Arcane Academy",
                description="Protagonist manipulating timelines.",
                last_updated_chapter=5000,
            )
        )
        self.mem.save_active_situation({
            "situation_id": "sit_120_ch4995",
            "situation_index": 120,
            "start_chapter": 4995,
            "last_chapter": 5000,
            "status": "CONTINUE",
            "pressure_type": "horizon_intrusion",
            "title": "Dead Timeline Vault",
            "premise": "An erased timeline breaches the Academy.",
            "domains": ["Dead_Timelines", "Temporal_Mechanics"],
            "bridge_axiom": "Dead timelines leak paradox echoes.",
            "exit_conditions": ["Seal the Vault"],
        })

        # Measure FTS5 query + full context assembly time
        t0 = time.perf_counter()
        hits = self.mem.search_episodic_bm25("Obsidian Chronometer Dead Timeline Vault Ingra", exclude_recent_from=4985, top_k=5)
        t_bm25_ms = (time.perf_counter() - t0) * 1000.0

        self.assertTrue(any("Ch 1235" in h for h in hits), f"Expected Ch 1235 in hits, got {hits}")
        self.assertLess(t_bm25_ms, 150.0, f"BM25 took {t_bm25_ms:.1f}ms (target <150ms)")

        t1 = time.perf_counter()
        ctx_local = self.mem.assemble_context(
            5001,
            active_entities=["Maxwell"],
            bm25_query="Obsidian Chronometer Dead Timeline Vault",
            compact_for_local=True,
        )
        t_ctx_ms = (time.perf_counter() - t1) * 1000.0

        self.assertLessEqual(len(ctx_local), config.CONTEXT_BUDGET_LOCAL_CHARS + 50)
        # Never middle-sliced: critical sections must all survive!
        self.assertNotIn("compact context trim", ctx_local)
        self.assertIn("ACTIVE SITUATION BRIEF", ctx_local)
        self.assertIn("ACTIVE LOREBOOK SHEETS", ctx_local)
        self.assertIn("IMMEDIATE PREVIOUS CHAPTERS", ctx_local)
        self.assertLess(t_ctx_ms, 150.0, f"assemble_context took {t_ctx_ms:.1f}ms (target <150ms)")


class TestPipelineGuardsAndCreativity(_IsolatedWorkspaceMixin, unittest.TestCase):
    def setUp(self) -> None:
        self._enter_temp_workspace()
        self.mem = memory.MemoryStore()

    def tearDown(self) -> None:
        self._exit_temp_workspace()

    @unittest.skipIf(llm_client is None, "llm_client module not present in standalone subset")
    def test_llm_client_offline_init_and_finish_reason_reset(self) -> None:
        """LLMClient initializes cleanly without CREDENTIALS.md when using local/env config."""
        with mock.patch.object(config, "CREDENTIALS_PATH", Path(self._tmp.name) / "NONEXISTENT.md"):
            client = llm_client.LLMClient()
            self.assertEqual(client.last_finish_reason, "")
            client.close()

    def test_situation_anti_whiplash_and_motif_recording(self) -> None:
        """ESCALATE_MUTATE on a 1-chapter-old situation must NOT discard it; RESOLVED records motif cooldown."""
        sit = {
            "situation_id": "sit_010_ch230",
            "situation_index": 10,
            "start_chapter": 230,
            "last_chapter": 230,
            "status": "ESCALATE_MUTATE",
            "pressure_type": "thread_convergence",
            "title": "Karmic Scar",
            "premise": "Divine censure hits the Academy.",
            "domains": ["Spiritual_Samsara_Karma", "Divine_Pantheons"],
            "bridge_axiom": "Temporal compression degrades divine authority.",
            "exit_conditions": ["Redirect censure"],
        }
        self.mem.save_active_situation(sit)
        mock_llm = _MockLLM()

        # At Ch 231 (only 1 chapter old < MIN_SITUATION_CHAPTERS=4), keep existing situation without replanning
        kept = pipeline.plan_next_situation(mock_llm, self.mem, chapter_num=231, direction="", provider="nvidia")
        self.assertEqual(kept["situation_id"], "sit_010_ch230")
        self.assertEqual(len(mock_llm.json_calls), 0)

        # Once RESOLVED, plan_next_situation records outgoing motif and creates sit_011
        self.mem.update_situation_status("RESOLVED", 232, "Redirected successfully")
        mock_llm_new = _MockLLM(json_responses=[{
            "title": "Silicon Breach",
            "premise": "An anti-magic silicon probe arrives.",
            "domain_a": "Magic_Runic_Theory",
            "domain_b": "Anti_Magic_Silicon_Civilizations",
            "bridge_axiom": "Null-mana silicon disrupts runic routing.",
            "is_new_axiom": True,
            "recommended_pov_mode": "MAXWELL_MAIN",
            "exit_conditions": ["Neutralize the probe"],
            "consumed_obligations": [],
            "new_causal_hook": "Silicon fleet traces the signal back to Azula.",
        }])
        new_sit = pipeline.plan_next_situation(mock_llm_new, self.mem, chapter_num=233, direction="", provider="nvidia")
        self.assertEqual(new_sit["situation_id"], "sit_011_ch233")
        motifs = self.mem._load_arc_motifs().get("recent_motifs", [])
        self.assertTrue(any(m.get("arc_idx") == 10 for m in motifs))

    def test_draft_chapter_expands_short_beats_and_blocks_prev_chapter_copy(self) -> None:
        """draft_chapter expands under-length beats and catches verbatim copying from ch_{N-1}."""
        prev_chapter = (
            "I inspect the memory stone on the desk while the Academy wards hum quietly in the background. "
            "Kozak explains that the rare ingredients for the Spiritual Potion only appear during the planetary alignment. "
            "I tell him that moving planets into orbit is merely an engineering inconvenience for Legion."
        )
        # Beat 1 returns a short 30-word stub -> expansion adds 220+ words
        short_stub = "I walk down the corridor toward the lab. \"Status report,\" I say. Legion responds immediately."
        expansion = " ".join(f"Concrete sensory detail number {i} unfolds across the Arcane Academy floor." for i in range(35))
        # Beat 2 copies prev_chapter verbatim -> Beat Gate regenerates with fresh prose
        fresh_beat2 = " ".join(f"Brand new tactical maneuver step {i} shifts the entire Academy defense grid." for i in range(42))

        mock_llm = _MockLLM(chat_responses=[short_stub, expansion, prev_chapter, fresh_beat2])
        plan = {
            "chapter_title": "Chapter 233: New Trajectory",
            "chapter_type": "MAXWELL_MAIN",
            "pov_character": "Maxwell",
            "pov_voice_mode": "1st-person present ('I')",
            "scene_turn": "escalation_rupture",
            "beats": ["Beat 1: Enter lab and check status.", "Beat 2: Confront new threat."],
        }
        out = pipeline.draft_chapter(
            mock_llm,
            self.mem,
            context="## STYLE ANCHOR\nDry first-person present.",
            plan=plan,
            word_target=700,
            provider="llama",
            prev_raw_text=prev_chapter,
        )
        self.assertGreaterEqual(len(out.split()), 450)
        self.assertIn("Brand new tactical maneuver", out)
        self.assertNotIn("moving planets into orbit is merely an engineering inconvenience", out)

    def test_humanize_and_repair_prevent_shrinkage_cascade(self) -> None:
        """Rewrites losing >20% word count are rejected, blocking the 0.6*0.6=0.36 collapse."""
        draft = " ".join(f"I step across the marble floor and check sensor {i} with cold precision." for i in range(100))
        shrunken_70pct = " ".join(draft.split()[: int(len(draft.split()) * 0.70)])
        mock_llm = _MockLLM(chat_responses=[shrunken_70pct, shrunken_70pct])

        out_h, _ = pipeline.humanize_prose(mock_llm, self.mem, draft, provider="llama")
        self.assertEqual(out_h, draft)

        out_r = pipeline.repair_canon_issues(
            mock_llm, self.mem, {"active_entities": ["Maxwell"]}, 231, draft, ["Minor tier mismatch"], provider="llama"
        )
        self.assertEqual(out_r, draft)

    def test_logit_bias_ignores_normal_opener_words(self) -> None:
        """_build_local_logit_bias only penalizes repeated trigrams, never normal words from chapter openers."""
        self.mem.record_chapter_ngrams(
            228,
            "I walk through the Arcane Academy corridor toward my office. " * 2,
        )
        self.mem.record_chapter_ngrams(
            229,
            "I check the planetary alignment schedule inside the lab. " * 2,
        )
        mock_llm = _MockLLM()
        bias = pipeline._build_local_logit_bias(mock_llm, self.mem)
        # Slop words should be tokenized, but 'corridor' / 'schedule' (only in 1 chapter) must NOT be penalized
        self.assertNotIn(" corridor", mock_llm.tokenized)
        self.assertNotIn(" schedule", mock_llm.tokenized)
        self.assertGreater(len(bias), 0)

    def test_local_sampler_params_relaxed_for_coherence(self) -> None:
        params = pipeline._local_sampler_params("llama", llm=_MockLLM(), mem=self.mem)
        self.assertIsNotNone(params)
        assert params is not None
        self.assertGreaterEqual(int(params["dry_allowed_length"]), 3)
        self.assertLessEqual(float(params["dry_multiplier"]), 0.65)
        self.assertEqual(float(params["xtc_probability"]), 0.0)



class TestOutOfBoundsMultiverseAndRegressionGuards(_IsolatedWorkspaceMixin, unittest.TestCase):
    def setUp(self) -> None:
        self._enter_temp_workspace()
        self.mem = memory.MemoryStore()

    def tearDown(self) -> None:
        self._exit_temp_workspace()

    def test_power_ladder_never_splits_plain_string_into_chars(self) -> None:
        """Passing a plain str for ranks or rules must never unpack character-by-character."""
        self.mem.update_power_ladder(
            "Personal Power / Disintegration Ability",
            "Transcendent (Maximilien Maxwell)",
            "Maximilien possesses temporal disintegration that bypasses physical durability.",
        )
        raw = json.loads(self._path_overrides["POWER_LADDER_PATH"].read_text(encoding="utf-8"))
        entry = raw["Personal Power / Disintegration Ability"]
        self.assertEqual(entry["ranks"], ["Transcendent (Maximilien Maxwell)"])
        self.assertEqual(
            entry["rules"],
            ["Maximilien possesses temporal disintegration that bypasses physical durability."],
        )

        # Also test extract_and_commit_state with bare strings returned by an LLM
        mock_llm = _MockLLM(json_responses=[{
            "summary": "Maxwell tests a Toon-Force counter in an Outer-Wall Breach.",
            "situation_status": "CONTINUE",
            "situation_status_reason": "Still testing.",
            "entities": [],
            "relations": [],
            "timeline_events": [],
            "open_threads": [],
            "power_ladder_updates": [{
                "system": "Toon-Force / Absurdist Causality System",
                "ranks": "Fourth-Wall Gag Sovereign",
                "rules": "Stale-Joke Decay cancels repeated temporal gags immediately.",
            }],
            "world_rules_additions": "Zero-audience suppression collapses toon-force immunity instantly.",
            "canon_laws": [{
                "category": "power_law",
                "entities": "Maxwell",
                "rule_text": "Retcon-Immune Bleed Zones disable Maxwell's paradox safety switch.",
            }],
            "epistemic_links": [],
            "state_patches": [],
        }])
        pipeline.extract_and_commit_state(mock_llm, self.mem, chapter_num=236, final_text="Test chapter.", provider="nvidia")
        raw2 = json.loads(self._path_overrides["POWER_LADDER_PATH"].read_text(encoding="utf-8"))
        tf = raw2["Toon-Force / Absurdist Causality System"]
        self.assertEqual(tf["ranks"], ["Fourth-Wall Gag Sovereign"])
        self.assertEqual(tf["rules"], ["Stale-Joke Decay cancels repeated temporal gags immediately."])
        laws = self.mem.query_canon_laws(["Maxwell"], limit=5)
        self.assertTrue(any("Retcon-Immune Bleed Zones" in lw for lw in laws))

    def _load_repo_or_synth_lore(self, fname: str):
        repo_file = ROOT_DIR / "lorebook" / fname
        if repo_file.exists():
            return json.loads(repo_file.read_text(encoding="utf-8"))
        if fname == "cosmology_matrix.json":
            return {
                "active_domains": [
                    "Temporal_Causality_Core",
                    "Xianxia_Dao_Cultivation",
                    "Toon_Force_Absurdist_Realms",
                    "Cosmic_Abstract_Tribunals",
                    "Post_Aspectual_Out_Of_Bounds",
                    "Anti_Canon_Retcon_Bleed_Zones",
                ],
                "frontier_domains": [
                    "Post_Aspectual_Out_Of_Bounds",
                    "Anti_Canon_Retcon_Bleed_Zones",
                    "Toon_Force_Absurdist_Realms",
                    "Cosmic_Abstract_Tribunals",
                ],
                "bridge_axioms": [
                    {
                        "name": "Gag Over Decree",
                        "domains": ["Toon_Force_Absurdist_Realms", "Cosmic_Abstract_Tribunals"],
                        "axiom": "Gag logic bypasses rigid tribunal verdicts only while absurdity holds.",
                    },
                    {
                        "name": "Retcon-Immune Bleed Zones",
                        "domains": ["Anti_Canon_Retcon_Bleed_Zones"],
                        "axiom": "Retcon-Immune Bleed Zones disable temporal paradox safety switches.",
                    },
                    {
                        "name": "Post-Aspectual Ceiling",
                        "domains": ["Post_Aspectual_Out_Of_Bounds", "Cosmic_Abstract_Tribunals"],
                        "axiom": "Beyond the Aspectual ceiling, qualitative axioms override raw tier numbers.",
                    },
                ],
                "collision_history": [],
            }
        if fname == "cosmology_axioms.json":
            return [
                {
                    "id": "ax_oob_1",
                    "name": "Post-Aspectual Qualitative Override",
                    "rule": "Post-Aspectual Out-of-Bounds axioms override raw tier numbers.",
                    "domains": ["Post_Aspectual_Out_Of_Bounds"],
                }
            ]
        if fname == "power_ladder.json":
            out = {"Post-Aspectual / Out-of-Bounds Supremacy": {"ranks": ["Outer-Wall Breacher"], "rules": ["Beyond the Aspectual ceiling, qualitative axioms override raw tier numbers."]}}
            out.update({
                f"System_{i}": {
                    "ranks": [f"Tier_{i}_A", f"Tier_{i}_B"],
                    "rules": [f"Rule for system {i} governing causality and anchor integrity."],
                }
                for i in range(60)
            })
            return out
        if fname == "story_threads.json":
            return []
        return {}

    @unittest.skipUnless(
        (ROOT_DIR / "lorebook" / "power_ladder.json").exists(),
        "Repo lorebook/ JSON data files not present in standalone archive",
    )
    def test_repo_lorebook_json_integrity_and_multiverse_expansion(self) -> None:
        """Real repo lorebook JSONs must be valid, corruption-free, and contain expanded multiverse systems."""
        repo_lore = ROOT_DIR / "lorebook"
        ladder = json.loads((repo_lore / "power_ladder.json").read_text(encoding="utf-8"))
        for sys_name, info in ladder.items():
            self.assertIsInstance(info, dict, f"{sys_name} must be a dict")
            for field in ("ranks", "rules"):
                vals = info.get(field, [])
                self.assertIsInstance(vals, list, f"{sys_name}.{field} must be a list")
                single_chars = [x for x in vals if isinstance(x, str) and len(x) == 1]
                self.assertLessEqual(
                    len(single_chars),
                    2,
                    f"Char-split corruption detected in {sys_name}.{field}: {vals[:15]}",
                )

        # Verify both previously corrupted entries are clean
        self.assertGreaterEqual(len(ladder["Personal Power / Disintegration Ability"]["rules"]), 2)
        self.assertGreaterEqual(len(ladder["Divine vs. Karmic Tier System"]["rules"]), 2)
        for required_sys in (
            "Post-Aspectual / Out-of-Bounds Supremacy",
            "Cosmic Abstract Tribunals & Living Equations",
            "Toon-Force / Absurdist Causality System",
            "Xianxia Dao & Conceptual Cultivation",
            "Shonen Bloodline & Domain Arena System",
            "Symbiotic Bio-Hive & Techno-Organic Swarm",
            "Anti-Canon & Meta-Narrative Script Layer",
            "Digital Game System / LitRPG Substrates",
        ):
            self.assertIn(required_sys, ladder)

        matrix = json.loads((repo_lore / "cosmology_matrix.json").read_text(encoding="utf-8"))
        self.assertGreaterEqual(len(matrix["active_domains"]), 14)
        self.assertGreaterEqual(len(matrix["frontier_domains"]), 16)
        self.assertGreaterEqual(len(matrix["bridge_axioms"]), 15)

    def test_cosmology_matrix_dynamic_sampling_and_budget_bounds(self) -> None:
        """Dynamic cosmology sampling stays strictly within char budgets and surfaces relevant axioms."""
        repo_matrix = self._load_repo_or_synth_lore("cosmology_matrix.json")
        self.mem.save_cosmology_matrix(repo_matrix)

        local_txt = self.mem.get_cosmology_matrix_text(
            limit_collisions=2,
            query="Toon-Force gag logic Cosmic Tribunal",
            focus_domains=["Toon_Force_Absurdist_Realms", "Cosmic_Abstract_Tribunals"],
            max_chars=config.MAX_COSMOLOGY_MATRIX_CHARS_LOCAL,
            max_active_domains=6,
            max_frontier_domains=4,
            max_axioms=3,
            prioritize_frontier=True,
        )
        self.assertLessEqual(len(local_txt), config.MAX_COSMOLOGY_MATRIX_CHARS_LOCAL)
        self.assertIn("Toon_Force_Absurdist_Realms", local_txt)
        self.assertIn("Cosmic_Abstract_Tribunals", local_txt)
        self.assertIn("Bridge Axioms:", local_txt)

        cloud_txt = self.mem.get_cosmology_matrix_text(
            limit_collisions=5,
            query="Retcon Bleed Zone paradox safety switch",
            focus_domains=["Anti_Canon_Retcon_Bleed_Zones"],
            max_chars=config.MAX_COSMOLOGY_MATRIX_CHARS_CLOUD,
            prioritize_frontier=True,
        )
        self.assertLessEqual(len(cloud_txt), config.MAX_COSMOLOGY_MATRIX_CHARS_CLOUD)
        self.assertIn("Anti_Canon_Retcon_Bleed_Zones", cloud_txt)
        self.assertIn("Retcon-Immune Bleed Zones", cloud_txt)

    def test_cross_verse_breach_pressure_mode_and_plan_situation_bounds(self) -> None:
        """Pressure mixer supports cross_verse_breach; plan_next_situation keeps prompts bounded & guards canon."""
        seen_modes = set()
        for val in (0.10, 0.50, 0.72, 0.95):
            with mock.patch("pipeline.random.random", return_value=val):
                k, _ = pipeline._pick_pressure_mode(chapter_num=5001)
                seen_modes.add(k)
        self.assertEqual(
            seen_modes,
            {"butterfly_fallout", "horizon_intrusion", "cross_verse_breach", "thread_convergence"},
        )

        # Load full expanded cosmology into temp workspace (or synthetic fixture offline)
        self.mem.save_cosmology_matrix(self._load_repo_or_synth_lore("cosmology_matrix.json"))
        self._path_overrides["COSMOLOGY_AXIOMS_PATH"].write_text(
            json.dumps(self._load_repo_or_synth_lore("cosmology_axioms.json")),
            encoding="utf-8",
        )
        self.mem.upsert_entity(
            memory.EntityState(name="Maxwell", category="character", power_tier="Aspect of Time", last_updated_chapter=5000)
        )

        mock_llm = _MockLLM(json_responses=[
            # First response invents "Agent Vance" -> canon guard must catch and replan!
            {
                "title": "Toon Tribunal Breach",
                "premise": "Agent Vance drags Maxwell into a Toon-Force court.",
                "domain_a": "Toon_Force_Absurdist_Realms",
                "domain_b": "Cosmic_Abstract_Tribunals",
                "bridge_axiom": "Gag logic bypasses rigid tribunal verdicts only while absurdity holds.",
                "is_new_axiom": False,
                "world_line_id": "outer_toon_court_01",
                "recommended_pov_mode": "MAXWELL_MAIN",
                "exit_conditions": ["Collapse the gag field"],
                "consumed_obligations": [],
                "new_causal_hook": "Tribunal flags Maxwell as an Out-of-Bounds anomaly.",
            },
            {
                "title": "Toon Tribunal Breach",
                "premise": "Maxwell breaches into an Outer-Wall tribunal where slapstick physics overrides cosmic law.",
                "domain_a": "Toon_Force_Absurdist_Realms",
                "domain_b": "Cosmic_Abstract_Tribunals",
                "bridge_axiom": "Gag logic bypasses rigid tribunal verdicts only while absurdity holds.",
                "is_new_axiom": False,
                "world_line_id": "outer_toon_court_01",
                "recommended_pov_mode": "MAXWELL_MAIN",
                "exit_conditions": "Collapse the gag field with zero-audience isolation",
                "consumed_obligations": [],
                "new_causal_hook": "Tribunal flags Maxwell as an Out-of-Bounds anomaly.",
            },
        ])
        with mock.patch("pipeline.random.random", return_value=0.72):
            sit = pipeline.plan_next_situation(mock_llm, self.mem, chapter_num=5001, direction="Cross-verse tribunal", provider="nvidia")
        self.assertEqual(sit["pressure_type"], "cross_verse_breach")
        self.assertEqual(sit["world_line_id"], "outer_toon_court_01")
        self.assertEqual(sit["exit_conditions"], ["Collapse the gag field with zero-audience isolation"])
        self.assertEqual(len(mock_llm.json_calls), 2)
        sent_prompt = mock_llm.json_calls[0]["messages"][1]["content"]
        self.assertLess(len(sent_prompt), config.CONTEXT_BUDGET_CLOUD_CHARS)

    def test_assemble_context_respects_local_and_cloud_budgets_with_expanded_cosmology(self) -> None:
        """Full expanded cosmology + 251 power systems must remain within local (9600) and cloud (26000) budgets."""
        for fname, key in (
            ("cosmology_matrix.json", "COSMOLOGY_MATRIX_PATH"),
            ("cosmology_axioms.json", "COSMOLOGY_AXIOMS_PATH"),
            ("power_ladder.json", "POWER_LADDER_PATH"),
            ("story_threads.json", "STORY_THREADS_PATH"),
        ):
            self._path_overrides[key].write_text(
                json.dumps(self._load_repo_or_synth_lore(fname)),
                encoding="utf-8",
            )
        self.mem.upsert_entity(
            memory.EntityState(name="Maxwell", category="character", power_tier="Outer-Wall Breacher", last_updated_chapter=5000)
        )
        self.mem.save_active_situation({
            "situation_id": "sit_200_ch5000",
            "situation_index": 200,
            "start_chapter": 5000,
            "last_chapter": 5000,
            "status": "CONTINUE",
            "pressure_type": "cross_verse_breach",
            "title": "Post-Aspectual Fracture",
            "premise": "Maxwell enters an Out-of-Bounds realm where qualitative axioms override raw tier numbers.",
            "domains": ["Post_Aspectual_Out_Of_Bounds", "Cosmic_Abstract_Tribunals"],
            "world_line_id": "oob_layer_zero",
            "bridge_axiom": "Beyond the Aspectual ceiling, numeric energy magnitude stops scaling.",
            "exit_conditions": ["Stabilize Reality Anchor"],
        })

        ctx_local = self.mem.assemble_context(
            5001,
            active_entities=["Maxwell"],
            bm25_query="Post-Aspectual Out-of-Bounds Cosmic Tribunal Reality Anchor",
            compact_for_local=True,
        )
        ctx_cloud = self.mem.assemble_context(
            5001,
            active_entities=["Maxwell"],
            bm25_query="Post-Aspectual Out-of-Bounds Cosmic Tribunal Reality Anchor",
            compact_for_local=False,
        )
        self.assertLessEqual(len(ctx_local), config.CONTEXT_BUDGET_LOCAL_CHARS + 50)
        self.assertLessEqual(len(ctx_cloud), config.CONTEXT_BUDGET_CLOUD_CHARS + 50)
        self.assertIn("Post-Aspectual", ctx_cloud)
        self.assertIn("ACTIVE SITUATION BRIEF", ctx_local)

    def test_maxwell_only_and_bare_string_active_entities_preserved(self) -> None:
        """--maxwell-only locks POV to MAXWELL_MAIN 1st-person present and handles bare str active_entities."""
        mock_llm = _MockLLM(json_responses=[{
            "chapter_title": "Chapter 5002: Anchor Lock",
            "chapter_type": "ENSEMBLE_POV",
            "pov_character": "Ingra",
            "pov_voice_mode": "3rd-person limited PRESENT",
            "scene_turn": "escalation_rupture",
            "chapter_pattern": "cross-verse breach",
            "mature_scene": False,
            "active_entities": "Ingra",
            "beats": ["Beat 1: Confront the Outer-Wall breach."],
        }])
        plan = pipeline.architect_beats(
            mock_llm,
            self.mem,
            chapter_num=5002,
            direction="Stay on Maxwell",
            provider="nvidia",
            maxwell_only=True,
        )
        self.assertEqual(plan["chapter_type"], "MAXWELL_MAIN")
        self.assertEqual(plan["pov_character"], "Maxwell")
        self.assertIn("1st-person present", plan["pov_voice_mode"])
        self.assertEqual(plan["active_entities"], ["Maxwell", "Ingra"])

    def test_world_line_sharding_and_imminent_convergence(self) -> None:
        """world_line_id filters foreign threads/edges while preserving prime and imminent convergences."""
        self.mem.graph.add_relation("Maxwell", "fights", "Tribunal", chapter=999, world_line_id="verse_b")
        self.mem.graph.add_relation("Maxwell", "leads", "Legion", chapter=999, world_line_id="prime")
        self.mem.graph.add_relation("Maxwell", "rivals", "DaoLord", chapter=999, world_line_id="verse_c")
        lines = self.mem.graph.query_subgraph(["Maxwell"], world_line_id="verse_b")
        joined = "\n".join(lines)
        self.assertIn("Tribunal", joined)
        self.assertIn("Legion", joined)
        self.assertNotIn("DaoLord", joined)

        self.mem.upsert_story_thread({
            "thread_id": "t_b", "lead_entity_id": "Tribunal", "world_line_id": "verse_b",
            "momentum": 5, "collision_distance_to_maxwell": "near",
        })
        self.mem.upsert_story_thread({
            "thread_id": "t_c", "lead_entity_id": "DaoLord", "world_line_id": "verse_c",
            "momentum": 9, "collision_distance_to_maxwell": "imminent",
        })
        self.mem.upsert_story_thread({
            "thread_id": "t_d", "lead_entity_id": "SlimeKing", "world_line_id": "verse_d",
            "momentum": 3, "collision_distance_to_maxwell": "distant",
        })
        txt = self.mem.get_story_threads_text(limit=10, world_line_id="verse_b")
        self.assertIn("t_b", txt)
        self.assertIn("t_c", txt)
        self.assertNotIn("t_d", txt)

    def test_power_ladder_consolidate_and_anchor_telemetry(self) -> None:
        """consolidate_power_ladder merges near-duplicates, strips short rules, and anchor/telemetry work."""
        self._path_overrides["POWER_LADDER_PATH"].write_text(
            json.dumps({
                "Maxwell Personal Tier": {"ranks": ["Initiate", "Aspect"], "rules": ["Valid temporal rule here."]},
                "Maxwell's Personal Power Tier": {"ranks": ["Out-of-Bounds"], "rules": ["bad", "Valid temporal rule here."]},
            }),
            encoding="utf-8",
        )
        self.mem._invalidate_cache(self._path_overrides["POWER_LADDER_PATH"])
        stats = self.mem.consolidate_power_ladder()
        self.assertGreaterEqual(stats["merged_systems"], 1)
        self.assertGreaterEqual(stats["pruned_rules"], 1)

        val = self.mem.adjust_reality_anchor(-75, chapter_num=235, reason="Outer-Wall breach")
        self.assertEqual(val, 25)
        ctx = self.mem.assemble_context(235, ["Maxwell"], compact_for_local=False)
        self.assertIn("REALITY ANCHOR", ctx)
        self.assertIn("CRITICAL <30", ctx)

    def test_titled_entity_guard_and_epoch_config(self) -> None:
        """_invented_agent_names catches non-canon titled figures and EPOCH_SIZE is configured."""
        bad = pipeline._invented_agent_names(
            "Lord Vaelor and Arbiter Kael meet Maxwell and Agent Smith.",
            ["Maxwell", "Ingra"],
        )
        self.assertIn("Vaelor", bad)
        self.assertIn("Kael", bad)
        self.assertIn("Smith", bad)
        self.assertNotIn("Maxwell", bad)
        self.assertEqual(config.EPOCH_SIZE, 2000)



class TestReviewFixesAndLatencyGuards(unittest.TestCase):
    """Offline tests for codebase review bug fixes, rollback hygiene, and T4 latency optimizations."""

    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.base = Path(self.tmp.name)
        self._path_overrides = {
            "CHAPTERS_DIR": self.base / "chapters",
            "LOREBOOK_DIR": self.base / "lorebook",
            "CHARACTERS_DIR": self.base / "lorebook" / "characters",
            "REALMS_DIR": self.base / "lorebook" / "realms",
            "FACTIONS_DIR": self.base / "lorebook" / "factions",
            "ARTIFACTS_DIR": self.base / "lorebook" / "artifacts",
            "ENTITY_INDEX_PATH": self.base / "lorebook" / "entity_index.json",
            "ACT_SPINE_PATH": self.base / "summaries" / "act_spine.md",
            "SUMMARIES_DIR": self.base / "summaries",
            "CHAPTER_SUMMARIES_DIR": self.base / "summaries" / "chapters",
            "ARC_SUMMARIES_DIR": self.base / "summaries" / "arcs",
            "VOLUME_SUMMARIES_DIR": self.base / "summaries" / "volumes",
            "MACRO_ACT_SPINE_PATH": self.base / "summaries" / "macro_act_spine.md",
            "BEAT_CACHE_DIR": self.base / "lorebook" / "beat_plans_cache",
            "TIMELINE_PATH": self.base / "lorebook" / "timeline.json",
            "OPEN_THREADS_PATH": self.base / "lorebook" / "open_threads.json",
            "POWER_LADDER_PATH": self.base / "lorebook" / "power_ladder.json",
            "WORLD_RULES_PATH": self.base / "lorebook" / "world_rules.md",
            "STORY_GRAPH_PATH": self.base / "lorebook" / "story_graph.json",
            "CANON_LEDGER_DB_PATH": self.base / "lorebook" / "canon_ledger.sqlite",
            "VECTOR_INDEX_DB_PATH": self.base / "lorebook" / "vector_chunks.sqlite",
            "RECENT_NGRAMS_PATH": self.base / "lorebook" / "recent_ngrams.json",
            "RECENT_PATTERNS_PATH": self.base / "lorebook" / "recent_patterns.json",
            "STYLE_BASELINE_PATH": self.base / "lorebook" / "style_baseline.json",
            "STYLE_EXAMPLES_PATH": self.base / "lorebook" / "style_examples.json",
            "SITUATION_STATE_PATH": self.base / "lorebook" / "situation_state.json",
            "ARC_MOTIFS_PATH": self.base / "lorebook" / "arc_motifs.json",
            "CAUSAL_DAG_PATH": self.base / "lorebook" / "causal_dag.json",
            "EPISTEMIC_LINKS_PATH": self.base / "lorebook" / "epistemic_links.json",
            "CHAPTER_TYPES_PATH": self.base / "lorebook" / "chapter_types.json",
            "COSMOLOGY_MATRIX_PATH": self.base / "lorebook" / "cosmology_matrix.json",
            "COSMOLOGY_AXIOMS_PATH": self.base / "lorebook" / "cosmology_axioms.json",
            "STORY_THREADS_PATH": self.base / "lorebook" / "story_threads.json",
            "STATE_PATCHES_PATH": self.base / "lorebook" / "state_patches.jsonl",
            "ARCHIVED_TIMELINE_PATH": self.base / "lorebook" / "archived_timeline.jsonl",
            "ARCHIVED_THREADS_PATH": self.base / "lorebook" / "archived_threads.jsonl",
        }
        self._patchers = []
        for attr, val in self._path_overrides.items():
            for mod in (config, memory, pipeline):
                if hasattr(mod, attr):
                    p = mock.patch.object(mod, attr, val)
                    p.start()
                    self._patchers.append(p)
        config.ensure_dirs()
        self.mem = memory.MemoryStore()

    def tearDown(self) -> None:
        for p in reversed(self._patchers):
            p.stop()
        self.tmp.cleanup()

    def test_fallback_multidigraph_per_pair_key_isolation(self) -> None:
        """_FallbackMultiDiGraph must scope integer edge keys per (u, v) pair without collisions."""
        g = memory._FallbackMultiDiGraph()
        g.add_edge("Maxwell", "Ingra", key=0, relation="ally", chapter=10)
        g.add_edge("Maxwell", "Rufus", key=0, relation="mentor", chapter=11)
        g.add_edge("Maxwell", "Ingra", key=1, relation="protects", chapter=12)
        self.assertEqual(g.number_of_nodes(), 3)
        self.assertEqual(g.number_of_edges(), 3)
        self.assertTrue(g.has_node("Maxwell"))
        self.assertTrue(g.has_edge("Maxwell", "Rufus"))
        self.assertIn("Ingra", g)
        self.assertEqual(len(g), 3)
        # Re-updating same (u, v, key) updates in place rather than colliding with another pair
        g.add_edge("Maxwell", "Ingra", key=0, relation="ally", chapter=15)
        self.assertEqual(g.number_of_edges(), 3)
        edges_for_rufus = list(g.edges(["Maxwell"], data=True))
        self.assertTrue(any(v == "Rufus" and d["relation"] == "mentor" for _, v, d in edges_for_rufus))
        g.clear()
        self.assertEqual(g.number_of_nodes(), 0)
        self.assertEqual(g.number_of_edges(), 0)

    def test_rollback_to_chapter_cleans_sqlite_graph_and_json_stores(self) -> None:
        """rollback_to_chapter prunes > keep_up_to across SQLite, GraphRAG, and JSON stores and restores superseded edges."""
        # Chapter 10 baseline state
        self.mem.graph.add_relation("Maxwell", "located_in", "Lab", chapter=10)
        self.mem.add_canon_law("world_rule", ["Maxwell"], "Law from ch10", 10)
        self.mem.save_chapter_summary(10, "Chapter 10 summary at the Lab.")
        self.mem.index_chapter_vectors(10, "Maxwell stands inside the Lab checking the chronometer. " * 20)
        self.mem.add_timeline_events([{"chapter": 10, "event": "Maxwell enters Lab", "world_line_id": "prime", "mc_loop_index": 1}])
        self.mem.add_open_threads([{"thread": "Lab anomaly", "status": "open", "opened_chapter": 10}])
        self.mem.record_chapter_ngrams(10, "Maxwell stands inside the Lab checking the chronometer today.")
        self.mem.record_chapter_pattern(10, "investigation", "dialogue")
        self.mem.save_chapter_type(10, "MAXWELL_MAIN", "Lab Entry")
        self.mem.add_causal_arc_event("ev_10", 0, 10, "Lab core destabilizes")
        self.mem.record_epistemic_link("Ingra", "Maxwell", "Lab Architect", chapter=10)
        self.mem.validate_and_apply_state_patch(memory.ChapterStatePatch(chapter=10, ops=[]))

        # Chapter 11 state (will be rolled back!)
        self.mem.graph.add_relation("Maxwell", "located_in", "Citadel", chapter=11)
        self.mem.add_canon_law("world_rule", ["Maxwell"], "Law from ch11", 11)
        self.mem.save_chapter_summary(11, "Chapter 11 summary at the Citadel.")
        self.mem.index_chapter_vectors(11, "Maxwell teleports to the Citadel spire. " * 20)
        self.mem.add_timeline_events([{"chapter": 11, "event": "Maxwell reaches Citadel", "world_line_id": "prime", "mc_loop_index": 2}])
        self.mem.add_open_threads([{"thread": "Citadel breach", "status": "open", "opened_chapter": 11}, {"thread": "Lab anomaly", "status": "resolved", "resolved_chapter": 11}])
        self.mem.record_chapter_ngrams(11, "Maxwell teleports to the Citadel spire right now.")
        self.mem.record_chapter_pattern(11, "combat", "escalation")
        self.mem.save_chapter_type(11, "ENSEMBLE_POV", "Citadel Alarm")
        self.mem.add_causal_arc_event("ev_11", 0, 11, "Citadel alarm triggers")
        self.mem.record_epistemic_link("Ingra", "Maxwell", "Citadel Intruder", chapter=11)
        self.mem.validate_and_apply_state_patch(memory.ChapterStatePatch(chapter=11, ops=[]))
        self.mem.save_active_situation({"situation_id": "sit_11", "start_chapter": 11, "last_chapter": 11, "title": "Citadel"})

        stats = self.mem.rollback_to_chapter(10)
        self.assertGreaterEqual(stats["graph_edges_removed"], 1)
        self.assertGreaterEqual(stats["graph_edges_restored"], 1)
        self.assertEqual(stats["canon_laws_removed"], 1)
        self.assertEqual(stats["summary_files_removed"], 1)
        self.assertGreaterEqual(stats["vector_chunks_removed"], 1)

        # Graph must have restored Maxwell -> Lab and removed Maxwell -> Citadel
        sub = "\n".join(self.mem.graph.query_subgraph(["Maxwell"]))
        self.assertIn("Lab", sub)
        self.assertNotIn("Citadel", sub)

        # Canon laws & summaries must only contain ch10
        laws = self.mem.query_canon_laws(["Maxwell"], limit=10)
        self.assertTrue(any("ch10" in lw for lw in laws))
        self.assertFalse(any("ch11" in lw for lw in laws))
        self.assertFalse((self._path_overrides["CHAPTER_SUMMARIES_DIR"] / "ch_0011.md").exists())

        # Timeline, threads, situation, patches rolled back cleanly
        tl = json.loads(self._path_overrides["TIMELINE_PATH"].read_text(encoding="utf-8"))
        self.assertEqual([e["chapter"] for e in tl], [10])
        threads = json.loads(self._path_overrides["OPEN_THREADS_PATH"].read_text(encoding="utf-8"))
        self.assertEqual([t["thread"] for t in threads], ["Lab anomaly"])
        self.assertEqual(threads[0]["status"], "open")
        self.assertIsNone(self.mem.load_active_situation())
        self.assertEqual(len(self.mem.get_all_chapter_types()), 1)

    def test_upgraded_present_tense_and_pov_linter(self) -> None:
        """lint_present_tense_and_voice catches lowercase mid-sentence past slips & Maxwell 3rd-person POV while ignoring dialogue."""
        prose = (
            '"He walked away yesterday and whispered my name," I say calmly.\n\n'
            'Then he walked toward the doorway while she watched the console. '
            "Maxwell's eyes narrow as Maxwell turns back to the timer."
        )
        res = memory.lint_present_tense_and_voice(prose, pov_character="", chapter_type="MAXWELL_MAIN")
        self.assertGreaterEqual(res["past_tense_slips"], 2)
        self.assertGreaterEqual(res["pov_3rd_slips"], 2)

        clean_prose = (
            '"He walked away yesterday," I say, tapping the chronometer.\n\n'
            'I step toward the doorway while she watches the console.'
        )
        clean_res = memory.lint_present_tense_and_voice(clean_prose, pov_character="Maxwell", chapter_type="MAXWELL_MAIN")
        self.assertEqual(clean_res["past_tense_slips"], 0)
        self.assertEqual(clean_res["pov_3rd_slips"], 0)

    def test_anti_repetition_helpers_and_beat_gate_opener_acceptance(self) -> None:
        """Title dedup, opener Jaccard, intra-beat loop ratio, and Beat Gate opener-only acceptance all work."""
        self.assertTrue(pipeline._title_is_duplicate("Chapter 12: Shattered Clockwork", ["Chapter 9: Shattered Clockwork"]))
        self.assertFalse(pipeline._title_is_duplicate("Chapter 12: Glass Horizon", ["Chapter 9: Shattered Clockwork"]))

        self.assertTrue(
            pipeline._shares_recent_opener(
                "Cold rain hammers the steel roof above the vault. I check my watch.",
                'Ch 9 | Open: "Cold rain hammers the steel roof over the vault door." | End: "Done."',
                "",
            )
        )
        self.assertFalse(
            pipeline._shares_recent_opener(
                "Ingra slides a cracked silver compass across the workbench.",
                'Ch 9 | Open: "Cold rain hammers the steel roof over the vault door." | End: "Done."',
                "",
            )
        )

        looping = (
            "I stare at the silver dial on my wrist and count the seconds. "
            "I stare at the silver dial on my wrist and count the seconds. "
            "I stare at the silver dial on my wrist and count the seconds. "
            "I stare at the silver dial on my wrist and count the seconds."
        )
        self.assertGreaterEqual(pipeline._internal_repeat_ratio(looping), 0.30)

        # Beat Gate: when ONLY opener_repeat triggers (overlap=0, prev_copy=0, self_loop=0),
        # a retry with a fresh opener must be accepted (regression test for old 0.0 < 0.0 bug).
        (self._path_overrides["CHAPTERS_DIR"] / "ch_0009.md").write_text("# Chapter 9: Prev\n\nThe hum of the generator fills the basement lab.\n", encoding="utf-8")
        beat1_dup_opener = (
            "The hum of the generator fills the basement lab. "
            + " ".join(f"alpha{i} checks sensor {i} with steady focus." for i in range(60))
        )
        beat1_fresh_opener = (
            "Ingra drops a brass key onto the steel bench beside my elbow. "
            + " ".join(f"beta{i} inspects conduit {i} along the concrete wall." for i in range(60))
        )
        mock_llm = _MockLLM(chat_responses=[beat1_dup_opener, beat1_fresh_opener])
        plan = {
            "chapter_title": "Chapter 10: Fresh Opener",
            "chapter_type": "MAXWELL_MAIN",
            "pov_character": "Maxwell",
            "pov_voice_mode": "1st-person present (Maxwell)",
            "active_entities": ["Maxwell", "Ingra"],
            "beats": ["Beat 1: Inspect the conduit with Ingra."],
            "mature_scene": False,
        }
        prev_raw = (self._path_overrides["CHAPTERS_DIR"] / "ch_0009.md").read_text(encoding="utf-8")
        draft = pipeline.draft_chapter(
            mock_llm, self.mem, context="", plan=plan, word_target=220, provider="llama", prev_raw_text=prev_raw
        )
        self.assertIn("Ingra drops a brass key", draft)
        self.assertNotIn("The hum of the generator fills the basement lab", draft)

    def test_targeted_paragraph_humanize_patches_only_flagged_paragraphs(self) -> None:
        """humanize_prose uses targeted paragraph repair for localized tense/POV slips with 0% shrinkage."""
        clean_paras = [
            "Silence holds. I check the gauge on the bench, watching the amber needle shudder across three calibrated ticks before settling flat.",
            "Nothing moves outside the vault door.",
            "I tap the brass casing twice, listen to the hollow ring echo through the chamber, and log the variance in my notebook.",
            "The air smells of ozone and cold copper.",
            "Every second counts when the temporal drift starts climbing past the red line on the primary regulator dial.",
            "I breathe out slowly and steady my hand.",
        ]
        bad_para = "Then he walked across the floor while Maxwell turns the brass valve and she watched in silence."
        draft = "# Chapter 15: Brass Valve\n\n" + "\n\n".join(clean_paras[:3] + [bad_para] + clean_paras[3:])
        fixed_para = "Then he walks across the floor while I turn the brass valve and she watches in silence."

        mock_llm = _MockLLM(chat_responses=[f"[P1]\n{fixed_para}"])
        result, _metrics = pipeline.humanize_prose(
            mock_llm,
            self.mem,
            draft,
            provider="llama",
            pov_character="Maxwell",
            chapter_type="MAXWELL_MAIN",
            require_dialogue=False,
        )
        # Only 1 LLM call, and prompt should contain [P1] rather than the full 7-paragraph chapter
        self.assertEqual(len(mock_llm.chat_calls), 1)
        sent_user = mock_llm.chat_calls[0]["messages"][1]["content"]
        self.assertIn("[P1]", sent_user)
        self.assertNotIn("Silence holds.", sent_user)
        # Clean paragraphs untouched, bad paragraph repaired
        self.assertIn("Silence holds.", result)
        self.assertIn("I breathe out slowly and steady my hand.", result)
        self.assertIn(fixed_para, result)
        lint = memory.lint_present_tense_and_voice(result, pov_character="Maxwell", chapter_type="MAXWELL_MAIN")
        self.assertEqual(lint["past_tense_slips"], 0)
        self.assertEqual(lint["pov_3rd_slips"], 0)

    def test_llm_client_chat_json_raw_decode_and_credentials_env_fallback(self) -> None:
        """chat_json recovers JSON with trailing prose and rejects non-dicts; load_credentials uses NVIDIA_API_KEYS env."""
        client = llm_client.LLMClient()
        try:
            with mock.patch.object(
                client,
                "chat",
                return_value='Sure! {"title": "Clockwork", "count": 3} Hope that helps.',
            ):
                parsed = client.chat_json([{"role": "user", "content": "hi"}], provider="nvidia", fallback_provider=None)
            self.assertEqual(parsed, {"title": "Clockwork", "count": 3})

            with mock.patch.object(client, "chat", return_value='[1, 2, 3]'):
                with self.assertRaises(RuntimeError):
                    client.chat_json([{"role": "user", "content": "hi"}], provider="nvidia", fallback_provider=None)
        finally:
            client.close()

        # CREDENTIALS.md exists without nvapi- keys -> should still load NVIDIA_API_KEYS from env
        cred_file = self.base / "CREDENTIALS.md"
        cred_file.write_text("# empty creds\n", encoding="utf-8")
        with mock.patch.object(config, "CREDENTIALS_PATH", cred_file), mock.patch.dict(
            os.environ, {"NVIDIA_API_KEYS": "nvapi-test-1,nvapi-test-2"}, clear=False
        ):
            creds = config.load_credentials(cred_file)
        self.assertEqual(creds["nvidia_keys"], ["nvapi-test-1", "nvapi-test-2"])

    def test_extract_and_commit_state_malformed_dicts_and_world_line_fallback(self) -> None:
        """extract_and_commit_state handles malformed entity/relation dicts and propagates world_line_id/mc_loop_index."""
        self.mem.save_active_situation({
            "situation_id": "sit_20",
            "start_chapter": 20,
            "last_chapter": 20,
            "world_line_id": "verse_omega",
            "title": "Omega Rift",
        })
        mock_llm = _MockLLM(json_responses=[{
            "summary": "Maxwell stabilizes the Omega Rift.",
            "timeline_events": [{"event": "Omega Rift stabilized"}],
            "mc_loop_index": 7,
            "entities": [
                "not_a_dict",
                {"name": "", "category": "character"},
                {"name": "Maxwell", "category": "character", "power_tier": "Aspect"},
            ],
            "relations": [
                "bad_rel",
                {"source": "Maxwell", "relation": "stabilizes", "target": "Omega Rift"},
            ],
            "new_threads": ["Omega aftershock"],
            "resolved_threads": [],
        }])
        pipeline.extract_and_commit_state(
            mock_llm, self.mem, chapter_num=20, final_text="I stabilize the rift.", provider="nvidia"
        )
        self.assertIn("Maxwell stabilizes the Omega Rift.", (self._path_overrides["CHAPTER_SUMMARIES_DIR"] / "ch_0020.md").read_text(encoding="utf-8"))
        tl = json.loads(self._path_overrides["TIMELINE_PATH"].read_text(encoding="utf-8"))
        self.assertEqual(tl[-1]["world_line_id"], "verse_omega")
        self.assertEqual(tl[-1]["mc_loop_index"], 7)

    def test_export_book_chapter_num_guard(self) -> None:
        """export_book._chapter_num safely ignores non-numeric ch_*.md filenames."""
        import export_book
        self.assertEqual(export_book._chapter_num(Path("ch_0042.md")), 42)
        self.assertIsNone(export_book._chapter_num(Path("ch_notes.md")))



    def test_opener_snowclone_double_header_and_beat1_second_retry(self) -> None:
        """_shares_recent_opener catches double-header prev_raw & structural snowclones; Beat 1 retries twice if needed."""
        prev_253 = (
            "## Chapter 253\n# Chapter 253: The Echo's Reckoning\n\n"
            "The clones aren't just hearing the signal anymore. They're screaming it. "
            "Every fractured version across the multiverse vibrates."
        )
        # Verbatim repeat, Ch 256 snowclone, and fully swapped-noun/verb snowclone must all be caught
        self.assertTrue(
            pipeline._shares_recent_opener(
                "The clones aren't just hearing the signal anymore. They're screaming it.", "", prev_253
            )
        )
        self.assertTrue(
            pipeline._shares_recent_opener(
                "The clones aren't just feeling the signal anymore. They're tasting it.", "", prev_253
            )
        )
        self.assertTrue(
            pipeline._shares_recent_opener(
                "The wards aren't just leaking the power anymore. They're devouring it.", "", prev_253
            )
        )
        # Genuinely distinct opening must NOT false-positive
        self.assertFalse(
            pipeline._shares_recent_opener(
                "Ingra slams a cracked chronometer onto the basalt table between us.", "", prev_253
            )
        )

        # Beat 1 Gate: attempt 1 = verbatim, retry 1 = snowclone, retry 2 = fresh dialogue opener -> accepted!
        filler = " ".join(f"gamma{i} checks dial {i} in silence." for i in range(60))
        att1 = "The clones aren't just hearing the signal anymore. They're screaming it. " + filler
        att2 = "The wards aren't just leaking the power anymore. They're devouring it. " + filler
        att3 = '"Drop the barrier now," Ingra snaps, slamming her palm onto the brass console. ' + filler
        mock_llm = _MockLLM(chat_responses=[att1, att2, att3])
        plan = {
            "chapter_title": "Chapter 254: Glass Meridian",
            "chapter_type": "MAXWELL_MAIN",
            "pov_character": "Maxwell",
            "pov_voice_mode": "1st-person present ('I')",
            "active_entities": ["Maxwell", "Ingra"],
            "beats": ["Beat 1: Confront the failing ward with Ingra."],
            "mature_scene": False,
        }
        draft = pipeline.draft_chapter(
            mock_llm, self.mem, context="", plan=plan, word_target=220, provider="llama", prev_raw_text=prev_253
        )
        self.assertIn("Drop the barrier now", draft)
        self.assertNotIn("aren't just", draft)
        self.assertEqual(len(mock_llm.chat_calls), 3)

    def test_title_motif_cooldown_and_architect_beats_ban(self) -> None:
        """Overused subtitle motif words (>=2 in last 8) and back-to-back lead words trigger title cooldown & retry."""
        recent = [
            "Chapter 249: Resonance Recalibration",
            "Chapter 250: Karmic Reckoning",
            "Chapter 251: Anchor's Fracture",
            "Chapter 252: Resonance Collapse",
        ]
        self.assertEqual(pipeline._overused_title_words(recent, min_count=2), ["resonance"])
        self.assertTrue(pipeline._title_is_duplicate("Chapter 253: Resonance Cascade", recent))
        self.assertTrue(pipeline._title_is_duplicate("Chapter 253: Anchor's Breach", recent[:3]))
        self.assertFalse(pipeline._title_is_duplicate("Chapter 253: Glass Meridian", recent))

        # Write 2 recent chapters with "Resonance" in title and verify architect_beats bans it and retries
        (self._path_overrides["CHAPTERS_DIR"] / "ch_0010.md").write_text("# Chapter 10: Resonance Collapse\n\nBody.\n", encoding="utf-8")
        (self._path_overrides["CHAPTERS_DIR"] / "ch_0011.md").write_text("# Chapter 11: Resonance Cascade\n\nBody.\n", encoding="utf-8")
        mock_llm = _MockLLM(json_responses=[
            {
                "chapter_title": "Chapter 12: Resonance Shift",
                "chapter_type": "MAXWELL_MAIN",
                "pov_character": "Maxwell",
                "pov_voice_mode": "1st-person present ('I')",
                "scene_turn": "revelation_flip",
                "chapter_pattern": "ward breach",
                "mature_scene": False,
                "active_entities": ["Maxwell", "Ingra"],
                "beats": ["Beat 1: Inspect the courtyard vault."],
            },
            {"chapter_title": "Chapter 12: Iron Meridian"},
        ])
        plan = pipeline.architect_beats(mock_llm, self.mem, chapter_num=12, direction="", provider="nvidia")
        self.assertEqual(plan["chapter_title"], "Chapter 12: Iron Meridian")
        self.assertIn("BANNED OVERUSED TITLE WORDS", mock_llm.json_calls[0]["messages"][1]["content"])
        self.assertIn("resonance", mock_llm.json_calls[0]["messages"][1]["content"].lower())

    def test_situation_stagnation_and_repeated_mutation_force_domain_pivot(self) -> None:
        """Stagnant CONTINUE (>= MAX_SITUATION_CHAPTERS) or repeated ESCALATE_MUTATE forces a fresh domain pivot."""
        # 1. Young single mutation still respects anti-whiplash
        young = {
            "situation_id": "sit_010_ch250",
            "situation_index": 10,
            "start_chapter": 250,
            "last_chapter": 251,
            "status": "ESCALATE_MUTATE",
            "mutation_count": 1,
            "title": "Karmic Scar Beacon",
            "domains": ["Karmic_Law", "Frontier_Incursion"],
            "history": [{"chapter": 251, "status": "ESCALATE_MUTATE", "note": "mutated once"}],
        }
        self.assertFalse(self.mem.situation_needs_pivot(young, 251)[0])

        # 2. Repeated mutations (>= MAX_SITUATION_MUTATIONS) force pivot even when young
        mut_stuck = dict(young, mutation_count=config.MAX_SITUATION_MUTATIONS)
        should_pivot, reason = self.mem.situation_needs_pivot(mut_stuck, 252)
        self.assertTrue(should_pivot)
        self.assertIn("ESCALATE_MUTATE", reason)

        # 3. Stagnant CONTINUE (>= MAX_SITUATION_CHAPTERS) forces pivot & blocks reusing same domain pair
        stagnant = {
            "situation_id": "sit_010_ch250",
            "situation_index": 10,
            "start_chapter": 250,
            "last_chapter": 258,
            "status": "CONTINUE",
            "mutation_count": 0,
            "title": "Karmic Scar Beacon",
            "domains": ["Karmic_Law", "Frontier_Incursion"],
            "bridge_axiom": "Scar broadcasts to frontier.",
            "history": [],
        }
        self.mem.save_active_situation(stagnant)
        self.mem.upsert_entity(memory.EntityState(name="Maxwell", category="character", last_updated_chapter=258))
        mock_llm = _MockLLM(json_responses=[
            # First LLM attempt repeats the exact outgoing domain pair -> Situation Pivot Guard must replan!
            {
                "title": "Karmic Scar Beacon Escalation",
                "premise": "Maxwell fights the same karmic beacon.",
                "domain_a": "Karmic_Law",
                "domain_b": "Frontier_Incursion",
                "bridge_axiom": "Same axiom.",
                "is_new_axiom": False,
                "world_line_id": "prime",
                "recommended_pov_mode": "MAXWELL_MAIN",
                "exit_conditions": ["Break it"],
            },
            # Second LLM attempt pivots to fresh domains!
            {
                "title": "Tribunal of Broken Clocks",
                "premise": "Maxwell is hauled before an Outer-Wall tribunal over stolen centuries.",
                "domain_a": "Temporal_Mechanics",
                "domain_b": "Cosmic_Abstract_Tribunals",
                "bridge_axiom": "Stolen centuries accrue juridical debt.",
                "is_new_axiom": True,
                "world_line_id": "tribunal_court_01",
                "recommended_pov_mode": "MAXWELL_MAIN",
                "exit_conditions": ["Nullify the indictment"],
            },
        ])
        new_sit = pipeline.plan_next_situation(mock_llm, self.mem, chapter_num=258, direction="", provider="nvidia")
        self.assertEqual(new_sit["title"], "Tribunal of Broken Clocks")
        self.assertEqual(new_sit["domains"], ["Temporal_Mechanics", "Cosmic_Abstract_Tribunals"])
        self.assertEqual(len(mock_llm.json_calls), 2)

    def test_dialogue_ratio_beat_tracking_and_surgical_enrichment(self) -> None:
        """draft_chapter tracks true dialogue ratio (not just quote presence) and humanize_prose enriches dialogue surgically."""
        self.mem.upsert_entity(memory.EntityState(name="Maxwell", category="character", last_updated_chapter=10))
        self.mem.upsert_entity(memory.EntityState(name="Ingra", category="character", last_updated_chapter=10))

        # Beat 1 has ONE tiny quote (~2% dialogue) -> Beat 2 prompt MUST still get DIALOGUE TARGET nudge!
        b1 = '"Move." ' + " ".join(f"I check conduit {i} along the basalt corridor." for i in range(45))
        b2 = (
            '"The seals are failing faster than we calculated," Ingra says, gripping the brass rail. '
            '"Then cut the auxiliary feed and reroute through my core," I tell her. '
            + " ".join(f"Sparks hiss from relay {i} overhead." for i in range(35))
        )
        mock_llm = _MockLLM(chat_responses=[b1, b2])
        plan = {
            "chapter_title": "Chapter 14: Brass Conduit",
            "chapter_type": "MAXWELL_MAIN",
            "pov_character": "Maxwell",
            "pov_voice_mode": "1st-person present ('I')",
            "active_entities": ["Maxwell", "Ingra"],
            "beats": ["Beat 1: Inspect the conduit.", "Beat 2: Reroute the auxiliary feed with Ingra."],
            "mature_scene": False,
        }
        pipeline.draft_chapter(mock_llm, self.mem, context="", plan=plan, word_target=300, provider="llama")
        self.assertEqual(len(mock_llm.chat_calls), 2)
        beat2_prompt = mock_llm.chat_calls[1]["messages"][1]["content"]
        self.assertIn("DIALOGUE TARGET", beat2_prompt)

        # Low-dialogue multi-char draft (~0.00 dialogue) must use fast surgical [P1]/[P2] enrichment, NOT full-chapter rewrite
        narration_paras = [
            f"Silence holds. I pace across the cold obsidian floor while Ingra studies the cracked runic array above the vault door, checking every glowing sigil, measuring the pressure drop across the containment rings, and tracing the hairline fractures spreading toward pillar {k} in tense focus."
            for k in range(8)
        ]
        low_dlg_draft = "\n\n".join(narration_paras)
        patched_resp = (
            '[P1]\nSilence holds. "Look at pillar 0, the hairline fracture is already spreading past the upper vault seals," Ingra says, pointing upward. '
            '"If the containment ring snaps, we lose the entire chamber and half the courtyard with it," I answer, stepping beside the cracked runic array. '
            '"Then stop measuring the pressure drop and bleed the core!" she snaps.\n\n'
            '[P2]\nSilence holds. "Hold the primary relay steady while I invert the outer sigils," I order as the obsidian floor vibrates beneath our boots. '
            '"I am holding it, Maxwell, just cut the auxiliary feed before the circuit melts through my gauntlets!" Ingra shouts back. '
            '"Two more seconds and the overload clears," I tell her.\n\n'
            '[P3]\nSilence holds. "Three seconds until total pressure collapse across pillar 5," Ingra warns, her fingers locked tight on the brass lever. '
            '"Give me two and stay clear of the discharge arc," I reply, driving my palm into the containment ring. '
            '"You are insane if you think that brace will hold!" she yells.'
        )
        hum_llm = _MockLLM(chat_responses=[patched_resp])
        out, _ = pipeline.humanize_prose(
            hum_llm,
            self.mem,
            low_dlg_draft,
            provider="llama",
            pov_character="Maxwell",
            chapter_type="MAXWELL_MAIN",
            require_dialogue=True,
        )
        self.assertEqual(len(hum_llm.chat_calls), 1)
        sent_prompt = hum_llm.chat_calls[0]["messages"][1]["content"]
        self.assertIn("[P1]", sent_prompt)
        self.assertIn("low chapter dialogue", sent_prompt)
        self.assertGreater(pipeline._dialogue_ratio(out), 0.15)

    def test_timeline_events_dict_preserved_and_llm_client_brace_guard(self) -> None:
        """extract_and_commit_state preserves dict timeline_events without stringifying them; chat_json guards stray '}'."""
        mock_llm = _MockLLM(json_responses=[{
            "summary": "Maxwell tests the chronometer.",
            "timeline_events": [
                {"chapter": 25, "in_world_time": "Day 4", "realm": "Academy", "event": "Chronometer calibrated"},
                "Secondary tremor felt in courtyard",
            ],
            "mc_loop_index": 3,
        }])
        pipeline.extract_and_commit_state(
            mock_llm, self.mem, chapter_num=25, final_text="I calibrate the chronometer.", provider="nvidia"
        )
        tl = json.loads(self._path_overrides["TIMELINE_PATH"].read_text(encoding="utf-8"))
        self.assertEqual(tl[0]["event"], "Chronometer calibrated")
        self.assertEqual(tl[0]["realm"], "Academy")
        self.assertEqual(tl[0]["in_world_time"], "Day 4")
        self.assertEqual(tl[1]["event"], "Secondary tremor felt in courtyard")

        client = llm_client.LLMClient()
        try:
            with mock.patch.object(client, "chat", return_value='} {"ok": true}'):
                parsed = client.chat_json([{"role": "user", "content": "hi"}], provider="nvidia", fallback_provider=None)
            self.assertEqual(parsed, {"ok": True})
        finally:
            client.close()



    def test_paraphrase_beat_overlap_and_cumulative_beat_ledger(self) -> None:
        """_beat_overlap catches paraphrased beat replays (not just exact matches) and draft_chapter injects beat ledger."""
        beat1 = (
            "The construct absorbs the kinetic energy I project, digesting it as if it were mere breakfast. "
            "The runic arrays in the ground ripple outward with mathematical equations and ancient prayers. "
            "The Academy begins to shake from the sudden removal of the concept of stability itself."
        )
        beat2_paraphrase = (
            "It absorbs the kinetic energy I projected, digesting it as if it were merely breakfast while standing still. "
            "The runic arrays in the courtyard ripple outward, resembling mathematical equations and ancient prayers. "
            "The Academy shakes, not from an earthquake, but from the sudden removal of the concept of stability itself."
        )
        beat2_distinct = (
            '"Cut the eastern conduit before the relay melts," Ingra shouts across the darkened forge. '
            "I drop behind a bronze pillar and jam the brass key into the manual override slot."
        )
        self.assertGreater(pipeline._beat_overlap(beat2_paraphrase, [beat1]), 0.34)
        self.assertEqual(pipeline._beat_overlap(beat2_distinct, [beat1]), 0.0)

        # Verify Beat 2 prompt includes the Cumulative Beat-Ledger from Beat 1
        b1 = '"Move now," Ingra snaps. ' + " ".join(f"alpha{i} checks dial {i} on the bench." for i in range(45))
        b2 = '"Override engaged," I answer. ' + " ".join(f"beta{i} seals hatch {i} in the vault." for i in range(45))
        mock_llm = _MockLLM(chat_responses=[b1, b2])
        plan = {
            "chapter_title": "Chapter 30: Brass Override",
            "chapter_type": "MAXWELL_MAIN",
            "pov_character": "Maxwell",
            "pov_voice_mode": "1st-person present ('I')",
            "active_entities": ["Maxwell", "Ingra"],
            "beats": ["Beat 1: Inspect the failing dial.", "Beat 2: Seal the vault hatch."],
            "mature_scene": False,
        }
        pipeline.draft_chapter(mock_llm, self.mem, context="", plan=plan, word_target=300, provider="llama")
        self.assertEqual(len(mock_llm.chat_calls), 2)
        beat2_prompt = mock_llm.chat_calls[1]["messages"][1]["content"]
        self.assertIn("ALREADY HAPPENED IN EARLIER BEATS", beat2_prompt)
        self.assertIn("Beat 1 (DONE)", beat2_prompt)

    def test_entity_ranking_precision_and_local_context_budget_headroom(self) -> None:
        """find_matching_entities ranks exact names above location bystanders and local context preserves Priority-2 recall."""
        # Register 8 Academy bystanders + "Rain" (must not match short query "AI") + exact scene leads Maxwell & Ingra
        for i in range(8):
            self.mem.upsert_entity(
                memory.EntityState(
                    name=f"Cadet_{i}", category="character", location="Academy",
                    description=f"Background cadet {i} stationed at Academy.", last_updated_chapter=50 + i,
                )
            )
        self.mem.upsert_entity(
            memory.EntityState(name="Rain", category="character", location="Vault", description="Scout.", last_updated_chapter=60)
        )
        self.mem.upsert_entity(
            memory.EntityState(
                name="Maxwell", category="character", location="Academy",
                description="Pragmatic time mage.", relationship_stances={"Ingra": "guarded alliance"}, last_updated_chapter=55,
            )
        )
        self.mem.upsert_entity(
            memory.EntityState(name="Ingra", category="character", location="Academy", description="Divine anchor.", last_updated_chapter=55)
        )

        matched = self.mem.find_matching_entities(["Maxwell", "Ingra", "Academy", "AI"])
        top_names = [e.name for e in matched[:2]]
        self.assertEqual(set(top_names), {"Maxwell", "Ingra"})
        self.assertNotIn("Rain", [e.name for e in matched])

        # Populate Priority-1 and Priority-2 memory and ensure local 9,600-char context still includes GraphRAG & Open Threads
        self.mem.graph.add_relation("Maxwell", "allied_with", "Ingra", chapter=55, detail="barrier pact")
        self.mem.add_open_threads([{"chapter": 20, "thread": "Origin of the Violet Chronometer", "status": "open", "tier": "major_mystery"}])
        (self._path_overrides["CHAPTERS_DIR"] / "ch_0055.md").write_text("# Chapter 55: Test\n\n" + ("Maxwell checks the dial. " * 250), encoding="utf-8")
        self.mem.save_chapter_summary(55, "Maxwell and Ingra reinforced the courtyard seal. " * 20)
        ctx = self.mem.assemble_context(56, ["Maxwell", "Ingra"], bm25_query="barrier pact", compact_for_local=True)
        self.assertLessEqual(len(ctx), config.CONTEXT_BUDGET_LOCAL_CHARS + 50)
        self.assertIn("2-HOP GRAPHRAG RELATIONSHIPS", ctx)
        self.assertIn("OPEN PLOT THREADS", ctx)
        self.assertIn("guarded alliance", ctx)

    def test_pacing_cadence_valve_triggers_decompression_mode(self) -> None:
        """After 3+ consecutive high-intensity chapters, recommend_pacing_mode & architect_beats switch to decompression."""
        for ch in (100, 101, 102):
            self.mem.record_chapter_pattern(ch, "barrier crisis", scene_turn="escalation_rupture", pacing_mode="high_intensity")
        mode, directive = self.mem.recommend_pacing_mode(103)
        self.assertEqual(mode, "decompression")
        self.assertIn("DECOMPRESSION", directive)

        mock_llm = _MockLLM(json_responses=[{
            "chapter_title": "Chapter 103: Quiet Tea in the Ruins",
            "chapter_type": "MAXWELL_MAIN",
            "pov_character": "Maxwell",
            "pov_voice_mode": "1st-person present ('I')",
            "scene_turn": "quiet_resolve",
            "chapter_pattern": "aftermath conversation",
            "mature_scene": False,
            "active_entities": ["Maxwell", "Ingra"],
            "beats": ["Beat 1: Share a quiet aftermath talk with Ingra."],
        }])
        plan = pipeline.architect_beats(mock_llm, self.mem, chapter_num=103, direction="", provider="nvidia")
        self.assertEqual(plan["pacing_mode"], "decompression")
        self.assertIn("DECOMPRESSION", mock_llm.json_calls[0]["messages"][1]["content"])

        # After recording the decompression chapter, next chapter returns to high_intensity
        self.mem.record_chapter_pattern(103, "aftermath conversation", scene_turn="quiet_resolve", pacing_mode="decompression")
        next_mode, _ = self.mem.recommend_pacing_mode(104)
        self.assertEqual(next_mode, "high_intensity")

    def test_hybrid_rag_fts5_prefilter_graph_canonical_merge_and_timeline_archive(self) -> None:
        """FTS5 pre-filter scales >400 vector chunks, StoryGraph merges aliases canonically, and GC archives old timeline."""
        # 1. Insert 420 chunks into vector_chunks.sqlite + 1 needle chunk at Ch 12
        conn = self.mem._ensure_vector_db()
        try:
            with conn:
                rows = [(ch, 0, f"Routine patrol log for sector {ch} with standard ward readings.", None) for ch in range(1, 421)]
                rows.append((12, 1, "Maxwell hides the obsidian hourglass inside the sunken clocktower vault beneath Azula.", None))
                conn.executemany("INSERT INTO chapter_chunks (chapter, chunk_idx, text, vec) VALUES (?, ?, ?, ?)", rows)
        finally:
            conn.close()
        hits = self.mem.search_hybrid_rag("obsidian hourglass sunken clocktower Azula", exclude_recent_from=420, top_k=3)
        self.assertTrue(any("obsidian hourglass" in h for h in hits))

        # 2. StoryGraph alias canonicalization prevents node splintering
        self.mem.upsert_entity(
            memory.EntityState(name="Maxwell", aliases=["Master of Time"], category="character", last_updated_chapter=10)
        )
        canon_map = self.mem._build_canonical_name_map()
        self.mem.graph.add_relation("Master of Time", "allied_with", "Ingra", chapter=15, detail="oath", alias_map=canon_map)
        self.assertTrue(self.mem.graph.graph.has_node("Maxwell"))
        self.assertFalse(self.mem.graph.graph.has_node("Master of Time"))

        # 3. Timeline archival in consolidate_arc_memory keeps latest MAX_TIMELINE_HOT_EVENTS hot
        events = [{"chapter": i, "event": f"Event {i}", "world_line_id": "prime"} for i in range(1, config.MAX_TIMELINE_HOT_EVENTS + 40)]
        self.mem.add_timeline_events(events)
        stats = self.mem.consolidate_arc_memory(current_chapter=500)
        self.assertEqual(stats["archived_timeline_events"], 39)
        hot_tl = json.loads(self._path_overrides["TIMELINE_PATH"].read_text(encoding="utf-8"))
        self.assertEqual(len(hot_tl), config.MAX_TIMELINE_HOT_EVENTS)
        self.assertTrue(self._path_overrides["ARCHIVED_TIMELINE_PATH"].exists())

    def test_entity_core_profile_stances_depowering_and_major_mystery_retention(self) -> None:
        """EntityState preserves core_identity/core_secrets, allows depowering, and GC never archives major_mystery threads."""
        self.mem.upsert_entity(
            memory.EntityState(
                name="Ingra",
                category="character",
                power_tier="Aspect Tier 8",
                power_rank_index=8,
                description="Stoic goddess of spatial geometry bound to an ancient oath.",
                core_secrets=["True name is etched on the Outer Wall"],
                known_secrets=["Knows vault code"],
                relationship_stances={"Maxwell": "cautious respect"},
                last_updated_chapter=50,
            )
        )
        # Later chapter overwrites transient description, depowers rank 8 -> 4, adds 45 minor secrets, updates stance
        self.mem.upsert_entity(
            memory.EntityState(
                name="Ingra",
                category="character",
                power_tier="Sealed Tier 4",
                power_rank_index=4,
                description="Weakened after stabilizing the courtyard barrier.",
                known_secrets=[f"Minor detail {i}" for i in range(45)],
                relationship_stances={"Maxwell": "strained trust after barrier fusion"},
                last_updated_chapter=260,
            )
        )
        ingra = self.mem.find_matching_entities(["Ingra"])[0]
        self.assertEqual(ingra.core_identity, "Stoic goddess of spatial geometry bound to an ancient oath.")
        self.assertEqual(ingra.description, "Weakened after stabilizing the courtyard barrier.")
        self.assertEqual(ingra.power_rank_index, 4)
        self.assertIn("True name is etched on the Outer Wall", ingra.core_secrets)
        self.assertEqual(ingra.relationship_stances["Maxwell"], "strained trust after barrier fusion")

        # Tiered foreshadowing: major_mystery survives age > 400 and tactical overflow; tactical gets archived
        self.mem.add_open_threads([
            {"chapter": 10, "thread": "Who forged the Prime Chronometer?", "status": "open", "tier": "major_mystery"},
            {"chapter": 15, "thread": "Repair the minor courtyard lantern", "status": "open", "tier": "tactical"},
        ])
        self.mem.consolidate_arc_memory(current_chapter=500, dormant_ttl=200, archive_age=400, max_active_threads=1)
        threads_txt = self.mem.get_open_threads_text(limit=5)
        self.assertIn("MAJOR MYSTERY >200ch - PAY OFF", threads_txt)
        self.assertIn("Prime Chronometer", threads_txt)
        self.assertNotIn("courtyard lantern", threads_txt)


if __name__ == "__main__":
    unittest.main()
