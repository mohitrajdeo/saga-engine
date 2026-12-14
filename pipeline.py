"""Multi-Agent 5,000-Chapter Novel Pipeline: Arc Blueprint -> Architect -> Voice Sim -> Draft -> Best-of-N -> Humanizer -> Post-Audit -> Extractor."""

from __future__ import annotations

import argparse
from collections import Counter
import concurrent.futures
import difflib
import random
import re
from pathlib import Path
from typing import Any

from config import (
    ACT_SPINE_PATH,
    ANTI_SLOP_SYSTEM_RULES,
    ARC_PLANS_DIR,
    ARC_SIZE,
    ARC_SUMMARIES_DIR,
    BEAT_MIN_WORD_RATIO,
    CHAPTERS_DIR,
    CUMULATIVE_MIN_WORD_RATIO,
    DRAFTS_DIR,
    ENSEMBLE_POV_COOLDOWN_CHAPTERS,
    EPOCH_SIZE,
    EPOCH_SUMMARIES_DIR,
    MAX_COSMOLOGY_AXIOMS_CHARS_CLOUD,
    MAX_COSMOLOGY_MATRIX_CHARS_CLOUD,
    MAX_POWER_LADDER_CHARS_CLOUD,
    MAX_WORLD_RULES_CHARS_CLOUD,
    MAX_SITUATION_CHAPTERS,
    MAX_SITUATION_MUTATIONS,
    MIN_SITUATION_CHAPTERS,
    REWRITE_MIN_WORD_RATIO,
    VOLUME_SIZE,
    VOLUME_SUMMARIES_DIR,
    WORLD_RULES_PATH,
    ensure_dirs,
)
try:
    from llm_client import LLMClient
except ImportError:  # Allows offline unit testing of pure pipeline functions in minimal checkouts
    LLMClient = Any  # type: ignore[misc, assignment]
from memory import (
    SCENE_TURN_TYPES,
    ChapterStatePatch,
    EntityState,
    MemoryStore,
    StatePatchOp,
    analyze_prose_metrics,
    compute_vendi_score,
    _DOUBLE_QUOTED_RE,
    lint_present_tense_and_voice,
)


def _lst(v: object) -> list[str]:
    """Coerce LLM JSON values safely into list[str] (a bare string is common)."""
    if v is None:
        return []
    if isinstance(v, list):
        return [str(x) for x in v if x is not None and str(x).strip()]
    s = str(v).strip()
    return [s] if s else []


def _num(v: object, default: float = 0.0) -> float:
    try:
        return float(v)
    except (TypeError, ValueError):
        return default


def _int(v: object, default: int = 0) -> int:
    try:
        return int(float(v))  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return default


def _pick_pressure_mode(chapter_num: int | None = None) -> tuple[str, str]:
    """Multiverse Pressure Mixer supporting >5,000-chapter cross-verse progression.

    Base weights: 40% Butterfly Fallout | 25% Horizon Intrusion | 20% Cross-Verse Breach | 15% Thread Convergence.
    Late epochs (chapter >= 1000) gently boost Cross-Verse Breach & Horizon Intrusion so scaling keeps breaking out of bounds.
    """
    r = random.random()
    late_epoch = chapter_num is not None and chapter_num >= 1000
    w_fallout = 0.35 if late_epoch else 0.40
    w_horizon = w_fallout + (0.27 if late_epoch else 0.25)
    w_breach = w_horizon + (0.25 if late_epoch else 0.20)
    if r < w_fallout:
        return (
            "butterfly_fallout",
            "Second-Order Butterfly Fallout: An unintended consequence of Maxwell's recent actions breaks something in another system, timeline, or faction.",
        )
    if r < w_horizon:
        return (
            "horizon_intrusion",
            "Out-of-Context Horizon Intrusion: A brand-new force, realm, pantheon, or entity from frontier_domains enters with its own agenda unrelated to Maxwell's past.",
        )
    if r < w_breach:
        return (
            "cross_verse_breach",
            "Cross-Verse Breach / World-Hopping: Maxwell or an active faction breaches out of the current universe/layer into an unmapped multiverse or collides incompatible cross-verse power systems (e.g., Cosmic Tribunals, Toon-Force, Xianxia Dao, Bio-Hive, or Post-Aspectual Out-of-Bounds anomalies) with explicit mechanical translation costs and counters.",
        )
    return (
        "thread_convergence",
        "Thread Convergence: Two existing off-screen storylines in story_threads.json collide violently.",
    )


_TITLED_INVENTION_RE = re.compile(
    r"\b(?:Agent|Lord|Lady|Elder|Arbiter|Tribune|Patriarch|General|Commander|Doctor|Director|Inquisitor)\s+([A-Z][a-z]{2,})\b"
)


def _invented_agent_names(text: str, roster_names) -> list[str]:
    """Proper names used with Agent/titled honorifics that are absent from the canon roster."""
    roster_lower = {str(n).strip().lower() for n in (roster_names or [])}
    found: list[str] = []
    for m in _TITLED_INVENTION_RE.finditer(text or ""):
        name = m.group(1)
        if name.lower() not in roster_lower and name not in found:
            found.append(name)
    return found


def _brief_text(res: dict) -> str:
    parts = [
        str(res.get("title") or ""),
        str(res.get("premise") or ""),
        str(res.get("bridge_axiom") or ""),
    ]
    parts += _lst(res.get("exit_conditions"))
    return " ".join(parts)


def plan_next_situation(
    llm: LLMClient,
    mem: MemoryStore,
    chapter_num: int,
    direction: str,
    provider: str,
) -> dict:
    """Phase 2+4: Event-driven Situation Brief using Cosmology Bridge Axioms & 50/30/20 Pressure Mixer."""
    existing = mem.load_active_situation()
    pivot_reason = ""
    if existing:
        should_pivot, pivot_reason = mem.situation_needs_pivot(existing, chapter_num)
        if not should_pivot:
            return existing
        ex_status = str(existing.get("status", "CONTINUE")).strip().upper()
        # Record outgoing situation motif so Motif Cooldown actually prevents repeating shapes
        mem.record_arc_motif(
            arc_idx=int(existing.get("situation_index", 0) or 0),
            shape=str(existing.get("pressure_type") or "open_situation"),
            antagonist_archetype=" x ".join(existing.get("domains") or []) or str(existing.get("title") or ""),
            resolution_mechanism=f"{pivot_reason or ex_status}: {str(existing.get('title') or '')[:80]}",
            power_unlock=str(existing.get("bridge_axiom") or "")[:120],
        )

    pressure_key, pressure_desc = _pick_pressure_mode(chapter_num)
    sit_idx = (int(existing.get("situation_index", 6)) + 1) if existing else 7
    sit_id = f"sit_{sit_idx:03d}_ch{chapter_num}"

    spine = ACT_SPINE_PATH.read_text(encoding="utf-8").strip() if ACT_SPINE_PATH.exists() else "(none yet)"
    prev_sum = mem.get_recent_chapter_summaries(chapter_num - 1, count=6)
    prior_domains = _lst(existing.get("domains")) if existing else []
    prior_title = str(existing.get("title") or "").strip() if existing else ""
    sit_query = f"{pressure_key} {direction} {prev_sum[:700]}".strip()
    prioritize_frontier = bool(existing) or pressure_key in ("horizon_intrusion", "cross_verse_breach")
    cosmo_txt = mem.get_cosmology_matrix_text(
        limit_collisions=6,
        query=sit_query,
        focus_domains=None if existing else (prior_domains if not prioritize_frontier else None),
        exclude_domains=prior_domains if existing else None,
        max_chars=MAX_COSMOLOGY_MATRIX_CHARS_CLOUD,
        max_active_domains=8 if prioritize_frontier else 10,
        max_frontier_domains=10 if prioritize_frontier else 7,
        max_axioms=7,
        prioritize_frontier=prioritize_frontier,
    )
    aux_axioms = mem.get_cosmology_axioms_text(
        limit=8,
        query=sit_query,
        max_chars=MAX_COSMOLOGY_AXIOMS_CHARS_CLOUD,
    )
    threads_txt = mem.get_story_threads_text(limit=10)
    causal_obligations = mem.get_causal_obligations_text(limit=8)
    roster = mem.list_all_entity_names(limit=120)
    sched = mem.get_or_assign_arc_schedule(chapter_num)

    prompt = f"""Design an open-ended, event-driven Situation Brief starting at Chapter {chapter_num}.
PRESSURE VECTOR: {pressure_desc}

Macro Act Spine:
{spine[:3500]}

Immediate Recent Chapters:
{prev_sum[:3500]}

Cosmology Matrix (Sampled Active Domains, Frontier/Out-of-Bounds Domains, Bridge Axioms & Collision History):
{cosmo_txt}

Auxiliary Canon Physics Axioms (Sampled):
{aux_axioms or '(none)'}

Active Off-Screen Story Threads:
{threads_txt}

UNRESOLVED CAUSAL DAG OBLIGATIONS (consume >=1 if relevant):
{causal_obligations}

MOTIF COOLDOWN (avoid repeating recent antagonist/resolution patterns):
{sched['motif_cooldown_text']}
{(f"OUTGOING SITUATION PIVOT ({pivot_reason}): The previous situation '{prior_title}' ({' x '.join(prior_domains)}) has ended or stagnated. You MUST pivot to a genuinely fresh conflict premise with at least one brand-new domain (NEVER repeat the exact pair {' x '.join(prior_domains)}) and avoid reusing its title motif words." if existing else "")}

CANON ENTITY ROSTER (the ONLY named characters, agents, and organizations that exist in canon; use these exact spellings, invent NO new named characters, agents, or organizations):
{', '.join(roster)}

HARD RULE: Every named person or agent in the title, premise, and exit conditions must come from the roster above. If the collision needs a new force, describe it without giving it a proper name. A name that is not on this roster does not exist in canon and must never appear in the brief.

Author Direction: {direction or 'Continue directly from the latest cliffhanger without resetting momentum.'}

Return strict JSON:
{{
  "title": "Short evocative situation name",
  "premise": "2-4 sentences describing the concrete collision, stakes, and immediate crisis",
  "domain_a": "Exact domain name from active_domains or frontier_domains",
  "domain_b": "Second distinct domain name to collide with domain_a",
  "bridge_axiom": "Cite an existing Bridge Axiom or state 1 new logically consistent Bridge Axiom explaining why domain_a x domain_b interacts mechanically",
  "is_new_axiom": false,
  "world_line_id": "prime (or foreign multiverse/layer slug on cross-verse breach)",
  "recommended_pov_mode": "MAXWELL_MAIN | ENSEMBLE_POV",
  "exit_conditions": [
    "Concrete story condition 1 that resolves or mutates this situation",
    "Concrete story condition 2"
  ],
  "consumed_obligations": ["event_id_if_any"],
  "new_causal_hook": "1 concrete future consequence this situation plants"
}}"""

    res = llm.chat_json(
        messages=[
            {
                "role": "system",
                "content": "You are the Showrunner of Master of Time. Build logically rigorous, unpredictable multi-domain collisions with explicit exit conditions (never chapter-count timers). Return valid JSON only.",
            },
            {"role": "user", "content": prompt},
        ],
        provider=provider,
        temperature=0.4,
        max_tokens=1400,
    )

    def _repeats_outgoing_situation(cand: dict) -> bool:
        if not existing:
            return False
        cand_doms = {
            str(cand.get("domain_a") or "").strip().lower(),
            str(cand.get("domain_b") or "").strip().lower(),
        } - {""}
        prev_doms = {d.strip().lower() for d in prior_domains if d.strip()}
        if prev_doms and cand_doms == prev_doms:
            return True
        cand_title = str(cand.get("title") or "").strip()
        if prior_title and cand_title and _title_is_duplicate(cand_title, [prior_title]):
            return True
        return False

    bad_names = _invented_agent_names(_brief_text(res), roster)
    stagnant_sit = _repeats_outgoing_situation(res)
    if bad_names or stagnant_sit:
        corrections: list[str] = []
        if bad_names:
            print(
                f"[Entity Guard] invented names {bad_names} in situation brief; replanning with roster constraint",
                flush=True,
            )
            corrections.append(
                f"the previous brief invented non-canon names {bad_names}. Use ONLY names from the canon roster above"
            )
        if stagnant_sit:
            print(
                f"[Situation Pivot Guard] new brief repeated outgoing domains/title ({prior_title}); replanning fresh collision",
                flush=True,
            )
            corrections.append(
                f"the previous brief reused the outgoing situation's domain pair ({' x '.join(prior_domains)}) or title ('{prior_title}'). "
                "Pick at least one brand-new domain from the Cosmology Matrix and a completely distinct title and premise"
            )
        res2 = llm.chat_json(
            messages=[
                {
                    "role": "system",
                    "content": "You are the Showrunner of Master of Time. Build logically rigorous, unpredictable multi-domain collisions with explicit exit conditions (never chapter-count timers). Return valid JSON only.",
                },
                {
                    "role": "user",
                    "content": prompt + "\n\nCORRECTION: " + "; ".join(corrections) + ".",
                },
            ],
            provider=provider,
            temperature=0.5 if stagnant_sit else 0.4,
            max_tokens=1400,
        )
        if not _invented_agent_names(_brief_text(res2), roster) and (not stagnant_sit or not _repeats_outgoing_situation(res2)):
            res = res2

    domain_a = str(res.get("domain_a") or "Temporal_Mechanics").strip()
    domain_b = str(res.get("domain_b") or "Divine_Pantheons").strip()
    bridge_axiom = str(res.get("bridge_axiom") or "").strip()
    is_new_axiom = bool(res.get("is_new_axiom", False))

    mem.record_domain_collision(domain_a, domain_b, bridge_axiom, chapter=chapter_num, is_new_axiom=is_new_axiom)

    consumed_ids = _lst(res.get("consumed_obligations"))
    hook = str(res.get("new_causal_hook") or "").strip()
    if hook or consumed_ids:
        mem.add_causal_arc_event(
            event_id=f"{sit_id}_hook",
            arc_idx=sit_idx,
            chapter=chapter_num,
            summary=hook[:280] or f"Situation {sit_id} progression",
            relation="forces",
            consumes_ids=consumed_ids,
        )

    situation = {
        "situation_id": sit_id,
        "situation_index": sit_idx,
        "start_chapter": chapter_num,
        "last_chapter": chapter_num,
        "status": "CONTINUE",
        "mutation_count": 0,
        "pressure_type": pressure_key,
        "title": str(res.get("title") or sit_id),
        "premise": str(res.get("premise") or ""),
        "domains": [domain_a, domain_b],
        "world_line_id": str(res.get("world_line_id") or "prime").strip() or "prime",
        "bridge_axiom": bridge_axiom,
        "recommended_pov_mode": str(res.get("recommended_pov_mode") or "MAXWELL_MAIN"),
        "exit_conditions": _lst(res.get("exit_conditions")),
        "history": [{"chapter": chapter_num, "status": "STARTED", "note": str(res.get("title") or "")}],
    }
    mem.save_active_situation(situation)
    return situation


def simulate_world_tick(
    llm: LLMClient,
    mem: MemoryStore,
    chapter_num: int,
    provider: str,
) -> list[dict]:
    """Phase 3: Off-screen MCU World Tick advancing 2-3 living threads every 5-8 chapters."""
    threads = mem.load_story_threads()
    if not threads:
        return []
    recent_sum = mem.get_recent_chapter_summaries(chapter_num - 1, count=5)
    frontier_sample = mem.get_cosmology_matrix_text(
        limit_collisions=2,
        query=recent_sum[:400],
        max_chars=900,
        max_active_domains=5,
        max_frontier_domains=6,
        max_axioms=3,
        prioritize_frontier=True,
    )
    prompt = f"""Advance 2-3 off-screen storylines independently at Chapter {chapter_num} (without Maxwell's direct presence).
Recent On-Screen Chapters:
{recent_sum[:2500]}

Current Off-Screen Threads:
{mem.get_story_threads_text(limit=10)}

Sampled Multiverse / Frontier Domains (for cross-verse leaks or off-screen breaches):
{frontier_sample}

Update wins, losses, betrayals, cross-verse breaches, or reality-altering mistakes for 2-3 threads. You may shift a thread's world_line_id or domain if it breaches into a frontier reality. Increase momentum (0-10) when a crisis escalates; reset momentum when resolved.
Return strict JSON:
{{
  "updates": [
    {{
      "thread_id": "exact existing thread_id or new slug",
      "lead_entity_id": "Entity or Faction",
      "pov_style": "3rd-person limited, ...",
      "world_line_id": "prime",
      "domain": "DomainName",
      "current_goal": "updated goal",
      "active_crisis": "updated crisis",
      "momentum": 7,
      "collision_distance_to_maxwell": "distant|near|close|imminent"
    }}
  ]
}}"""
    try:
        res = llm.chat_json(
            messages=[
                {"role": "system", "content": "You simulate off-screen factions and rival protagonists cleanly in JSON."},
                {"role": "user", "content": prompt},
            ],
            provider=provider,
            temperature=0.35,
            max_tokens=1100,
        )
        for upd in res.get("updates", []):
            if isinstance(upd, dict) and upd.get("thread_id"):
                mem.upsert_story_thread(upd)
    except Exception as exc:
        print(f"      [Warn] World tick skipped ({str(exc)[:80]})")
    return mem.get_high_momentum_threads(min_momentum=8)


def architect_beats(
    llm: LLMClient,
    mem: MemoryStore,
    chapter_num: int,
    direction: str,
    provider: str,
    situation: dict | None = None,
    hot_threads: list[dict] | None = None,
    maxwell_only: bool = False,
) -> dict:
    """Plan POV, Chapter Type (MAXWELL_MAIN vs ENSEMBLE_POV), Scene Turn, 4-6 beats, and active entities."""
    known_entities = mem.list_all_entity_names(limit=120)
    prev_sum = mem.get_recent_chapter_summaries(chapter_num - 1, count=15)
    threads = mem.get_open_threads_text(limit=12)
    sit = situation or mem.load_active_situation() or {}
    recent_patterns = mem.get_recent_patterns_text(limit=8)
    recent_turns = mem.get_recent_scene_turns(limit=3)
    pacing_stage = mem.arc_pacing_stage(chapter_num)
    pacing_mode, pacing_directive = mem.recommend_pacing_mode(chapter_num, sit)
    cross_avoid = mem.get_cross_chapter_avoid_text()
    world_threads = mem.get_story_threads_text(limit=8)
    recent_types = [
        mem.get_chapter_type(c)
        for c in range(max(1, chapter_num - ENSEMBLE_POV_COOLDOWN_CHAPTERS), chapter_num)
    ]
    ensemble_allowed = (not maxwell_only) and ("ENSEMBLE_POV" not in recent_types)
    hot_note = ""
    if hot_threads:
        if ensemble_allowed:
            hot_note = (
                "\nHIGH-MOMENTUM OFF-SCREEN THREADS (momentum >= 8 — consider triggering a 1-chapter ENSEMBLE_POV interlude OR a Blindside Convergence into Maxwell's scene):\n"
                + "\n".join(f"- {t['thread_id']} ({t['lead_entity_id']}, pov_style={t.get('pov_style')}, crisis={t.get('active_crisis')})" for t in hot_threads)
            )
        else:
            hot_note = (
                "\nHIGH-MOMENTUM OFF-SCREEN THREADS (momentum >= 8 — weave via Blindside Convergence into Maxwell's scene; ENSEMBLE_POV is on cooldown):\n"
                + "\n".join(f"- {t['thread_id']} ({t['lead_entity_id']}, crisis={t.get('active_crisis')})" for t in hot_threads)
            )
    if not ensemble_allowed:
        hot_note += "\nPOV LOCK: This chapter MUST be MAXWELL_MAIN (1st-person present 'I'). Do NOT use ENSEMBLE_POV."

    sit_domains = [str(d) for d in (sit.get("domains") or []) if d]
    prec_txt = mem.get_axiom_precedence_text(sit_domains)
    anchor_val = mem.get_reality_anchor_stability()
    if prec_txt:
        hot_note += f"\nAXIOM PRECEDENCE & TRANSLATION TAX (must be respected in beats):\n{prec_txt}"
    if anchor_val < 30:
        hot_note += f"\nREALITY ANCHOR CRITICAL ({anchor_val}/100): Include a mandatory consequence beat (memory bleed, clone desync, or prime-timeline drift)."
    dom_joined = " ".join(sit_domains).lower()
    if any(k in dom_joined for k in ("toon", "xianxia", "dao", "cosmic", "tribunal", "retcon", "bleed")):
        hot_note += "\nENVIRONMENTAL VOICE CONTRAST: Keep Maxwell's dry, pragmatic 1st-person present voice sharp and grounded even if foreign NPCs speak in archaic Daoist, cosmic-bureaucratic, or cartoon exaggeration."

    sit_summary = (
        f"ID={sit.get('situation_id')} | Pressure={sit.get('pressure_type')} | Domains={' x '.join(sit.get('domains', []))}\n"
        f"Bridge Axiom: {sit.get('bridge_axiom', '(none)')}\n"
        f"Premise: {sit.get('premise', '(none)')}\n"
        f"Exit Conditions: {'; '.join(sit.get('exit_conditions', []))}"
        if sit
        else "(no active situation brief)"
    )

    # canon TITLES run ahead of file numbers (recent files are titled file+2):
    # continue the visible title sequence from the previous chapter's header so
    # readers never see a duplicate/regressed chapter number
    title_num = chapter_num
    prev_path = CHAPTERS_DIR / f"ch_{chapter_num - 1:04d}.md"
    if prev_path.exists():
        prev_lines = prev_path.read_text(encoding="utf-8", errors="replace").splitlines()
        first_hdr = prev_lines[0] if prev_lines else ""
        m = re.search(r"Chapter\s+(\d+)", first_hdr)
        if m:
            title_num = int(m.group(1)) + 1

    recent_titles: list[str] = []
    for c_idx in range(max(1, chapter_num - 10), chapter_num):
        cp = CHAPTERS_DIR / f"ch_{c_idx:04d}.md"
        if cp.exists():
            cp_lines = cp.read_text(encoding="utf-8", errors="replace").splitlines()
            first_line = cp_lines[0].lstrip("# ").strip() if cp_lines else ""
            if first_line:
                recent_titles.append(first_line)
    overused_title_words = _overused_title_words(recent_titles[-8:], min_count=2)
    overused_note = (
        f"\nBANNED OVERUSED TITLE WORDS (on cooldown — NEVER use any of these in chapter_title): {', '.join(overused_title_words)}"
        if overused_title_words
        else ""
    )
    recent_titles_note = (
        "\nRecent chapter titles (NEVER reuse or slightly reword these subtitles):\n"
        + "\n".join(f"- {t}" for t in recent_titles[-8:])
        + overused_note
        if recent_titles
        else ""
    )

    prompt = f"""Plan Chapter {chapter_num} of this multiverse novel.
ACTIVE SITUATION BRIEF:
{sit_summary}

OFF-SCREEN WORLD THREADS:
{world_threads}{hot_note}

Known entities (most recently active): {', '.join(known_entities)}

Arc Pacing Stage: {pacing_stage}
{pacing_directive}
Recent scene turns to avoid repeating back-to-back: {', '.join(recent_turns) if recent_turns else '(none yet)'}

Recent plot patterns (DO NOT repeat the same conflict structure back-to-back):
{recent_patterns}
- HARD RULE: the most recent entry above is the previous chapter's conflict structure — this chapter MUST escalate into a DIFFERENT conflict structure and scene turn, not a re-run of it (e.g. if the last chapter was 'stabilize the failing X', this one must break, mutate, or flip X rather than stabilize it again).

{cross_avoid}

Recent chapters:
{prev_sum}{recent_titles_note}

Open plot threads:
{threads}

Author direction for Chapter {chapter_num}:
{direction or 'Continue naturally from the last chapter, escalating tension and advancing the active situation or a high-momentum off-screen thread.'}

WORLD CONTINUITY RULES:
- All narration stays in the established tense: 1st-person present for Maxwell, 3rd-person limited PRESENT for ensemble POVs (e.g. "he moves", never "he moved") - except inside dialogue and flashbacks.
- If an open thread carries a deadline/countdown (an event due in N days), this chapter must show its clock ticking (a reminder, preparation, or consequence) unless the chapter happens within the same hour as the last one.

Return strict JSON:
{{
  "chapter_title": "Chapter {title_num}: <distinct 2-6 word title, different from recent chapter titles>",
  "chapter_type": "MAXWELL_MAIN | ENSEMBLE_POV",
  "pov_character": "Maxwell (or exact non-Maxwell lead if ENSEMBLE_POV)",
  "pov_voice_mode": "1st-person present ('I') | 3rd-person limited PRESENT (<character voice>)",
  "scene_turn": "{' | '.join(SCENE_TURN_TYPES)}",
  "chapter_pattern": "short 3-5 word tag of this chapter's conflict type",
  "mature_scene": false,
  "active_entities": ["Exact Entity Name 1", "Realm Name", "..."],
  "beats": [
    "Beat 1: ...",
    "Beat 2: ...",
    "Beat 3: ...",
    "Beat 4: ..."
  ]
}}"""
    plan = llm.chat_json(
        messages=[
            {
                "role": "system",
                "content": "You are a master webnovel Architect. Avoid filler; every beat must have conflict, reveal, or momentum. Set mature_scene=true when a beat contains explicit romance, intimacy, Erosire/lust curse progression, or brutal/graphic violence, torture, or harsh adult themes rather than fading to black.",
            },
            {"role": "user", "content": prompt},
        ],
        provider=provider,
        temperature=0.4,
        max_tokens=1600,
    )
    if not ensemble_allowed and str(plan.get("chapter_type", "")).upper() == "ENSEMBLE_POV":
        plan["chapter_type"] = "MAXWELL_MAIN"
        plan["pov_character"] = "Maxwell"
        plan["pov_voice_mode"] = "1st-person present ('I')"
        ents = _lst(plan.get("active_entities"))
        if not any(e.lower() == "maxwell" for e in ents):
            plan["active_entities"] = ["Maxwell"] + ents

    # Deterministic title anti-repetition post-check against recent chapters
    cur_title = str(plan.get("chapter_title") or "").strip()
    if cur_title and recent_titles and _title_is_duplicate(cur_title, recent_titles):
        try:
            alt = llm.chat_json(
                messages=[
                    {"role": "system", "content": "Return strict JSON with a single fresh chapter_title."},
                    {
                        "role": "user",
                        "content": (
                            f"The title '{cur_title}' is too similar to recent titles or reuses overused motif words: {recent_titles[-8:]}. "
                            + (f"NEVER use any of these cooldown words: {overused_title_words}. " if overused_title_words else "")
                            + f"Generate a completely distinct 2-6 word subtitle for Chapter {title_num} based on beats: "
                            f"{'; '.join(_lst(plan.get('beats'))[:3])[:400]}. "
                            f'Return JSON: {{"chapter_title": "Chapter {title_num}: <fresh subtitle>"}}'
                        ),
                    },
                ],
                provider=provider,
                temperature=0.6,
                max_tokens=160,
            )
            new_title = str(alt.get("chapter_title") or "").strip()
            if new_title and not _title_is_duplicate(new_title, recent_titles):
                plan["chapter_title"] = new_title
        except Exception:
            pass
    plan["pacing_mode"] = pacing_mode
    return plan


def simulate_character_voices(
    llm: LLMClient,
    mem: MemoryStore,
    plan: dict,
    provider: str,
) -> str:
    """Multi-Agent Character Simulation: authentic reactions from Perspective-Bounded Memory."""
    entities = [
        e for e in mem.find_matching_entities(_lst(plan.get("active_entities")))
        if e.category == "character"
    ]
    if len(entities) < 2:
        return ""
    beats_text = "\n".join(f"- {b}" for b in _lst(plan.get("beats")))
    char_briefs = "\n".join(
        f"- {e.name} (voice={e.voice_style or 'distinct'}, tier={e.power_tier}, effects={e.active_status_effects}, "
        f"stances={e.relationship_stances}, knows={(e.core_secrets[:2] + e.known_secrets)[:5]}, core={e.core_identity or e.description})"
        for e in entities[:6]
    )
    epistemic_view = mem.get_epistemic_view_text(_lst(plan.get("active_entities")))
    epistemic_block = f"\n\nOBSERVER PERSONA VIEWS (STRICTLY OBEY MASK LIMITS):\n{epistemic_view}" if epistemic_view else ""
    prompt = f"""Simulate brief, raw dialogue & internal reaction notes for these characters in the upcoming scene.
STRICT RULE: Each character ONLY reacts to facts in their own 'knows' list and their persona view below (no mind-reading or masked-identity leaks).

CHARACTERS:
{char_briefs}{epistemic_block}

SCENE BEATS:
{beats_text}"""
    return llm.chat(
        messages=[
            {"role": "system", "content": "You simulate distinct character voices and subtext. Keep each character strictly perspective-bounded."},
            {"role": "user", "content": prompt},
        ],
        provider=provider,
        temperature=0.75,
        max_tokens=1000,
    )


_SLOP_LOGIT_SUPPRESS_WORDS = (
    " tapestry", " testament", " crescendo", " symphony", " labyrinth", " kaleidoscope",
    " shuddered", " involuntarily", " unspeakable", " palpable",
)
_LOGIT_STOPWORDS = {"the", "and", "that", "this", "with", "from", "into", "your", "their", "his", "her", "was", "were", "have", "had"}


def _build_local_logit_bias(llm: LLMClient | None, mem: MemoryStore | None) -> dict[str, float]:
    """Build gentle negative logit_bias for slop triggers + genuinely repeated recent trigrams only."""
    if llm is None:
        return {}
    bias: dict[str, float] = {}
    for phrase in _SLOP_LOGIT_SUPPRESS_WORDS:
        toks = llm.tokenize_llama(phrase)
        if toks:
            bias[str(toks[0])] = -3.0
    if mem is not None:
        repeated_trigrams = mem.get_repeated_trigrams(limit=8)
        cand_words: set[str] = set()
        for ng in repeated_trigrams:
            for w in re.findall(r"[a-z']{6,}", ng.lower()):
                if w not in _LOGIT_STOPWORDS:
                    cand_words.add(w)
        for w in sorted(cand_words)[:6]:
            toks = llm.tokenize_llama(f" {w}")
            if toks and str(toks[0]) not in bias:
                bias[str(toks[0])] = -1.0
    return bias


def _local_sampler_params(
    provider: str,
    llm: LLMClient | None = None,
    mem: MemoryStore | None = None,
) -> dict[str, object] | None:
    """Balanced llama-server DRY + mild penalties so 4B prose avoids loops without choking length."""
    if provider != "llama":
        return None
    params: dict[str, object] = {
        "dry_multiplier": 0.55,
        "dry_base": 1.75,
        "dry_allowed_length": 4,
        "dry_penalty_last_n": 1024,
        "xtc_probability": 0.0,
        "repeat_penalty": 1.04,
        "repeat_last_n": 512,
        "presence_penalty": 0.05,
        "min_p": 0.05,
        "top_p": 0.95,
    }
    lb = _build_local_logit_bias(llm, mem)
    if lb:
        params["logit_bias"] = lb
    return params


def _norm_long_sentences(text: str) -> set[str]:
    out: set[str] = set()
    for s in re.split(r"(?<=[.!?])\s+", text or ""):
        s2 = re.sub(r"[^a-z0-9 ]+", " ", s.lower()).strip()
        if len(s2.split()) >= 8:
            out.add(s2)
    return out


def _extract_subtitle(title: str) -> str:
    """Strip leading 'Chapter N:' prefix so subtitles can be compared cleanly."""
    return re.sub(r"^(?:chapter|ch\.?)\s+\d+\s*[:\-\u2014]?\s*", "", (title or "").strip(), flags=re.I).strip()


_TITLE_STOPWORDS = {"the", "and", "for", "from", "with", "into", "over", "under", "of", "in", "on", "to", "a", "an", "at", "by"}


def _title_content_tokens(title: str) -> list[str]:
    """Extract normalized content tokens from a chapter subtitle (strips possessive 's)."""
    sub = _extract_subtitle(title).lower()
    raw = re.findall(r"[a-z0-9']{2,}", sub)
    out: list[str] = []
    for tok in raw:
        clean = tok[:-2] if tok.endswith("'s") and len(tok) > 3 else tok.strip("'")
        if len(clean) >= 2 and clean not in _TITLE_STOPWORDS:
            out.append(clean)
    return out


def _overused_title_words(recent_titles: list[str], min_count: int = 2) -> list[str]:
    """Return subtitle content words appearing >= min_count times in recent_titles."""
    counts: Counter[str] = Counter()
    for rt in recent_titles:
        counts.update(set(_title_content_tokens(rt)))
    return sorted(w for w, c in counts.items() if c >= min_count)


def _title_is_duplicate(candidate: str, recent_titles: list[str]) -> bool:
    """True if candidate subtitle duplicates a recent title, repeats last title's lead word, or reuses a cooldown motif word."""
    cand_sub = _extract_subtitle(candidate).lower()
    if not cand_sub:
        return False
    cand_list = _title_content_tokens(candidate)
    cand_toks = set(cand_list)
    if not cand_toks:
        return False
    overused = set(_overused_title_words(recent_titles[-8:], min_count=2))
    if cand_toks & overused:
        return True
    if recent_titles:
        last_list = _title_content_tokens(recent_titles[-1])
        if last_list and cand_list[0] == last_list[0]:
            return True
    for rt in recent_titles:
        r_sub = _extract_subtitle(rt).lower()
        if not r_sub:
            continue
        if cand_sub == r_sub:
            return True
        r_toks = set(_title_content_tokens(rt))
        if r_toks:
            jacc = len(cand_toks & r_toks) / len(cand_toks | r_toks)
            if jacc >= 0.60:
                return True
    return False


def _dialogue_ratio(text: str) -> float:
    """Fraction of characters inside double-quoted spoken dialogue."""
    raw = text or ""
    if not raw.strip():
        return 0.0
    quoted_chars = sum(len(m.group(0)) for m in _DOUBLE_QUOTED_RE.finditer(raw))
    return quoted_chars / max(1, len(raw))


def _internal_repeat_ratio(text: str) -> float:
    """Fraction of long sentences (>=8 words) duplicated within the SAME beat (catches intra-beat loops)."""
    sents = [
        re.sub(r"[^a-z0-9 ]+", " ", s.lower()).strip()
        for s in re.split(r"(?<=[.!?])\s+", text or "")
    ]
    long_sents = [s for s in sents if len(s.split()) >= 8]
    if len(long_sents) < 2:
        return 0.0
    unique_cnt = len(set(long_sents))
    return (len(long_sents) - unique_cnt) / len(long_sents)


_OPENER_FRAME_WORDS = {
    "the", "a", "an", "is", "are", "was", "were", "be", "been", "being",
    "isn't", "aren't", "wasn't", "weren't", "don't", "doesn't", "didn't",
    "can't", "won't", "not", "no", "never", "just", "only", "merely", "anymore",
    "longer", "still", "already", "yet", "but", "rather", "instead", "than",
    "i", "i'm", "i've", "we", "we're", "you", "you're", "he", "he's", "she", "she's",
    "it", "it's", "they", "they're", "this", "that", "these", "those",
    "my", "our", "your", "his", "her", "its", "their",
    "in", "on", "at", "of", "to", "for", "from", "into", "with", "without", "after", "before",
    "as", "like", "until", "when", "while", "where", "if",
}


def _extract_recent_openers(cross_avoid: str, prev_raw: str) -> list[str]:
    """Extract clean opening snippets from prev_raw (stripping all markdown headers) and cross_avoid."""
    recent_openers: list[str] = []
    if prev_raw:
        body = re.sub(r"^(?:\s*#[^\n]*\n+)+", "", prev_raw.strip())
        if body:
            recent_openers.append(body[:260])
    for m in re.finditer(r'Open:\s*"(.+?)(?:\.\.\.)?"\s*\|\s*End:', cross_avoid or ""):
        op = m.group(1).strip()
        if op and op not in recent_openers:
            recent_openers.append(op)
    return recent_openers


def _opener_window(text: str, max_sents: int = 2) -> str:
    """Return the first 1-2 sentences (up to 240 chars) for opener comparison."""
    clean = (text or "").strip()[:240]
    parts = [s.strip() for s in re.split(r"(?<=[.!?])\s+", clean) if s.strip()]
    return " ".join(parts[:max_sents]) if parts else clean


def _opener_skeleton(text: str) -> tuple[list[str], int]:
    """Build a syntactic frame skeleton preserving function/negation/pronoun words and inflection slots."""
    toks = re.findall(r"[a-z0-9']+", _opener_window(text, max_sents=2).lower())[:24]
    skel: list[str] = []
    frame_cnt = 0
    for t in toks:
        if t in _OPENER_FRAME_WORDS:
            skel.append(t)
            frame_cnt += 1
        elif len(t) > 5 and t.endswith("ing"):
            skel.append("_ING")
        elif len(t) > 4 and t.endswith("ed"):
            skel.append("_ED")
        else:
            skel.append("_W")
    return skel, frame_cnt


def _shares_recent_opener(candidate: str, cross_avoid: str, prev_raw: str) -> bool:
    """True when Beat 1 repeats a recent opener via prefix, content overlap, edit similarity, or structural snowclone."""
    cand_clean = (candidate or "").strip()
    cand_words = re.findall(r"[a-z0-9']+", cand_clean.lower())
    if len(cand_words) < 3:
        return False
    cand_first_sent = _opener_window(cand_clean, max_sents=1)
    cand_two_sents = _opener_window(cand_clean, max_sents=2)
    stop = {"the", "and", "for", "that", "this", "with", "from", "into", "my", "his", "her", "their", "our"}
    cand_toks_1 = {t for t in re.findall(r"[a-z0-9']{3,}", cand_first_sent.lower()) if t not in stop}
    cand_toks_2 = {t for t in re.findall(r"[a-z0-9']{3,}", cand_two_sents.lower()) if t not in stop}
    cand_win_words = re.findall(r"[a-z0-9']+", cand_two_sents.lower())[:22]
    cand_skel, cand_frame = _opener_skeleton(cand_clean)

    for op in _extract_recent_openers(cross_avoid, prev_raw):
        op_words = re.findall(r"[a-z0-9']+", op.lower())
        if len(op_words) >= 3 and cand_words[:3] == op_words[:3]:
            return True
        op_first = _opener_window(op, max_sents=1)
        op_two = _opener_window(op, max_sents=2)
        op_toks_1 = {t for t in re.findall(r"[a-z0-9']{3,}", op_first.lower()) if t not in stop}
        if len(cand_toks_1) >= 4 and len(op_toks_1) >= 4:
            if len(cand_toks_1 & op_toks_1) / len(cand_toks_1 | op_toks_1) >= 0.50:
                return True
        op_toks_2 = {t for t in re.findall(r"[a-z0-9']{3,}", op_two.lower()) if t not in stop}
        if len(cand_toks_2) >= 5 and len(op_toks_2) >= 5:
            if len(cand_toks_2 & op_toks_2) / len(cand_toks_2 | op_toks_2) >= 0.45:
                return True
        op_win_words = re.findall(r"[a-z0-9']+", op_two.lower())[:22]
        if len(cand_win_words) >= 6 and len(op_win_words) >= 6:
            if difflib.SequenceMatcher(None, cand_win_words, op_win_words).ratio() >= 0.62:
                return True
        op_skel, op_frame = _opener_skeleton(op)
        if cand_frame >= 4 and op_frame >= 4 and len(cand_skel) >= 6 and len(op_skel) >= 6:
            if difflib.SequenceMatcher(None, cand_skel, op_skel).ratio() >= 0.80:
                return True
    return False


_BEAT_OV_STOP = {
    "the", "and", "for", "that", "this", "with", "from", "into", "over", "under",
    "have", "has", "had", "was", "were", "are", "is", "not", "but", "they", "them",
    "their", "his", "her", "its", "our", "your", "you", "she", "him", "who", "what",
    "when", "where", "which", "while", "will", "would", "could", "should", "just",
    "only", "than", "then", "now", "here", "there", "like", "out", "all", "can",
}


def _word_shingles(text: str, n: int = 4) -> set[str]:
    toks = re.findall(r"[a-z0-9']+", (text or "").lower())
    if len(toks) < n:
        return set()
    return {" ".join(toks[i : i + n]) for i in range(len(toks) - n + 1)}


def _beat_overlap(candidate: str, prior_beats: list[str]) -> float:
    """Detect both verbatim and paraphrased beat replays via sentence-token Jaccard + 4-gram shingle overlap."""
    if not candidate or not prior_beats:
        return 0.0
    cand_sents = list(_norm_long_sentences(candidate))
    prior_sents: list[str] = []
    for b in prior_beats:
        prior_sents.extend(_norm_long_sentences(b))
    prior_exact = set(prior_sents)

    sent_ratio = 0.0
    if cand_sents and prior_sents:
        prior_tok_sets = [
            {w for w in s.split() if len(w) >= 3 and w not in _BEAT_OV_STOP}
            for s in prior_sents
        ]
        prior_4grams = [_word_shingles(s, 4) for s in prior_sents]
        matched = 0
        for cs in cand_sents:
            if cs in prior_exact:
                matched += 1
                continue
            c_toks = {w for w in cs.split() if len(w) >= 3 and w not in _BEAT_OV_STOP}
            c_4g = _word_shingles(cs, 4)
            is_paraphrase = False
            for p_toks, p_4g in zip(prior_tok_sets, prior_4grams):
                if len(c_toks) >= 4 and len(p_toks) >= 4:
                    shared = len(c_toks & p_toks)
                    if shared >= 4 and (shared / min(len(c_toks), len(p_toks))) >= 0.50:
                        is_paraphrase = True
                        break
                if len(c_4g) >= 3 and p_4g:
                    if len(c_4g & p_4g) / len(c_4g) >= 0.40:
                        is_paraphrase = True
                        break
            if is_paraphrase:
                matched += 1
        sent_ratio = matched / len(cand_sents)

    cand_shingles = _word_shingles(candidate, 4)
    prior_shingles: set[str] = set()
    for b in prior_beats:
        prior_shingles |= _word_shingles(b, 4)
    shingle_ratio = (len(cand_shingles & prior_shingles) / len(cand_shingles)) if len(cand_shingles) >= 12 else 0.0
    return max(sent_ratio, shingle_ratio)


def _scrub_artifacts(text: str) -> str:
    """Deterministic canon scrub: meta beat markers, site chrome lines, em-dashes (canon uses zero)."""
    t = text or ""
    t = re.sub(r"(?m)^[ \t]*Beat \d+ complete\.?[ \t]*\n?", "", t)
    t = re.sub(r"[ \t]*Beat \d+ complete\.?[ \t]*$", "", t, flags=re.M)
    t = re.sub(r"(?m)^[ \t]*(Please help us improve[^\n]*|Advertisement(?![a-z]))[ \t]*\n?", "", t)
    t = t.replace(" \u2014 ", ", ").replace("\u2014", ", ")
    t = re.sub(r",\s*,", ",", t)
    t = re.sub(r"\s+,", ",", t)
    t = re.sub(r"\n{3,}", "\n\n", t)
    return t.strip()


_TERMINAL_ENDS = tuple('.!?"\')]…*')


def _looks_truncated(llm, text: str) -> bool:
    """True when a response was cut mid-sentence (token budget) or lacks terminal punctuation."""
    if str(getattr(llm, "last_finish_reason", "") or "") == "length":
        return True
    t = text.rstrip()
    if not t:
        return True
    return t[-1] not in _TERMINAL_ENDS


def _chat_with_truncation_retry(
    llm,
    *,
    messages: list[dict[str, str]],
    provider: str,
    temperature: float,
    max_tokens: int,
    enable_thinking: bool,
    extra_params: dict | None = None,
) -> str:
    """One call; if the response was cut mid-sentence, retry once with double budget.

    Returns whichever attempt is complete (or the longer one if both were cut) -
    the caller's length guard still decides whether a rewrite beats the original.
    """
    out = llm.chat(
        messages=messages,
        provider=provider,
        temperature=temperature,
        max_tokens=max_tokens,
        enable_thinking=enable_thinking,
        extra_params=extra_params,
    ).strip()
    if not _looks_truncated(llm, out):
        return out
    retry_tokens = min(int(max_tokens * 1.5), 6144) if provider in ("ollama", "llama") else (max_tokens * 2)
    print(
        f"      [Truncation Guard] finish={getattr(llm, 'last_finish_reason', '?')} "
        f"tail=...{out[-50:]!r} -> retry with {retry_tokens} tokens",
        flush=True,
    )
    out2 = llm.chat(
        messages=messages,
        provider=provider,
        temperature=temperature,
        max_tokens=retry_tokens,
        enable_thinking=enable_thinking,
        extra_params=extra_params,
    ).strip()
    if out2 and (not _looks_truncated(llm, out2) or len(out2) > len(out)):
        return out2
    return out


def _expand_short_beat(
    llm: LLMClient,
    part: str,
    beat: str,
    words_per_beat: int,
    provider: str,
    is_local: bool,
    sampler: dict[str, object] | None,
    need_dialogue: bool = False,
) -> str:
    """Expand an under-length beat seamlessly up to 2 passes until it clears BEAT_MIN_WORD_RATIO."""
    min_words = int(words_per_beat * BEAT_MIN_WORD_RATIO)
    for _ in range(2):
        cur_words = len(part.split())
        if cur_words >= min_words:
            break
        needed = max(120, words_per_beat - cur_words)
        dlg_req = (
            " Include at least 3-4 sharp lines of quoted spoken dialogue between active characters."
            if need_dialogue and _dialogue_ratio(part) < 0.14
            else ""
        )
        expand_prompt = f"""Continue and deepen this scene beat with concrete sensory action, dialogue, and subtext (~{needed} more words) without repeating or summarizing earlier lines:{dlg_req}

CURRENT BEAT GOAL: {beat}

TEXT SO FAR:
{part}"""
        extra = _chat_with_truncation_retry(
            llm,
            messages=[
                {"role": "system", "content": ANTI_SLOP_SYSTEM_RULES},
                {"role": "user", "content": expand_prompt},
            ],
            provider=provider,
            temperature=0.75,
            max_tokens=(min(1200, max(400, int(needed * 2.4))) if is_local else 1800),
            enable_thinking=(not is_local),
            extra_params=sampler,
        )
        if not extra or _beat_overlap(extra, [part]) > 0.35:
            break
        part = f"{part}\n\n{extra}"
    return part


def draft_chapter(
    llm: LLMClient,
    mem: MemoryStore,
    context: str,
    plan: dict,
    word_target: int,
    provider: str,
    char_sim: str = "",
    prev_raw_text: str = "",
) -> str:
    """DOC / Re3 Recursive Beat-by-Beat Drafting with strict POV lock and length guard."""
    beats = _lst(plan.get("beats")) or ["Write the complete chapter."]
    words_per_beat = max(280, word_target // len(beats))
    pov = plan.get("pov_character", "Maxwell")
    ch_type = plan.get("chapter_type", "MAXWELL_MAIN" if pov.lower() == "maxwell" else "ENSEMBLE_POV")
    pov_voice = plan.get("pov_voice_mode") or ("1st-person present ('I')" if ch_type == "MAXWELL_MAIN" else f"3rd-person limited PRESENT ({pov})")
    scene_turn = plan.get("scene_turn") or plan.get("cliffhanger_type") or "escalation_rupture"
    cross_avoid = mem.get_cross_chapter_avoid_text()
    sim_block = f"\n\n## CHARACTER VOICE SIMULATION NOTES\n{char_sim}" if char_sim else ""
    avoid_block = f"\n\n## CROSS-CHAPTER REPETITION GUARD\n{cross_avoid}" if cross_avoid else ""
    written_beats: list[str] = []
    completed_beat_ledger: list[str] = []

    is_local = provider in ("ollama", "llama")
    sampler = _local_sampler_params(provider, llm=llm, mem=mem)
    # nvidia may ignore chat_template_kwargs (thinking stays on) -> reserve thinking room
    beat_max_tokens = min(1800, max(900, int(words_per_beat * 2.4))) if is_local else 3200
    prev_corpus = [prev_raw_text] if prev_raw_text else []
    active_ents = _lst(plan.get("active_entities"))
    matched_chars = [e for e in mem.find_matching_entities(active_ents) if e.category == "character"]
    multi_char_scene = bool(char_sim) or len(matched_chars) >= 2 or (not mem.list_all_entity_names(limit=1) and len(active_ents) >= 2)
    recent_openers = _extract_recent_openers(cross_avoid, prev_raw_text)
    the_opener_streak = sum(1 for op in recent_openers[:4] if re.match(r"^the\s+", op.strip(), flags=re.I))
    for idx, beat in enumerate(beats, start=1):
        so_far = "\n\n".join(written_beats)[-(2200 if is_local else 6000):] if written_beats else "(Opening of chapter)"
        ledger_block = (
            "\n## ALREADY HAPPENED IN EARLIER BEATS (DO NOT RE-ENACT OR PARAPHRASE):\n"
            + "\n".join(completed_beat_ledger)
            + "\n"
            if completed_beat_ledger
            else ""
        )
        cum_dial = _dialogue_ratio("\n\n".join(written_beats)) if written_beats else 0.0
        last_dial = _dialogue_ratio(written_beats[-1]) if written_beats else 0.0
        opener_rule = ""
        if idx == 1 and recent_openers:
            banned_ops = "; ".join(f'"{_opener_window(op, max_sents=1)[:95]}"' for op in recent_openers[:4])
            opener_rule = (
                f"\nOPENING DIVERSITY RULE: Start with a completely fresh sentence structure and sensory/action hook. "
                f"NEVER reuse the wording, cadence, or 'X isn\'t/aren\'t just Y anymore' snowclone of recent openers ({banned_ops})."
            )
            if the_opener_streak >= 2:
                opener_rule += " Recent chapters repeatedly opened with 'The <noun>...'; open this chapter with spoken dialogue, an active verb, or 'I ...' instead."
        next_guard = (
            f"\nNEXT BEAT BOUNDARY (DO NOT write this yet — stop cleanly right before it): {beats[idx]}"
            if idx < len(beats)
            else ""
        )
        closing_rule = (
            f"\nEND RULE: Close this final beat with a {scene_turn} scene turn. No moralizing wrap-up."
            if idx == len(beats)
            else ""
        )
        if multi_char_scene and written_beats and (cum_dial < 0.15 or last_dial < 0.12):
            dialogue_nudge = (
                f"\nDIALOGUE TARGET (current chapter dialogue={cum_dial:.0%}, target 15-25%): "
                "Earlier beats were narration-heavy. Deliver 4-6 sharp, back-and-forth quoted spoken lines between present characters in this beat instead of summarizing speech in narration."
            )
        elif multi_char_scene and idx == 1:
            dialogue_nudge = (
                "\nDIALOGUE TARGET (15-25%): Active characters are present; weave 3-4 sharp lines of quoted spoken dialogue into this opening beat."
            )
        else:
            dialogue_nudge = ""
        beat_dlg_footer = (
            "Include 3-5 sharp lines of quoted spoken dialogue between present characters in this beat (target 15-25% dialogue)."
            if multi_char_scene
            else "Include at least two lines of spoken dialogue in this beat unless it is a solitary or pure-action beat."
        )
        prompt = f"""{context}{sim_block}{avoid_block}

---

## CHAPTER: {plan.get('chapter_title', '')}
[CURRENT POV LOCK: {pov} ({ch_type}) — Maintain {pov_voice}; DO NOT head-hop into other characters' minds.]

{ledger_block}## PROSE WRITTEN SO FAR IN THIS CHAPTER:
{so_far}

## CURRENT BEAT TO WRITE ({idx}/{len(beats)}, target ~{words_per_beat} words, hard ceiling {int(words_per_beat * 1.7)} words):
{beat}{opener_rule}{next_guard}{closing_rule}{dialogue_nudge}

Write ONLY this beat now in continuous paragraphs (no '***' or '---' scene-break dividers), picking up seamlessly from the prose above.
{beat_dlg_footer}"""

        part = _chat_with_truncation_retry(
            llm,
            messages=[
                {"role": "system", "content": ANTI_SLOP_SYSTEM_RULES},
                {"role": "user", "content": prompt},
            ],
            provider=provider,
            temperature=0.78,
            max_tokens=beat_max_tokens,
            enable_thinking=(not is_local),
            extra_params=sampler,
        )

        # Repetition, intra-beat loop & previous-chapter verbatim copy gate BEFORE expansion
        overlap = _beat_overlap(part, written_beats)
        prev_overlap = _beat_overlap(part, prev_corpus) if prev_corpus else 0.0
        self_repeat = _internal_repeat_ratio(part)
        opener_repeat = idx == 1 and _shares_recent_opener(part, cross_avoid, prev_raw_text)
        already_expanded = False
        if overlap > 0.34 or prev_overlap > 0.25 or self_repeat > 0.20 or opener_repeat:
            print(
                f"      [Beat Gate] beat {idx}/{len(beats)} overlap={overlap:.2f} prev_copy={prev_overlap:.2f} "
                f"self_loop={self_repeat:.2f} opener_dup={opener_repeat} -> regenerating beat",
                flush=True,
            )
            rejected_open = _opener_window(part, max_sents=2)[:140]
            opener_ban_note = (
                f' Specifically, your rejected opening "{rejected_open}" echoed a recent chapter opener or snowclone; '
                "start with a completely different opening (e.g., direct spoken dialogue or a sharp physical action)."
                if opener_repeat
                else ""
            )
            retry_prompt = f"""{prompt}

IMPORTANT: Your previous attempt repeated sentences already written in earlier beats, looped internally, or copied a recent chapter opening.{opener_ban_note} Rewrite beat {idx} ({beat}) using ENTIRELY NEW sentences, images, and actions. Do not reuse any sentence from the previous chapter or prose above."""
            old_score = overlap + prev_overlap + self_repeat + (0.5 if opener_repeat else 0.0)
            min_accept_words = max(int(words_per_beat * 0.55), int(len(part.split()) * 0.70))
            max_gate_retries = 2 if (idx == 1 and opener_repeat) else 1
            for g_try in range(max_gate_retries):
                cur_retry_prompt = retry_prompt if g_try == 0 else (
                    retry_prompt
                    + '\nCRITICAL: Your first retry STILL matched a recent opener. Begin the very first sentence with quoted spoken dialogue ("...") or "I <present-tense action verb>..."'
                )
                part2 = _chat_with_truncation_retry(
                    llm,
                    messages=[
                        {"role": "system", "content": ANTI_SLOP_SYSTEM_RULES},
                        {"role": "user", "content": cur_retry_prompt},
                    ],
                    provider=provider,
                    temperature=0.85 if g_try == 0 else 0.90,
                    max_tokens=beat_max_tokens,
                    enable_thinking=(not is_local),
                    extra_params=sampler,
                )
                if not part2:
                    continue
                part2 = _expand_short_beat(
                    llm, part2, beat, words_per_beat, provider, is_local, sampler,
                    need_dialogue=multi_char_scene,
                )
                new_ov = _beat_overlap(part2, written_beats)
                new_prev_ov = _beat_overlap(part2, prev_corpus) if prev_corpus else 0.0
                new_self = _internal_repeat_ratio(part2)
                new_opener_repeat = idx == 1 and _shares_recent_opener(part2, cross_avoid, prev_raw_text)
                new_score = new_ov + new_prev_ov + new_self + (0.5 if new_opener_repeat else 0.0)
                if new_score < old_score and len(part2.split()) >= min_accept_words:
                    part = part2
                    already_expanded = True
                    if not new_opener_repeat:
                        break
                elif not new_opener_repeat:
                    break

        # Length enforcement: expand short beats (<72% target) up to 2 passes (skip if part2 was already expanded)
        if not already_expanded:
            part = _expand_short_beat(
                llm, part, beat, words_per_beat, provider, is_local, sampler,
                need_dialogue=multi_char_scene,
            )

        written_beats.append(part)
        completed_beat_ledger.append(f"- Beat {idx} (DONE): {beat[:160]}")

    return "\n\n".join(written_beats)


def select_best_candidate(
    llm: LLMClient,
    candidates: list[str],
    plan: dict,
    provider: str,
) -> str:
    """Best-of-N + Blind Peer Critic: rank candidates on style match, low slop, tension, and POV discipline."""
    if len(candidates) == 1:
        return candidates[0]

    scored: list[tuple[float, int, str]] = []
    summaries: list[str] = []
    for i, cand in enumerate(candidates):
        m = analyze_prose_metrics(cand)
        slop_penalty = len(m["phrase_hits"]) * 2.0 + sum(m["regex_hits"].values()) * 1.5
        summaries.append(
            f"Candidate {i}: words={m['word_count']}, burstiness={m['sentence_burstiness']}, slop_hits={len(m['phrase_hits'])}, regex_hits={m['regex_hits']}\n"
            f"Excerpt:\n{cand[:2500]}\n...\n{cand[-1500:]}"
        )

    prompt = f"""Act as a Blind Peer Literary Critic judging {len(candidates)} drafts for '{plan.get('chapter_title', '')}' (POV={plan.get('pov_character', 'Protagonist')}, Type={plan.get('chapter_type', 'MAXWELL_MAIN')}).
Score each candidate 0-10 on voice authenticity, subtext, power-scaling logic, and {plan.get('scene_turn', 'escalation_rupture')} scene-turn punch.
Return strict JSON: {{"best_index": 0, "reason": "brief critique"}}

{chr(10).join(summaries)}"""

    try:
        res = llm.chat_json(
            messages=[
                {"role": "system", "content": "You are a ruthless Literary Critic. Prefer jagged authentic prose over polished AI melodrama."},
                {"role": "user", "content": prompt},
            ],
            provider=provider,
            temperature=0.1,
            max_tokens=400,
        )
        best_idx = int(res.get("best_index", 0))
        if 0 <= best_idx < len(candidates):
            print(f"      Best-of-{len(candidates)} picked Candidate {best_idx} ({res.get('reason', '')})")
            return candidates[best_idx]
    except Exception:
        pass

    for i, cand in enumerate(candidates):
        m = analyze_prose_metrics(cand)
        score = m["sentence_burstiness"] - len(m["phrase_hits"]) * 3.0 - sum(m["regex_hits"].values()) * 2.0
        scored.append((score, i, cand))
    scored.sort(key=lambda x: x[0], reverse=True)
    return scored[0][2]


def _targeted_paragraph_humanize(
    llm: LLMClient,
    mem: MemoryStore,
    draft: str,
    provider: str,
    pov_character: str = "Maxwell",
    chapter_type: str = "MAXWELL_MAIN",
    flags: list[str] | None = None,
    need_dialogue_boost: bool = False,
) -> str | None:
    """Fast-path surgical paragraph repair: rewrites ONLY offending paragraphs and splices them back.

    Also handles surgical dialogue enrichment on 2-4 narration-heavy paragraphs when dialogue_ratio
    is low, eliminating full-chapter echoing on T4 llama-server (~8-10x faster) while guaranteeing 0%
    shrinkage across untouched paragraphs. Returns None when edits are global or markers fail to parse.
    """
    paras = [p.strip() for p in re.split(r"\n\s*\n", draft.strip()) if p.strip()]
    if len(paras) < 4:
        return None

    severe_flagged: list[tuple[int, list[str]]] = []
    minor_flagged: list[tuple[int, list[str]]] = []
    for i, para in enumerate(paras):
        if para.startswith("#"):
            continue
        pm = analyze_prose_metrics(para)
        pl = lint_present_tense_and_voice(para, pov_character=pov_character, chapter_type=chapter_type)
        reasons: list[str] = []
        is_severe = False
        if pm["phrase_hits"]:
            reasons.append(f"banned phrases: {', '.join(pm['phrase_hits'])}")
            is_severe = True
        if pm["regex_hits"]:
            reasons.append(f"AI syntax tells: {list(pm['regex_hits'].keys())}")
        if pl["past_tense_slips"] > 0:
            reasons.append(f"past-tense narration ({pl['past_tense_examples'][:2]}) -> convert narration to present tense")
            is_severe = True
        if chapter_type == "MAXWELL_MAIN" and pl["pov_3rd_slips"] > 0:
            reasons.append(f"3rd-person POV slip ({pl['pov_3rd_examples'][:1]}) -> convert to 1st-person 'I'")
            is_severe = True
        if reasons:
            if is_severe:
                severe_flagged.append((i, reasons))
            else:
                minor_flagged.append((i, reasons))

    max_batch = min(12, max(3, int(len(paras) * 0.45)))
    if len(severe_flagged) > max_batch:
        return None

    flagged_map: dict[int, list[str]] = {i: list(r) for i, r in severe_flagged}
    # Surgically enrich up to 3-4 narration-heavy paragraphs when chapter dialogue ratio is below target
    if need_dialogue_boost:
        narr_candidates = [
            i for i, para in enumerate(paras)
            if not para.startswith("#")
            and len(para.split()) >= 40
            and '"' not in para
            and "\u201c" not in para
        ]
        # Prefer paragraphs already flagged or spread evenly across the chapter
        chosen_dlg: list[int] = []
        if narr_candidates:
            target_n = min(4, len(narr_candidates), max(2, max_batch - len(flagged_map)))
            if len(narr_candidates) <= target_n:
                chosen_dlg = narr_candidates
            else:
                step = len(narr_candidates) / target_n
                chosen_dlg = [narr_candidates[int(k * step)] for k in range(target_n)]
        for i in chosen_dlg:
            if i in flagged_map or len(flagged_map) < max_batch:
                flagged_map.setdefault(i, []).append(
                    "low chapter dialogue -> weave 2-4 sharp, in-character quoted spoken lines into this moment while keeping all plot facts and present-tense narration intact"
                )

    for i, reasons in minor_flagged:
        if len(flagged_map) >= max_batch:
            break
        if i not in flagged_map:
            flagged_map[i] = list(reasons)

    flagged_indices = sorted(flagged_map.items(), key=lambda x: x[0])
    if not flagged_indices:
        return None

    blocks = []
    total_flagged_words = 0
    for tag_n, (p_idx, reasons) in enumerate(flagged_indices, start=1):
        total_flagged_words += len(paras[p_idx].split())
        blocks.append(f"[P{tag_n}] (Fix: {'; '.join(reasons)})\n{paras[p_idx]}")

    prompt = (
        "Surgically fix ONLY the numbered paragraphs below according to each tag's Fix note. "
        "Keep ALL plot facts, names, dialogue meaning, mature tone, and length identical. "
        "Return EVERY fixed paragraph prefixed with its exact [P1], [P2], ... marker and nothing else.\n\n"
        + "\n\n".join(blocks)
    )
    is_local = provider in ("ollama", "llama")
    budget = min(4096, max(512, int(total_flagged_words * (2.2 if is_local else 3.0))))
    if not is_local:
        budget += 1500
    raw = _chat_with_truncation_retry(
        llm,
        messages=[
            {"role": "system", "content": ANTI_SLOP_SYSTEM_RULES},
            {"role": "user", "content": prompt},
        ],
        provider=provider,
        temperature=0.35,
        max_tokens=budget,
        enable_thinking=False,
        extra_params=_local_sampler_params(provider, llm=llm, mem=mem),
    )
    # Parse [P1] ... [P2] ... blocks
    matches = list(re.finditer(r"(?m)^\[P(\d+)\]\s*", raw))
    if len(matches) != len(flagged_indices):
        return None
    replacements: dict[int, str] = {}
    for m_i, m in enumerate(matches):
        tag_num = int(m.group(1))
        if tag_num < 1 or tag_num > len(flagged_indices):
            return None
        start = m.end()
        end = matches[m_i + 1].start() if m_i + 1 < len(matches) else len(raw)
        fixed_text = raw[start:end].strip()
        orig_idx = flagged_indices[tag_num - 1][0]
        # Guard per-paragraph shrinkage (must retain >=65% of paragraph words)
        if not fixed_text or len(fixed_text.split()) < max(4, int(len(paras[orig_idx].split()) * 0.65)):
            return None
        replacements[orig_idx] = fixed_text

    if len(replacements) != len(flagged_indices):
        return None
    out_paras = [replacements.get(i, para) for i, para in enumerate(paras)]
    print(
        f"      [Targeted Repair] patched {len(replacements)}/{len(paras)} paragraphs (~{total_flagged_words}w) "
        f"without full-chapter rewrite",
        flush=True,
    )
    return "\n\n".join(out_paras)


def humanize_prose(
    llm: LLMClient,
    mem: MemoryStore,
    draft: str,
    provider: str,
    lint_info: dict | None = None,
    pov_character: str = "Maxwell",
    chapter_type: str = "MAXWELL_MAIN",
    require_dialogue: bool = True,
) -> tuple[str, dict]:
    """Run algorithmic slop & tense diagnostics + targeted rewrite pass without touching canon facts."""
    metrics = analyze_prose_metrics(draft)
    if lint_info is None:
        lint_info = lint_present_tense_and_voice(
            draft, pov_character=pov_character, chapter_type=chapter_type
        )
    cross_avoid = mem.get_cross_chapter_avoid_text()
    flags: list[str] = []
    global_issue = False
    if metrics["phrase_hits"]:
        flags.append(f"Banned phrases found: {', '.join(metrics['phrase_hits'])}")
    if metrics["regex_hits"]:
        flags.append(f"AI syntax tells detected: {metrics['regex_hits']} (eliminate contrastive 'not X, but Y', tacked '-ing' endings, and 3-fragment chains)")
    if metrics["em_dash_count"] > 12:
        flags.append(f"Excessive em-dashes ({metrics['em_dash_count']}): cut by at least half.")
    if metrics["sentence_burstiness"] < 5.5:
        flags.append(f"Low sentence variance ({metrics['sentence_burstiness']}): vary lengths aggressively.")
        global_issue = True
    if lint_info:
        if lint_info.get("past_tense_examples") and (not lint_info.get("passed", True) or lint_info.get("past_tense_slips", 0) > 3):
            flags.append(
                f"Past-tense narration slips outside dialogue ({lint_info['past_tense_slips']} hits, e.g. {lint_info['past_tense_examples'][:3]}): rewrite narration strictly into present tense."
            )
        if lint_info.get("pov_3rd_examples"):
            flags.append(
                f"3rd-person POV slip on Maxwell ({lint_info['pov_3rd_examples'][:2]}): convert narration strictly back to 1st-person 'I'."
            )
        min_dlg = 0.14 if require_dialogue else 0.05
        need_dlg_boost = bool(require_dialogue and float(lint_info.get("dialogue_ratio", 1.0)) < min_dlg)
        if float(lint_info.get("dialogue_ratio", 1.0)) < min_dlg:
            flags.append(
                f"Low spoken dialogue ratio ({lint_info['dialogue_ratio']}): include sharp, natural spoken exchanges between active characters in the scene."
            )
    else:
        need_dlg_boost = False

    # Fast surgical path for localized tense/POV/slop/dialogue issues (saves ~8-10x latency on local T4)
    if flags and not global_issue:
        spliced = _targeted_paragraph_humanize(
            llm,
            mem,
            draft,
            provider=provider,
            pov_character=pov_character,
            chapter_type=chapter_type,
            flags=flags,
            need_dialogue_boost=need_dlg_boost,
        )
        if spliced is not None:
            return spliced, metrics

    prompt = f"""Rewrite and tighten this chapter draft ONLY where needed to fix the diagnostics below, while keeping ALL plot events, names, power tiers, items, explicit/mature relationship scenes, author cadence, and canon facts 100% IDENTICAL (do NOT censor, soften, or fade-to-black mature scenes).
Return the COMPLETE rewritten chapter from first paragraph to last (every unchanged paragraph included as-is) - never a summary, excerpt, or partial rewrite.
Algorithmic Diagnostics:
{chr(10).join('- ' + f for f in flags) or '- Subtle polish for sharper subtext & natural rhythm'}

{cross_avoid}

DRAFT:
{draft}"""
    if provider in ("ollama", "llama"):
        budget = min(6144, max(2400, int(len(draft.split()) * 2.0)))
    else:
        budget = max(8192, len(draft.split()) * 3) + 4000  # reserve thinking room for cloud reasoning models
    rewritten = _chat_with_truncation_retry(
        llm,
        messages=[
            {"role": "system", "content": ANTI_SLOP_SYSTEM_RULES},
            {"role": "user", "content": prompt},
        ],
        provider=provider,
        temperature=0.6,
        # full-chapter echo budget: never truncate mid-sentence (thinking would eat it)
        max_tokens=budget,
        enable_thinking=False,
        extra_params=_local_sampler_params(provider, llm=llm, mem=mem),
    )
    # guard: align tense/POV floor with CUMULATIVE_MIN_WORD_RATIO (0.78) so [4/7] never deadlocks [5/7]
    min_ratio = (
        CUMULATIVE_MIN_WORD_RATIO
        if lint_info and (not lint_info.get("passed", True) or lint_info.get("past_tense_slips", 0) > 3 or lint_info.get("pov_3rd_examples"))
        else REWRITE_MIN_WORD_RATIO
    )
    if len(rewritten.split()) < min_ratio * len(draft.split()):
        print(
            f"      [Humanize Guard] rewrite returned {len(rewritten.split())}w vs draft "
            f"{len(draft.split())}w -> keeping original draft"
        )
        return draft, metrics
    return rewritten, metrics


def _compact_audit_canon(mem: MemoryStore, active_entities: list[str], chapter_num: int) -> str:
    """Build targeted non-truncated canon snapshot specifically for Continuity Auditing."""
    blocks: list[str] = []
    wr = mem.get_relevant_world_rules(active_entities=active_entities, max_chars=MAX_WORLD_RULES_CHARS_CLOUD)
    if wr:
        blocks.append("## WORLD RULES\n" + wr)
    canon_laws = mem.query_canon_laws(active_entities, limit=12)
    if canon_laws:
        blocks.append("## IMMUTABLE CANON LAWS\n" + "\n".join(canon_laws))
    epistemic = mem.get_epistemic_view_text(active_entities)
    if epistemic:
        blocks.append("## OBSERVER EPISTEMIC PERSONA MATRIX\n" + epistemic)
    ladder = mem.get_power_ladder_text(active_entities=active_entities, max_chars=MAX_POWER_LADDER_CHARS_CLOUD)
    if ladder:
        blocks.append("## POWER LADDER\n" + ladder)
    ents = mem.find_matching_entities(active_entities)
    if ents:
        lines = [
            f"- {e.name} (aka {','.join(e.aliases)} | status={e.status} | tier={e.power_tier} | loc={e.location} | effects={e.active_status_effects} | knows={e.known_secrets[:8]} | items={e.inventory_or_abilities[:12]})"
            for e in ents[:20]
        ]
        blocks.append("## ACTIVE ENTITIES\n" + "\n".join(lines))
    idx = mem._load_entity_index()
    alias_map = mem._build_alias_map(idx)
    g = mem.graph.query_subgraph(active_entities, max_edges=35, hops=2, alias_map=alias_map)
    if g:
        blocks.append("## GRAPHRAG\n" + "\n".join(g))
    blocks.append("## TIMELINE\n" + mem.get_recent_timeline_text(limit=15))
    blocks.append("## RECENT SUMMARIES\n" + mem.get_recent_chapter_summaries(chapter_num - 1, count=6))
    return "\n\n".join(blocks)


def audit_continuity(
    llm: LLMClient,
    mem: MemoryStore,
    plan: dict,
    chapter_num: int,
    draft: str,
    provider: str,
) -> dict:
    """Post-Humanizer Audit against full Power Ladder, Realm Isolation, POV Lock, Timeline, and Secrets."""
    canon = _compact_audit_canon(mem, plan.get("active_entities", []), chapter_num)
    pov = plan.get("pov_character", "Protagonist")
    prompt = f"""Audit this FINAL chapter draft against Reference Canon. Check all 5 rules:
1. Power-Scaling & Item Math: wrong tier, lower-tier opponent overpowering higher-tier without justification, lost/consumed item used, dead character alive.
2. Realm Isolation & Location: character appearing in another realm/planet without a recorded transfer/portal.
3. Timeline Impossibility (ConStory-Bench): wrong day/age/order or forgotten previous injury.
4. Perspective-Bounded Secrets (ReverieMem): a character knowing a secret NOT in their Known Secrets list.
5. POV Lock: breaking {pov}'s perspective to read another character's private thoughts.

REFERENCE CANON:
{canon}

FINAL DRAFT ({len(draft.split())} words):
{draft[:22000]}

Return strict JSON:
{{
  "passed": true,
  "issues": ["concrete contradiction only, or empty list"]
}}"""
    return llm.chat_json(
        messages=[
            {"role": "system", "content": "You are a strict Continuity Auditor. Flag only real canon, realm, tier, timeline, secret, or POV errors."},
            {"role": "user", "content": prompt},
        ],
        provider=provider,
        temperature=0.1,
        max_tokens=1000,
    )


def repair_canon_issues(
    llm: LLMClient,
    mem: MemoryStore,
    plan: dict,
    chapter_num: int,
    draft: str,
    issues: list[str],
    provider: str,
) -> str:
    """Surgically fix flagged canon/POV issues without discarding good prose."""
    canon = _compact_audit_canon(mem, plan.get("active_entities", []), chapter_num)
    prompt = f"""Fix ONLY these canon/continuity issues in the draft below, preserving the author's voice and non-problematic prose verbatim:
Return the COMPLETE fixed chapter from first paragraph to last (every unchanged paragraph included as-is) - never a summary, excerpt, or partial rewrite.
ISSUES TO FIX:
{chr(10).join('- ' + i for i in issues)}

REFERENCE CANON:
{canon[:8000]}

DRAFT:
{draft}"""
    if provider in ("ollama", "llama"):
        budget = min(6144, max(2400, int(len(draft.split()) * 2.0)))
    else:
        budget = max(8192, len(draft.split()) * 3) + 4000  # reserve thinking room for cloud reasoning models
    repaired = _chat_with_truncation_retry(
        llm,
        messages=[
            {"role": "system", "content": ANTI_SLOP_SYSTEM_RULES},
            {"role": "user", "content": prompt},
        ],
        provider=provider,
        temperature=0.3,
        # the model must echo the WHOLE chapter back with fixes - size the budget
        # to the draft (thinking would consume it and truncate the chapter)
        max_tokens=budget,
        enable_thinking=False,
        extra_params=_local_sampler_params(provider, llm=llm, mem=mem),
    )
    # guard: a "repair" that discards >20% of the prose is worse than the flagged
    # issue - keep the draft (the issue stays visible in the [5/7] log for audit)
    if len(repaired.split()) < REWRITE_MIN_WORD_RATIO * len(draft.split()):
        print(
            f"      [Repair Guard] repair returned {len(repaired.split())}w vs draft "
            f"{len(draft.split())}w -> keeping original draft"
        )
        return draft
    return repaired


def extract_and_commit_state(
    llm: LLMClient,
    mem: MemoryStore,
    chapter_num: int,
    final_text: str,
    provider: str,
) -> None:
    """Extract canon changes and commit to all 5 memory tiers + event-driven Situation status."""
    active_sit = mem.load_active_situation()
    exit_conds = "; ".join(active_sit.get("exit_conditions", [])) if active_sit else "(none)"
    prompt = f"""Extract all canon updates from Chapter {chapter_num} as strict JSON:
{{
  "summary": "3-5 sentence plot & character summary",
  "world_line_id": "prime",
  "mc_loop_index": 0,
  "situation_status": "CONTINUE|ESCALATE_MUTATE|HIJACKED_BY_THREAD|RESOLVED",
  "situation_status_reason": "brief reason based on exit_conditions: {exit_conds}",
  "entities": [
    {{
      "name": "Canonical Name",
      "aliases": ["Title / Alias if used"],
      "category": "character|realm|faction|artifact",
      "status": "active|dead|sealed|unknown",
      "power_tier": "current tier",
      "power_rank_index": 0,
      "location": "current location",
      "description": "updated 1-2 sentence description",
      "voice_style": "distinct speech style if observed",
      "active_status_effects": ["new injury, seal, or buff"],
      "clear_effects": ["healed injury or broken seal"],
      "known_secrets": ["new secret learned ONLY by this character"],
      "relationship_stances": {{"Other Character": "current trust/tension/debt stance if shifted"}},
      "inventory_or_abilities": ["new or key ability/item"],
      "items_removed": ["consumed, broken, or given away item"],
      "notes": ["key change in Chapter {chapter_num}"]
    }}
  ],
  "relations": [
    {{"source": "A", "relation": "allied_with|enemy_of|located_in|possesses|betrayed|entered|realm_transfer", "target": "B", "detail": "brief"}}
  ],
  "timeline_events": [
    {{"chapter": {chapter_num}, "world_line_id": "prime", "mc_loop_index": 0, "in_world_time": "Day/Year/Era", "realm": "Realm", "event": "key chronological event"}}
  ],
  "open_threads": [
    {{"chapter": {chapter_num}, "thread": "new unresolved hook or resolved update", "status": "open|resolved", "tier": "major_mystery|tactical"}}
  ],
  "power_ladder_updates": [
    {{"system": "Realm/System name", "ranks": ["Rank A", "Rank B"], "rules": ["physics rule"]}}
  ],
  "world_rules_additions": ["new hard cosmic/realm/power rule if revealed"],
  "canon_laws": [
    {{"category": "oath|power_law|identity_reveal|timeline_rule|world_law", "entities": ["A"], "rule_text": "exact immutable rule or oath"}}
  ],
  "epistemic_links": [
    {{"observer": "Character A", "persona": "Masked Persona", "believed_identity": "who A thinks they are", "confidence": 1.0}}
  ],
  "state_patches": [
    {{"op": "ADD|SUPERSEDE|REVOKE|BRANCH", "entity": "Name", "field": "status|location|power_tier|inventory_or_abilities|active_status_effects|soul_bound_traits|known_secrets", "value": "val", "replaces_value": "", "scope": "branch_local|soul_bound"}}
  ]
}}

CHAPTER {chapter_num}:
{final_text[:20000]}"""

    data = llm.chat_json(
        messages=[
            {"role": "system", "content": "Extract structured canon updates. Return valid JSON only."},
            {"role": "user", "content": prompt},
        ],
        provider=provider,
        temperature=0.1,
        max_tokens=2800,
    )

    if data.get("summary"):
        mem.save_chapter_summary(chapter_num, data["summary"])

    for ent in data.get("entities", []) or []:
        if not isinstance(ent, dict):
            continue
        ent_name = str(ent.get("name") or "").strip()
        if not ent_name:
            continue
        mem.upsert_entity(
            EntityState(
                name=ent_name,
                aliases=_lst(ent.get("aliases")),
                category=str(ent.get("category") or "character"),
                status=str(ent.get("status") or "active"),
                power_tier=str(ent.get("power_tier") or ""),
                power_rank_index=_int(ent.get("power_rank_index"), 0),
                location=str(ent.get("location") or ""),
                description=str(ent.get("description") or ""),
                voice_style=str(ent.get("voice_style") or ""),
                active_status_effects=_lst(ent.get("active_status_effects")),
                known_secrets=_lst(ent.get("known_secrets")),
                core_secrets=_lst(ent.get("core_secrets")),
                relationship_stances=ent.get("relationship_stances") if isinstance(ent.get("relationship_stances"), dict) else {},
                inventory_or_abilities=_lst(ent.get("inventory_or_abilities")),
                notes=_lst(ent.get("notes")),
                last_updated_chapter=chapter_num,
            ),
            items_removed=_lst(ent.get("items_removed")),
            clear_effects=_lst(ent.get("clear_effects")),
        )

    eff_wl = str(
        data.get("world_line_id")
        or (active_sit.get("world_line_id") if active_sit else None)
        or "prime"
    ).strip() or "prime"
    canon_name_map = mem._build_canonical_name_map()
    for rel in data.get("relations", []) or []:
        if not isinstance(rel, dict) or not rel.get("source") or not rel.get("target") or not rel.get("relation"):
            continue
        mem.graph.add_relation(
            source=str(rel["source"]),
            relation=str(rel["relation"]),
            target=str(rel["target"]),
            chapter=chapter_num,
            detail=str(rel.get("detail") or ""),
            world_line_id=eff_wl,
            alias_map=canon_name_map,
        )
    mem.graph.save()

    eff_loop = _int(data.get("mc_loop_index"), 0)
    raw_tl = data.get("timeline_events")
    if raw_tl:
        tl_items = [raw_tl] if isinstance(raw_tl, (dict, str)) else (list(raw_tl) if isinstance(raw_tl, list) else [])
        norm_events: list[dict] = []
        for ev in tl_items:
            if isinstance(ev, str) and ev.strip():
                ev = {"event": ev.strip()}
            if not isinstance(ev, dict) or not str(ev.get("event") or "").strip():
                continue
            ev = dict(ev)
            ev.setdefault("chapter", chapter_num)
            if not ev.get("world_line_id"):
                ev["world_line_id"] = eff_wl
            if ev.get("mc_loop_index") is None:
                ev["mc_loop_index"] = eff_loop
            norm_events.append(ev)
        if norm_events:
            mem.add_timeline_events(norm_events)

    if data.get("open_threads"):
        mem.add_open_threads(data["open_threads"])

    for law in data.get("canon_laws", []):
        if isinstance(law, dict) and law.get("rule_text"):
            mem.add_canon_law(
                category=str(law.get("category") or "world_law"),
                entities=_lst(law.get("entities")),
                rule_text=str(law["rule_text"]),
                source_chapter=chapter_num,
            )

    for ep in data.get("epistemic_links", []):
        if isinstance(ep, dict) and ep.get("observer") and ep.get("persona"):
            mem.record_epistemic_link(
                observer=str(ep["observer"]),
                persona=str(ep["persona"]),
                believed_identity=str(ep.get("believed_identity") or "unknown"),
                confidence=_num(ep.get("confidence"), 1.0),
                chapter=chapter_num,
            )

    raw_ops = [op for op in data.get("state_patches", []) if isinstance(op, dict)]
    if raw_ops:
        valid_ops: list[StatePatchOp] = []
        for op in raw_ops:
            try:
                valid_ops.append(StatePatchOp(**op))
            except Exception:
                pass
        if valid_ops:
            tl_first = (data.get("timeline_events") or [{}])[0] if isinstance(data.get("timeline_events"), list) and data.get("timeline_events") else {}
            patch_wl = str(data.get("world_line_id") or (tl_first.get("world_line_id") if isinstance(tl_first, dict) else None) or eff_wl or "prime")
            patch_loop = _int(data.get("mc_loop_index") if data.get("mc_loop_index") is not None else (tl_first.get("mc_loop_index") if isinstance(tl_first, dict) else 0), 0)
            violations = mem.validate_and_apply_state_patch(
                ChapterStatePatch(
                    chapter=chapter_num,
                    world_line_id=patch_wl,
                    mc_loop_index=patch_loop,
                    ops=valid_ops,
                )
            )
            if violations:
                print(f"      [Invariant Guard] Blocked invalid state transitions: {violations}")

    if chapter_num % 20 == 0:
        gc_stats = mem.consolidate_arc_memory(chapter_num)
        if any(gc_stats.values()):
            print(f"      [Arc GC] {gc_stats}")

    for lad in data.get("power_ladder_updates", []) or []:
        if not isinstance(lad, dict):
            continue
        mem.update_power_ladder(
            str(lad.get("system") or "Multiverse Core"),
            _lst(lad.get("ranks")),
            _lst(lad.get("rules")),
        )

    raw_rules = data.get("world_rules_additions")
    rules = [raw_rules] if isinstance(raw_rules, str) else list(raw_rules or [])
    if rules:
        mem.add_world_rules([str(r) for r in rules if r])

    # Phase 4: Event-driven Situation status + off-screen thread age tracking
    sit_status = str(data.get("situation_status") or "CONTINUE").strip().upper()
    if sit_status not in ("CONTINUE", "ESCALATE_MUTATE", "HIJACKED_BY_THREAD", "RESOLVED"):
        sit_status = "CONTINUE"
    if active_sit:
        mem.update_situation_status(sit_status, chapter_num, str(data.get("situation_status_reason") or ""))

    active_names_low = {str(ent.get("name") or "").lower() for ent in data.get("entities", []) if isinstance(ent, dict)}
    threads = mem.load_story_threads()
    for t in threads:
        lead = str(t.get("lead_entity_id") or "").lower()
        if lead and any(lead in n or n in lead for n in active_names_low):
            t["chapters_since_onscreen"] = 0
        else:
            t["chapters_since_onscreen"] = int(t.get("chapters_since_onscreen", 0) or 0) + 1
    mem.save_story_threads(threads)

    # Compact an Arc Summary every ARC_SIZE chapters (or on major situation resolution >= 15 chs)
    arc_ended = (chapter_num % ARC_SIZE == 0)
    if not arc_ended and active_sit and sit_status == "RESOLVED":
        if chapter_num - int(active_sit.get("start_chapter", chapter_num)) >= 15:
            arc_ended = True
    if arc_ended:
        arc_idx = (chapter_num - 1) // ARC_SIZE + 1
        arc_start = max(1, chapter_num - ARC_SIZE + 1)
        arc_span = chapter_num - arc_start + 1
        arc_text = mem.get_recent_chapter_summaries(chapter_num, count=arc_span)
        arc_sum = llm.chat(
            messages=[
                {"role": "system", "content": f"Summarize Chapters {arc_start}-{chapter_num} into a cohesive Arc Summary."},
                {"role": "user", "content": arc_text[:24000]},
            ],
            provider=provider,
            temperature=0.2,
            max_tokens=1600,
        )
        (ARC_SUMMARIES_DIR / f"arc_{arc_idx:03d}.md").write_text(
            f"# Arc {arc_idx} (Chapters {arc_start}-{chapter_num})\n\n{arc_sum.strip()}\n",
            encoding="utf-8",
        )

        # Every 400 chapters, compact 10 arcs into a Volume/Epoch Summary
        if chapter_num % VOLUME_SIZE == 0:
            vol_idx = chapter_num // VOLUME_SIZE
            arcs_per_vol = max(1, VOLUME_SIZE // ARC_SIZE)
            arc_start_idx = (vol_idx - 1) * arcs_per_vol + 1
            vol_chunks = []
            for ai in range(arc_start_idx, vol_idx * arcs_per_vol + 1):
                ap = ARC_SUMMARIES_DIR / f"arc_{ai:03d}.md"
                if ap.exists():
                    vol_chunks.append(ap.read_text(encoding="utf-8").strip())
            if vol_chunks:
                vol_sum = llm.chat(
                    messages=[
                        {"role": "system", "content": f"Synthesize Volume {vol_idx} (Chapters {chapter_num - VOLUME_SIZE + 1}-{chapter_num}) into an Epoch Summary."},
                        {"role": "user", "content": "\n\n".join(vol_chunks)[:24000]},
                    ],
                    provider=provider,
                    temperature=0.2,
                    max_tokens=1800,
                )
                (VOLUME_SUMMARIES_DIR / f"vol_{vol_idx:03d}.md").write_text(
                    f"# Volume {vol_idx} (Chapters {chapter_num - VOLUME_SIZE + 1}-{chapter_num})\n\n{vol_sum.strip()}\n",
                    encoding="utf-8",
                )

        # Every 2000 chapters, compact 5 volumes into an Epoch / Saga Summary
        if chapter_num % EPOCH_SIZE == 0:
            ep_idx = chapter_num // EPOCH_SIZE
            vols_per_ep = max(1, EPOCH_SIZE // VOLUME_SIZE)
            vol_start_idx = (ep_idx - 1) * vols_per_ep + 1
            ep_chunks = []
            for vi in range(vol_start_idx, ep_idx * vols_per_ep + 1):
                vp = VOLUME_SUMMARIES_DIR / f"vol_{vi:03d}.md"
                if vp.exists():
                    ep_chunks.append(vp.read_text(encoding="utf-8").strip())
            if ep_chunks:
                ep_sum = llm.chat(
                    messages=[
                        {"role": "system", "content": f"Synthesize Epoch {ep_idx} (Chapters {chapter_num - EPOCH_SIZE + 1}-{chapter_num}) into a permanent Saga Summary."},
                        {"role": "user", "content": "\n\n".join(ep_chunks)[:24000]},
                    ],
                    provider=provider,
                    temperature=0.2,
                    max_tokens=2000,
                )
                (EPOCH_SUMMARIES_DIR / f"epoch_{ep_idx:03d}.md").write_text(
                    f"# Epoch {ep_idx} (Chapters {chapter_num - EPOCH_SIZE + 1}-{chapter_num})\n\n{ep_sum.strip()}\n",
                    encoding="utf-8",
                )

        # Refresh act_spine.md from [all Epochs] + [Volumes in current Epoch] + [last 4 Arcs]
        ep_files = sorted(EPOCH_SUMMARIES_DIR.glob("epoch_*.md"))
        vol_files = sorted(VOLUME_SUMMARIES_DIR.glob("vol_*.md"))
        vols_per_ep = max(1, EPOCH_SIZE // VOLUME_SIZE)
        cur_ep_vol_start = len(ep_files) * vols_per_ep
        cur_vols = vol_files[cur_ep_vol_start:] if cur_ep_vol_start < len(vol_files) else vol_files[-vols_per_ep:]
        arc_files = sorted(ARC_SUMMARIES_DIR.glob("arc_*.md"))
        spine_parts = [p.read_text(encoding="utf-8") for p in ep_files]
        spine_parts.extend(p.read_text(encoding="utf-8") for p in cur_vols)
        if arc_files:
            spine_parts.extend(p.read_text(encoding="utf-8") for p in arc_files[-4:])
        spine_src = "\n\n".join(spine_parts)
        spine = llm.chat(
            messages=[
                {"role": "system", "content": "Update the Macro Act Spine from these Epochs, Volumes, and recent Arcs (keep past epochs concise and preserve multiverse stakes)."},
                {"role": "user", "content": spine_src[-24000:]},
            ],
            provider=provider,
            temperature=0.2,
            max_tokens=2000,
        )
        ACT_SPINE_PATH.write_text(spine.strip() + "\n", encoding="utf-8")


_MATURE_SIGNAL_RE = re.compile(
    r"\b(?:nsfw|explicit|erotic|lust|erosire|seduce|intimacy|intimate|uncensored|bedding|concubine|harem|"
    r"gore|gory|torture|mutilate|decapitate|dismember|slaughter|massacre|brutal|visceral|bloodbath|execute|vomit|puke)\b",
    re.IGNORECASE,
)


def _needs_uncensored_writer(plan: dict, direction: str) -> bool:
    """Route mature/NSFW progression chapters cleanly to the local uncensored model."""
    if bool(plan.get("mature_scene")):
        return True
    haystack = f"{direction}\n" + "\n".join(_lst(plan.get("beats"))) + "\n" + " ".join(_lst(plan.get("active_entities")))
    return bool(_MATURE_SIGNAL_RE.search(haystack))


def generate_next_chapter(
    direction: str = "",
    word_target: int = 1800,
    planner_provider: str = "nvidia",
    writer_provider: str = "groq",
    nsfw_provider: str = "llama",
    skip_humanize: bool = False,
    force_humanize: bool = False,
    best_of: int = 1,
    maxwell_only: bool = False,
) -> Path:
    """Run the upgraded multi-agent pipeline for the next chapter."""
    ensure_dirs()
    mem = MemoryStore()
    chapter_num = mem.latest_chapter_number() + 1
    if chapter_num > 1:
        rb = mem.rollback_to_chapter(chapter_num - 1)
        if any(rb.values()):
            print(f"      [Rollback Hygiene] pruned stale state > Ch {chapter_num - 1}: { {k: v for k, v in rb.items() if v} }")
    llm = LLMClient()
    try:
        return _run_chapter_pipeline(
            llm=llm,
            mem=mem,
            chapter_num=chapter_num,
            direction=direction,
            word_target=word_target,
            planner_provider=planner_provider,
            writer_provider=writer_provider,
            nsfw_provider=nsfw_provider,
            skip_humanize=skip_humanize,
            force_humanize=force_humanize,
            best_of=best_of,
            maxwell_only=maxwell_only,
        )
    finally:
        llm.close()


def _run_chapter_pipeline(
    llm: LLMClient,
    mem: MemoryStore,
    chapter_num: int,
    direction: str,
    word_target: int,
    planner_provider: str,
    writer_provider: str,
    nsfw_provider: str,
    skip_humanize: bool,
    force_humanize: bool,
    best_of: int,
    maxwell_only: bool,
) -> Path:
    print(f"[1/7] Event-driven Situation Brief & Chapter {chapter_num} planning ({planner_provider})...")
    situation = plan_next_situation(llm, mem, chapter_num, direction, provider=planner_provider)
    if chapter_num > 226 and chapter_num % 6 == 0:
        print(f"      [World Tick] Simulating off-screen MCU threads at Chapter {chapter_num}...")
        hot_threads = simulate_world_tick(llm, mem, chapter_num, provider=planner_provider)
    else:
        hot_threads = mem.get_high_momentum_threads(min_momentum=8)

    plan = architect_beats(
        llm,
        mem,
        chapter_num,
        direction,
        provider=planner_provider,
        situation=situation,
        hot_threads=hot_threads,
        maxwell_only=maxwell_only,
    )

    ch_type = str(plan.get("chapter_type") or "MAXWELL_MAIN")
    mem.save_chapter_type(chapter_num, ch_type, str(plan.get("chapter_title") or f"Chapter {chapter_num}"))

    active = _lst(plan.get("active_entities"))
    bm25_query = f"{direction} {' '.join(_lst(plan.get('beats')))} {' '.join(active)}"
    if plan.get("pacing_mode") == "decompression":
        bm25_query = f"dialogue quiet character aftermath {bm25_query}"
    needs_uncensored = _needs_uncensored_writer(plan, direction)
    effective_writer = nsfw_provider if (nsfw_provider != "none" and needs_uncensored) else writer_provider
    # Phase 3 POV Voice Routing: keep Maxwell's 1st-person 4B LoRA out of ENSEMBLE_POV chapters
    if ch_type == "ENSEMBLE_POV" and effective_writer in ("ollama", "llama") and not needs_uncensored and planner_provider not in ("ollama", "llama"):
        effective_writer = planner_provider
        print(f"      [POV Route] ENSEMBLE_POV ({plan.get('pov_character')}) -> routing away from Maxwell 4B LoRA to {effective_writer}")
    is_local_writer = effective_writer in ("ollama", "llama")
    if needs_uncensored and effective_writer != writer_provider:
        print(f"      [Uncensored Route] Mature canon progression detected -> routing drafting/polishing to {effective_writer}")

    print(f"[2/7] Character Voice Simulation ({planner_provider}) + Context Assembly...")
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        ctx_fut = pool.submit(
            mem.assemble_context,
            chapter_num,
            active_entities=active,
            bm25_query=bm25_query,
            compact_for_local=is_local_writer,
        )
        sim_fut = pool.submit(simulate_character_voices, llm, mem, plan, provider=planner_provider)
        context = ctx_fut.result()
        char_sim = sim_fut.result()

    prev_raw_for_guard = mem.get_recent_chapters_raw(chapter_num - 1, count=1, max_chars=24000)
    print(f"[3/7] Writer drafting Chapter {chapter_num} (best_of={best_of}, {effective_writer})...")
    candidates = [
        draft_chapter(
            llm,
            mem,
            context,
            plan,
            word_target=word_target,
            provider=effective_writer,
            char_sim=char_sim,
            prev_raw_text=prev_raw_for_guard,
        )
        for _ in range(max(1, best_of))
    ]
    draft = _scrub_artifacts(select_best_candidate(llm, candidates, plan, provider=planner_provider))
    raw_word_count = len(draft.split())
    (DRAFTS_DIR / f"ch_{chapter_num:04d}_raw.md").write_text(draft, encoding="utf-8")

    pov_char = str(plan.get("pov_character") or "Maxwell")
    multi_char = len([e for e in mem.find_matching_entities(active) if e.category == "character"]) >= 2
    metrics_before = analyze_prose_metrics(draft)
    lint_before = lint_present_tense_and_voice(
        draft,
        pov_character=pov_char,
        baseline=mem.get_exemplar_baseline(),
        chapter_type=ch_type,
    )
    severe_slop = len(metrics_before["phrase_hits"]) >= 2 or sum(metrics_before["regex_hits"].values()) >= 3
    severe_dialogue_drop = multi_char and float(lint_before.get("dialogue_ratio", 1.0)) < 0.10
    needs_repair = (
        (not lint_before["passed"])
        or lint_before["past_tense_slips"] > 3
        or (ch_type == "MAXWELL_MAIN" and lint_before["pov_3rd_slips"] > 0)
        or severe_slop
        or severe_dialogue_drop
    )
    did_humanize = False

    if skip_humanize:
        print("[4/7] Skipping humanizer pass (--skip-humanize).")
    elif is_local_writer and not force_humanize and not needs_repair:
        print(
            f"[4/7] Voice & Tense Linter PASSED (past_slips={lint_before['past_tense_slips']}, "
            f"pov_slips={lint_before['pov_3rd_slips']}, slop={len(metrics_before['phrase_hits'])}, "
            f"dialogue={lint_before['dialogue_ratio']}, burstiness={metrics_before['sentence_burstiness']}) — preserving local 4B voice."
        )
    else:
        print(
            f"[4/7] Lint/Humanizer repair (words={metrics_before['word_count']}, "
            f"past_slips={lint_before['past_tense_slips']}, pov_slips={lint_before['pov_3rd_slips']}, "
            f"slop={len(metrics_before['phrase_hits'])}, regex={metrics_before['regex_hits']}, "
            f"dialogue={lint_before['dialogue_ratio']}, burstiness={metrics_before['sentence_burstiness']}) ({effective_writer})..."
        )
        draft, _ = humanize_prose(
            llm,
            mem,
            draft,
            provider=effective_writer,
            lint_info=lint_before,
            pov_character=pov_char,
            chapter_type=ch_type,
            require_dialogue=multi_char,
        )
        draft = _scrub_artifacts(draft)
        did_humanize = True

    print(f"[5/7] Post-Humanize Continuity, Power-Ladder, Realm & POV Auditor ({planner_provider})...")
    audit = audit_continuity(llm, mem, plan, chapter_num, draft, provider=planner_provider)
    audit_issues = _lst(audit.get("issues"))
    did_canon_repair = False
    if not audit.get("passed", True) and audit_issues:
        print(f"      Contradictions found: {audit_issues} -> surgical canon repair...")
        repaired_candidate = repair_canon_issues(
            llm, mem, plan, chapter_num, draft, audit_issues, provider=effective_writer
        )
        # Cumulative shrinkage guard: never allow chained humanize+repair to shrink below 78% of raw draft
        if len(repaired_candidate.split()) >= int(raw_word_count * CUMULATIVE_MIN_WORD_RATIO):
            draft = _scrub_artifacts(repaired_candidate)
            did_canon_repair = True
        else:
            print(
                f"      [Cumulative Floor] repair dropped total to {len(repaired_candidate.split())}w "
                f"vs raw {raw_word_count}w -> keeping pre-repair draft"
            )

    # Post-repair tense/POV lint enforcement: only needed if [5/7] modified the draft (or [4/7] didn't run)
    if (not skip_humanize) and (did_canon_repair or not did_humanize):
        lint_post_repair = lint_present_tense_and_voice(
            draft,
            pov_character=pov_char,
            baseline=mem.get_exemplar_baseline(),
            chapter_type=ch_type,
        )
        if (
            not lint_post_repair["passed"]
            or lint_post_repair["past_tense_slips"] > 3
            or (ch_type == "MAXWELL_MAIN" and lint_post_repair["pov_3rd_slips"] > 0)
        ):
            print(
                f"      [Post-Repair Lint] past_slips={lint_post_repair['past_tense_slips']}, "
                f"pov_slips={lint_post_repair['pov_3rd_slips']} -> enforcing present-tense/POV repair ({effective_writer})..."
            )
            tense_fixed, _ = humanize_prose(
                llm,
                mem,
                draft,
                provider=effective_writer,
                lint_info=lint_post_repair,
                pov_character=pov_char,
                chapter_type=ch_type,
                require_dialogue=False,
            )
            if len(tense_fixed.split()) >= int(raw_word_count * CUMULATIVE_MIN_WORD_RATIO):
                lint_after_fix = lint_present_tense_and_voice(
                    tense_fixed,
                    pov_character=pov_char,
                    baseline=mem.get_exemplar_baseline(),
                    chapter_type=ch_type,
                )
                if (
                    lint_after_fix["past_tense_slips"] <= lint_post_repair["past_tense_slips"]
                    and lint_after_fix["pov_3rd_slips"] <= lint_post_repair["pov_3rd_slips"]
                ):
                    draft = _scrub_artifacts(tense_fixed)

    metrics_final = analyze_prose_metrics(draft)
    lint_final = lint_present_tense_and_voice(
        draft,
        pov_character=plan.get("pov_character", "Maxwell"),
        baseline=mem.get_exemplar_baseline(),
        chapter_type=ch_type,
    )
    recent_texts = [draft]
    for prev_c in range(max(1, chapter_num - 4), chapter_num):
        p = CHAPTERS_DIR / f"ch_{prev_c:04d}.md"
        if p.exists():
            recent_texts.append(p.read_text(encoding="utf-8", errors="ignore"))
    vendi_win = compute_vendi_score(recent_texts)
    print(
        f"[6/7] Saving final chapter ({metrics_final['word_count']} words, "
        f"burstiness={metrics_final['sentence_burstiness']}, "
        f"dialogue_ratio={lint_final['dialogue_ratio']}, past_slips={lint_final['past_tense_slips']}, "
        f"style_dist={lint_final['style_distance']}, vendi={vendi_win})..."
    )
    title = plan.get("chapter_title", f"Chapter {chapter_num}")
    out_path = CHAPTERS_DIR / f"ch_{chapter_num:04d}.md"
    out_path.write_text(f"# {title}\n\n{draft.strip()}\n", encoding="utf-8")

    print(f"[7/7] Extracting Lorebook, Aliases, Power Ladder, GraphRAG & N-gram history ({planner_provider})...")
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        ext_fut = pool.submit(extract_and_commit_state, llm, mem, chapter_num, draft, provider=planner_provider)
        vec_fut = pool.submit(mem.index_chapter_vectors, chapter_num, draft)
        mem.record_chapter_ngrams(chapter_num, draft)
        if plan.get("chapter_pattern") or plan.get("scene_turn") or plan.get("pacing_mode"):
            mem.record_chapter_pattern(
                chapter_num,
                str(plan.get("chapter_pattern") or ""),
                scene_turn=str(plan.get("scene_turn") or ""),
                pacing_mode=str(plan.get("pacing_mode") or ""),
            )
        ext_fut.result()
        vec_fut.result()
    print(f"Saved -> {out_path}")
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate next chapter(s) with 5-tier memory & anti-slop pipeline")
    parser.add_argument("--count", type=int, default=1, help="Number of chapters to generate")
    parser.add_argument("--direction", type=str, default="", help="Optional plot direction for the next chapter")
    parser.add_argument("--words", type=int, default=1800, help="Target word count per chapter")
    parser.add_argument("--best-of", type=int, default=1, help="Candidate drafts to score with Blind Peer Critic (use 2-3 on key chapters)")
    parser.add_argument("--planner", default="nvidia", choices=["nvidia", "groq", "groq_code", "openrouter", "ollama", "llama"])
    parser.add_argument("--writer", default="groq", choices=["nvidia", "groq", "groq_code", "openrouter", "ollama", "llama"])
    parser.add_argument("--nsfw-provider", default="llama", choices=["ollama", "llama", "nvidia", "groq", "openrouter", "none"], help="Model for mature/NSFW/brutal beats so nothing gets blurred")
    parser.add_argument("--unified-local", action="store_true", help="Route all SFW+NSFW drafting to fine-tuned local llama-server (auto-preserves 4B voice)")
    parser.add_argument("--skip-humanize", action="store_true")
    parser.add_argument("--force-humanize", action="store_true", help="Force humanizer rewrite even on local fine-tuned writer")
    parser.add_argument("--maxwell-only", action="store_true", help="Force MAXWELL_MAIN 1st-person present POV (disable ENSEMBLE_POV interludes)")
    parser.add_argument("--rollback-to", type=int, default=None, help="Cleanly delete chapters > N and prune all SQLite/GraphRAG/JSON state > N before running")
    args = parser.parse_args()

    if args.rollback_to is not None:
        ensure_dirs()
        keep_n = max(0, int(args.rollback_to))
        removed_chs = 0
        for p_ch in CHAPTERS_DIR.glob("ch_*.md"):
            m = re.match(r"ch_(\d+)\.md$", p_ch.name)
            if m and int(m.group(1)) > keep_n:
                p_ch.unlink(missing_ok=True)
                removed_chs += 1
        for p_dr in DRAFTS_DIR.glob("ch_*_raw.md"):
            m = re.match(r"ch_(\d+)_raw\.md$", p_dr.name)
            if m and int(m.group(1)) > keep_n:
                p_dr.unlink(missing_ok=True)
        rb_stats = MemoryStore().rollback_to_chapter(keep_n)
        print(f"[Rollback] Kept <= Ch {keep_n} (removed {removed_chs} chapter files; state={ {k: v for k, v in rb_stats.items() if v} })")
        if args.count <= 0:
            return

    writer = "llama" if args.unified_local else args.writer
    nsfw_prov = "llama" if args.unified_local else args.nsfw_provider

    for _ in range(args.count):
        generate_next_chapter(
            direction=args.direction,
            word_target=args.words,
            planner_provider=args.planner,
            writer_provider=writer,
            nsfw_provider=nsfw_prov,
            skip_humanize=args.skip_humanize,
            force_humanize=args.force_humanize,
            best_of=args.best_of,
            maxwell_only=args.maxwell_only,
        )


if __name__ == "__main__":
    main()
