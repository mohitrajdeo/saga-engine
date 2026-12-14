"""Export Master of Time chapters into beat-aligned ShareGPT/ChatML JSONL matching pipeline.py's DOC/Re3 contract."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

from config import (
    ANTI_SLOP_SYSTEM_RULES,
    BEAT_CACHE_DIR,
    CHAPTERS_DIR,
    CHAPTER_SUMMARIES_DIR,
    NOVEL_DIR,
)
from llm_client import LLMClient
from memory import SCENE_TURN_TYPES, MemoryStore

TRAINING_DIR = NOVEL_DIR / "training"
DEFAULT_OUTPUT = TRAINING_DIR / "master_of_time_qlora.jsonl"

SYSTEM_PROMPT = (
    "You are the original author of Master of Time. Write raw, gripping, unfiltered prose "
    "matching the established POV (1st-person present tense 'I' for Maxwell, or specified chapter POV), "
    "sharp dark humor, and natural dialogue. Never use melodramatic AI clichés or censor, soften, "
    "or fade-to-black mature, dark, or cursed relationship progression.\n\n"
    f"{ANTI_SLOP_SYSTEM_RULES}"
)


def _read_chapter(path: Path) -> tuple[str, str]:
    raw = path.read_text(encoding="utf-8", errors="replace").strip()
    lines = raw.splitlines()
    title = path.stem
    body = raw
    if lines and lines[0].startswith("# "):
        title = lines[0][2:].strip()
        body = "\n".join(lines[1:]).strip()
    return title, body


def _fallback_beat_summary(body: str) -> str:
    """Create a compact beat hint from beat prose when no LLM back-translation cache exists."""
    paras = [p.strip() for p in re.split(r"\n\s*\n", body) if p.strip()]
    if not paras:
        return ""
    picks = [paras[0]]
    if len(paras) >= 3:
        picks.append(paras[len(paras) // 2])
    if len(paras) >= 2:
        picks.append(paras[-1])
    joined = " -> ".join(re.sub(r"\s+", " ", p)[:180] for p in picks)
    return joined[:520]


def _chunk_words(body: str, max_words: int) -> list[str]:
    """Split oversized chapters along paragraph boundaries (legacy chapter mode)."""
    words = body.split()
    if len(words) <= max_words:
        return [body]
    paras = [p.strip() for p in re.split(r"\n\s*\n", body) if p.strip()]
    chunks: list[str] = []
    cur: list[str] = []
    cur_wc = 0
    for p in paras:
        pwc = len(p.split())
        if cur and cur_wc + pwc > max_words:
            chunks.append("\n\n".join(cur))
            cur = [p]
            cur_wc = pwc
        else:
            cur.append(p)
            cur_wc += pwc
    if cur:
        chunks.append("\n\n".join(cur))
    return chunks


def _partition_into_beats(
    body: str,
    target_words: int = 550,
    min_words: int = 300,
    max_words: int = 760,
) -> list[str]:
    """Partition a chapter verbatim along paragraph boundaries into ~450-650 word scene beats."""
    paras = [p.strip() for p in re.split(r"\n\s*\n", body) if p.strip()]
    if not paras:
        return [body]
    beats: list[str] = []
    cur: list[str] = []
    cur_wc = 0
    for p in paras:
        pwc = len(p.split())
        if cur and (cur_wc >= target_words or cur_wc + pwc > max_words):
            beats.append("\n\n".join(cur))
            cur = [p]
            cur_wc = pwc
        else:
            cur.append(p)
            cur_wc += pwc
    if cur:
        if beats and cur_wc < min_words:
            merged = f"{beats[-1]}\n\n" + "\n\n".join(cur)
            if len(merged.split()) <= max_words + 180:
                beats[-1] = merged
            else:
                beats.append("\n\n".join(cur))
        else:
            beats.append("\n\n".join(cur))
    return beats


def _get_or_backtranslate_beats(
    ch_num: int,
    title: str,
    beats: list[str],
    sum_text: str,
    llm: LLMClient | None,
    provider: str,
) -> dict[str, Any]:
    """Load cached structured beat outlines, or generate them once via cloud JSON."""
    BEAT_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = BEAT_CACHE_DIR / f"ch_{ch_num:04d}.json"
    if cache_path.exists():
        try:
            cached = json.loads(cache_path.read_text(encoding="utf-8"))
            if isinstance(cached.get("beats"), list) and len(cached["beats"]) == len(beats):
                return cached
        except Exception:
            pass

    if llm is None:
        return {
            "pov_character": "Maxwell",
            "scene_turn": "escalation_rupture",
            "character_subtext": "",
            "beats": [_fallback_beat_summary(b) for b in beats],
        }

    excerpts = "\n\n".join(
        f"[BEAT {i}/{len(beats)} (~{len(b.split())} words)]:\n{b[:1600]}"
        for i, b in enumerate(beats, start=1)
    )
    prompt = f"""Back-translate each numbered beat of '{title}' into a tight, actionable outline note so a drafting model reproduces it accurately without spoilers from later beats.
Chapter Summary hint: {sum_text[:800]}

{excerpts}

Return strict JSON:
{{
  "pov_character": "Maxwell (1st-person present tense) or exact character",
  "scene_turn": "{' | '.join(SCENE_TURN_TYPES)}",
  "character_subtext": "1-2 concise sentences on hidden agendas, secrets, or emotional subtext",
  "beats": ["Beat 1 outline (1-2 sharp sentences, actions + concrete stakes)", "..."]
}}"""
    try:
        res = llm.chat_json(
            messages=[
                {"role": "system", "content": "Extract exact, spoiler-free per-beat scene outlines in JSON. Preserve mature/relationship beats factually."},
                {"role": "user", "content": prompt},
            ],
            provider=provider,
            temperature=0.15,
            max_tokens=1800,
        )
        raw_beats = res.get("beats") or []
        norm_beats = [
            str(raw_beats[i]).strip() if i < len(raw_beats) and str(raw_beats[i]).strip() else _fallback_beat_summary(beats[i])
            for i in range(len(beats))
        ]
        payload = {
            "pov_character": str(res.get("pov_character") or "Maxwell"),
            "scene_turn": str(res.get("scene_turn") or res.get("cliffhanger_type") or "escalation_rupture"),
            "character_subtext": str(res.get("character_subtext") or "").strip(),
            "beats": norm_beats,
        }
        cache_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        return payload
    except Exception as exc:
        print(f"      [Warn] Ch {ch_num} back-translation fallback ({str(exc)[:80]})")
        return {
            "pov_character": "Maxwell",
            "scene_turn": "escalation_rupture",
            "character_subtext": "",
            "beats": [_fallback_beat_summary(b) for b in beats],
        }


def build_dataset(
    output_path: Path,
    mode: str = "beat",
    max_words_per_sample: int = 1900,
    beat_target_words: int = 550,
    max_chapter: int = 226,
    require_summaries: bool = False,
    backtranslate: bool = False,
    backtranslate_provider: str = "nvidia",
    include_all_povs: bool = False,
) -> dict[str, int]:
    """Build ChatML JSONL either in pipeline-aligned 'beat' mode or legacy 'chapter' mode."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    mem = MemoryStore()
    llm = LLMClient() if backtranslate else None
    all_entity_names = mem.list_all_entity_names(limit=250)
    ch_files = sorted(CHAPTERS_DIR.glob("ch_*.md"))
    if not ch_files:
        raise FileNotFoundError(f"No chapter files found in {CHAPTERS_DIR}. Run ingest.py first.")

    rows: list[dict[str, Any]] = []
    prev_tail = ""
    skipped_no_sum = 0
    skipped_non_maxwell = 0
    with_real_sum = 0
    backtranslated_chs = 0

    for ch_path in ch_files:
        m = re.search(r"ch_(\d+)\.md$", ch_path.name)
        if not m:
            continue
        ch_num = int(m.group(1))
        if max_chapter and ch_num > max_chapter:
            continue
        if not include_all_povs and mem.get_chapter_type(ch_num) != "MAXWELL_MAIN":
            skipped_non_maxwell += 1
            continue
        title, body = _read_chapter(ch_path)
        if len(body.split()) < 80:
            continue

        sum_path = CHAPTER_SUMMARIES_DIR / f"ch_{ch_num:04d}.md"
        if sum_path.exists():
            sum_text = sum_path.read_text(encoding="utf-8").strip()
            sum_text = re.sub(r"^#\s+Chapter\s+\d+\s+Summary\s*", "", sum_text).strip()
            with_real_sum += 1
        elif require_summaries:
            skipped_no_sum += 1
            prev_tail = body[-1100:].strip()
            continue
        else:
            sum_text = _fallback_beat_summary(body)

        probe = f"{title}\n{sum_text}\n{body[:1500]}".lower()
        matched_names = [n for n in all_entity_names if n.lower() in probe][:8]
        ent_cards = mem.find_matching_entities(matched_names)
        lore_lines = [
            f"- {e.name} ({e.category}, status={e.status}, tier={e.power_tier or 'n/a'}, effects={e.active_status_effects})"
            for e in ent_cards
        ]
        lore_block = "\n".join(lore_lines) if lore_lines else "(none)"

        if mode == "chapter":
            parts = _chunk_words(body, max_words=max_words_per_sample)
            local_tail = prev_tail
            for part_idx, part_body in enumerate(parts, start=1):
                part_tag = f" (Part {part_idx}/{len(parts)})" if len(parts) > 1 else ""
                user_msg = (
                    f"## CHAPTER {ch_num}: {title}{part_tag}\n"
                    f"## PREVIOUS TEXT ENDING:\n{local_tail[-900:] if local_tail else '(Story Opening)'}\n\n"
                    f"## ACTIVE LOREBOOK:\n{lore_block}\n\n"
                    f"## SCENE BEATS / SUMMARY:\n{sum_text}\n\n"
                    "Write this chapter segment now in the exact voice of Master of Time."
                )
                rows.append(
                    {
                        "chapter": ch_num,
                        "part": part_idx,
                        "messages": [
                            {"role": "system", "content": SYSTEM_PROMPT},
                            {"role": "user", "content": user_msg},
                            {"role": "assistant", "content": part_body},
                        ],
                    }
                )
                local_tail = part_body[-900:].strip()
        else:
            beats = _partition_into_beats(body, target_words=beat_target_words)
            plan = _get_or_backtranslate_beats(
                ch_num=ch_num,
                title=title,
                beats=beats,
                sum_text=sum_text,
                llm=llm,
                provider=backtranslate_provider,
            )
            if (BEAT_CACHE_DIR / f"ch_{ch_num:04d}.json").exists():
                backtranslated_chs += 1
            pov = plan.get("pov_character", "Maxwell")
            scene_turn = plan.get("scene_turn") or plan.get("cliffhanger_type") or "escalation_rupture"
            subtext = plan.get("character_subtext", "")
            sim_block = f"\n## CHARACTER VOICE SIMULATION NOTES\n{subtext}" if subtext else ""

            written_so_far: list[str] = []
            for idx, (beat_prose, beat_outline) in enumerate(zip(beats, plan["beats"]), start=1):
                so_far = "\n\n".join(written_so_far)[-1400:] if written_so_far else (prev_tail[-900:] if prev_tail else "(Story Opening)")
                closing_rule = (
                    f"\nEND RULE: Close this final beat with a {scene_turn} scene turn. No moralizing wrap-up."
                    if idx == len(beats)
                    else ""
                )
                target_wc = max(280, len(beat_prose.split()))
                user_msg = (
                    f"## ACTIVE LOREBOOK SHEETS\n{lore_block}{sim_block}\n\n"
                    f"---\n\n"
                    f"## CHAPTER: {title}\n"
                    f"[CURRENT POV LOCK: {pov} - Maintain exact {'1st-person present tense (I)' if 'maxwell' in str(pov).lower() else '3rd-person limited present tense'} and voice.]\n\n"
                    f"## PROSE WRITTEN SO FAR IN THIS CHAPTER:\n{so_far}\n\n"
                    f"## CURRENT BEAT TO WRITE ({idx}/{len(beats)}, target ~{target_wc} words):\n"
                    f"{beat_outline}{closing_rule}\n\n"
                    "Write ONLY this beat now, picking up seamlessly from the prose above."
                )
                rows.append(
                    {
                        "chapter": ch_num,
                        "part": idx,
                        "beats_total": len(beats),
                        "messages": [
                            {"role": "system", "content": SYSTEM_PROMPT},
                            {"role": "user", "content": user_msg},
                            {"role": "assistant", "content": beat_prose},
                        ],
                    }
                )
                written_so_far.append(beat_prose)

        prev_tail = body[-1100:].strip()

    if llm is not None:
        llm.close()

    with output_path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    return {
        "mode": mode,
        "chapters_seen": len(ch_files),
        "examples_written": len(rows),
        "with_ingested_summaries": with_real_sum,
        "backtranslated_or_cached_chapters": backtranslated_chs,
        "skipped_missing_summary": skipped_no_sum,
        "skipped_non_maxwell": skipped_non_maxwell,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Export Master of Time chapters to beat-aligned QLoRA ChatML JSONL")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--mode", default="beat", choices=["beat", "chapter"], help="Beat mode aligns 1:1 with pipeline.py; chapter mode uses legacy chunks")
    parser.add_argument("--beat-words", type=int, default=550, help="Target word size per verbatim beat in beat mode")
    parser.add_argument("--max-chapter", type=int, default=226, help="Strictly train ONLY on human Ch. 1-226 (never self-consume AI Ch. 227+)")
    parser.add_argument("--max-words", type=int, default=1900, help="Split chapters longer than N words cleanly (chapter mode)")
    parser.add_argument("--require-summaries", action="store_true", help="Only export chapters with ingested summaries")
    parser.add_argument("--backtranslate", action="store_true", help="Generate/cache LLM beat outlines aligned 1:1 to each beat")
    parser.add_argument("--provider", default="nvidia", help="Provider for --backtranslate")
    parser.add_argument("--include-all-povs", action="store_true", help="Include ENSEMBLE_POV and AUX_LORE chapters (default: MAXWELL_MAIN only)")
    args = parser.parse_args()

    stats = build_dataset(
        output_path=args.output,
        mode=args.mode,
        max_words_per_sample=args.max_words,
        beat_target_words=args.beat_words,
        max_chapter=args.max_chapter,
        require_summaries=args.require_summaries,
        backtranslate=args.backtranslate,
        backtranslate_provider=args.provider,
        include_all_povs=args.include_all_povs,
    )
    print(f"Dataset written -> {args.output}")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
