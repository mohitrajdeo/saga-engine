"""Ingest an existing book (.txt, .md, .epub) into Chapters, Lorebook, GraphRAG, and Summaries."""

from __future__ import annotations

import argparse
import html
import re
import zipfile
from pathlib import Path
from xml.etree import ElementTree as ET

from config import (
    ACT_SPINE_PATH,
    ARC_SIZE,
    ARC_SUMMARIES_DIR,
    CHAPTERS_DIR,
    LOREBOOK_DIR,
    STYLE_ANCHOR_PATH,
    VOLUME_SIZE,
    VOLUME_SUMMARIES_DIR,
    WORLD_RULES_PATH,
    ensure_dirs,
)
from llm_client import LLMClient
from memory import EntityState, MemoryStore, classify_chapter_type


def _epub_spine_files(zf: zipfile.ZipFile) -> list[str]:
    """Resolve EPUB reading order via OPF spine, falling back to natural filename sort."""
    all_html = [n for n in zf.namelist() if n.lower().endswith((".xhtml", ".html", ".htm"))]
    try:
        container_xml = ET.fromstring(zf.read("META-INF/container.xml"))
        rootfile = container_xml.find(".//{*}rootfile")
        if rootfile is not None and rootfile.attrib.get("full-path"):
            opf_path = rootfile.attrib["full-path"]
            opf_dir = str(Path(opf_path).parent)
            opf_xml = ET.fromstring(zf.read(opf_path))
            manifest = {
                el.attrib["id"]: el.attrib["href"]
                for el in opf_xml.findall(".//{*}manifest/{*}item")
                if "id" in el.attrib and "href" in el.attrib
            }
            ordered = []
            for itemref in opf_xml.findall(".//{*}spine/{*}itemref"):
                href = manifest.get(itemref.attrib.get("idref", ""))
                if href:
                    full = f"{opf_dir}/{href}" if opf_dir not in ("", ".") else href
                    if full in zf.namelist():
                        ordered.append(full)
            if ordered:
                return ordered
    except Exception:
        pass
    return sorted(all_html, key=lambda s: [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", s)])


def _html_to_clean_lines(raw: str) -> tuple[str, str]:
    """Extract clean heading and body text from an EPUB XHTML document without title duplication."""
    title_match = re.search(r"<h[1-3][^>]*>(.*?)</h[1-3]>", raw, flags=re.S | re.I)
    if not title_match:
        title_match = re.search(r"<title[^>]*>(.*?)</title>", raw, flags=re.S | re.I)
    extracted_title = ""
    if title_match:
        extracted_title = html.unescape(re.sub(r"<[^>]+>", "", title_match.group(1))).strip()

    cleaned = re.sub(r"<head[^>]*>.*?</head>", "", raw, flags=re.S | re.I)
    cleaned = re.sub(r"<(script|style)[^>]*>.*?</\1>", "", cleaned, flags=re.S | re.I)
    cleaned = re.sub(r"<br\s*/?>|</p>|</div>|</h[1-6]>|</li>", "\n", cleaned, flags=re.I)
    cleaned = re.sub(r"<[^>]+>", "", cleaned)
    text = html.unescape(cleaned)
    lines = [re.sub(r"\s+", " ", ln).strip() for ln in text.splitlines()]
    lines = [ln for ln in lines if ln]

    # Strip duplicated leading title or webnovel scrape timestamp metadata ("Published / at ...")
    if lines and extracted_title and lines[0].lower() == extracted_title.lower():
        lines = lines[1:]
    if len(lines) >= 2 and lines[0].lower() == "published" and lines[1].lower().startswith("at "):
        lines = lines[2:]
    if lines and re.match(r"^(?:chapter|ch\.?)\s+\d+$", lines[0], re.I) and lines[0].lower() in extracted_title.lower():
        lines = lines[1:]

    return extracted_title, "\n\n".join(lines).strip()


def read_book_text(book_path: Path) -> str:
    """Load plain text from .txt, .md, or .epub (in true spine order) without external dependencies."""
    suffix = book_path.suffix.lower()
    if suffix in (".txt", ".md"):
        return book_path.read_text(encoding="utf-8", errors="replace")
    if suffix == ".epub":
        chunks: list[str] = []
        with zipfile.ZipFile(book_path, "r") as zf:
            for name in _epub_spine_files(zf):
                raw = zf.read(name).decode("utf-8", errors="replace")
                title, body = _html_to_clean_lines(raw)
                if body:
                    chunks.append(f"{title}\n\n{body}" if title else body)
        return "\n\n".join(chunks)
    raise ValueError(f"Unsupported format {suffix}. Use .txt, .md, or .epub")


def extract_book_chapters(book_path: Path) -> tuple[list[tuple[str, str]], str]:
    """Return ([(title, body), ...], preface_info) using native EPUB spine boundaries when available."""
    if book_path.suffix.lower() == ".epub":
        spine_chapters: list[tuple[str, str]] = []
        preface_chunks: list[str] = []
        with zipfile.ZipFile(book_path, "r") as zf:
            for name in _epub_spine_files(zf):
                raw = zf.read(name).decode("utf-8", errors="replace")
                title, body = _html_to_clean_lines(raw)
                stem = Path(name).stem.lower()
                # Skip tiny covers, copyright stubs, or TOC/info frontmatter without matching words inside chapter titles (e.g. "Discoveries" or "Exchange of Information")
                if len(body) < 180 or re.search(r"(?:^|[_\-\s])(?:cover|toc|nav)(?:$|[_\-\s])", stem):
                    continue
                if "table of contents url:" in body.lower()[:200] or (
                    len(body) < 2500 and re.search(r"(?:^|[_\-\s])(?:information|synopsis)(?:$|[_\-\s])", stem)
                ):
                    preface_chunks.append(f"# {title or stem}\n\n{body}")
                    continue
                clean_title = title or re.sub(r"^\d+_", "", Path(name).stem).replace("_", " ")
                spine_chapters.append((clean_title, body))
        if len(spine_chapters) >= 3:
            return spine_chapters, "\n\n".join(preface_chunks).strip()
    return split_into_chapters(read_book_text(book_path)), ""


def split_into_chapters(text: str) -> list[tuple[str, str]]:
    """Split raw book text into (title, body) tuples."""
    pattern = re.compile(
        r"(?im)^[ \t]*(?:#+\s*)?(?:chapter|ch\.?)\s+(\d+|[ivxlcdm]+)\b([^\n]*)$"
    )
    matches = list(pattern.finditer(text))
    if len(matches) < 3:
        # Fallback: split every ~3500 words if no clear chapter headers
        words = text.split()
        out = []
        for i in range(0, len(words), 3500):
            idx = (i // 3500) + 1
            out.append((f"Chapter {idx}", " ".join(words[i : i + 3500])))
        return out

    chapters: list[tuple[str, str]] = []
    for i, m in enumerate(matches):
        start = m.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        title = m.group(0).strip().lstrip("#").strip()
        body = text[start:end].strip()
        if len(body) > 80:
            chapters.append((title, body))
    return chapters


def extract_style_anchor(chapters: list[tuple[str, str]], max_words: int = 320) -> str:
    """Grab a representative excerpt from the final chapters to lock the author's voice."""
    if not chapters:
        return ""
    sample_body = chapters[-1][1]
    if len(sample_body.split()) < 150 and len(chapters) >= 2:
        sample_body = chapters[-2][1]
    words = sample_body.split()
    mid = max(0, len(words) // 3)
    return " ".join(words[mid : mid + max_words])


def extract_batch_lore(
    llm: LLMClient,
    mem: MemoryStore,
    batch: list[tuple[int, str, str]],
    provider: str,
    fallback_provider: str | None = "ollama",
) -> None:
    """Extract full-chapter summaries, aliases, power ladder, GraphRAG edges, and open threads."""
    # Respect prompt budget (~26K chars) without silently truncating chapter endings
    sub_batches: list[list[tuple[int, str, str]]] = []
    cur: list[tuple[int, str, str]] = []
    cur_len = 0
    for item in batch:
        ch_len = min(len(item[2]), 18000)
        if cur and cur_len + ch_len > 26000:
            sub_batches.append(cur)
            cur = [item]
            cur_len = ch_len
        else:
            cur.append(item)
            cur_len += ch_len
    if cur:
        sub_batches.append(cur)

    for sub in sub_batches:
        try:
            _extract_sub_batch(llm, mem, sub, provider, fallback_provider=None)
        except Exception as exc:
            # First retry 1 chapter at a time on primary provider (halves JSON size so 6K tokens never overflows)
            is_policy = any(tok in str(exc) for tok in ("Content refusal", "HTTP 400", "HTTP 403", "HTTP 451"))
            if len(sub) > 1 and not is_policy:
                print(f"      [Split 1-ch] {provider} batch failed ({str(exc)[:90]}) -> retrying single chapters")
                for single in sub:
                    _extract_sub_batch(llm, mem, [single], provider, fallback_provider=fallback_provider)
                continue
            if not fallback_provider or fallback_provider == provider:
                raise
            print(f"      [Fallback] {provider} -> {fallback_provider} chapter-by-chapter ({str(exc)[:100]})")
            for single in sub:
                _extract_sub_batch(llm, mem, [single], fallback_provider, fallback_provider=None)


def _as_str(val: object) -> str:
    """Coerce LLM JSON values (None, list, int) safely into string fields."""
    if val is None:
        return ""
    if isinstance(val, list):
        return ", ".join(str(x) for x in val if x is not None)
    return str(val)


def _as_list(val: object) -> list[str]:
    """Coerce LLM JSON values safely into list[str]."""
    if val is None:
        return []
    if isinstance(val, list):
        return [str(x) for x in val if x is not None and str(x).strip()]
    s = str(val).strip()
    return [s] if s else []


def _safe_int(val: object, default: int = 0) -> int:
    try:
        return int(float(val))  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return default


def _safe_float(val: object, default: float = 1.0) -> float:
    try:
        return float(val)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return default


def _extract_sub_batch(
    llm: LLMClient,
    mem: MemoryStore,
    batch: list[tuple[int, str, str]],
    provider: str,
    fallback_provider: str | None = "ollama",
) -> None:
    batch_types: dict[int, str] = {}
    for num, title, body in batch:
        ctype = classify_chapter_type(title, body)
        batch_types[num] = ctype
        mem.save_chapter_type(num, ctype, title)

    joined = "\n\n".join(
        f"=== CHAPTER {num} [{batch_types[num]}]: {title} ===\n{body[:18000]}" for num, title, body in batch
    )
    prompt = f"""Analyze these chapters from a long-form multiverse novel and return strict JSON:
{{
  "chapter_summaries": [{{"chapter": 1, "summary": "concise 3-5 sentence plot & character summary"}}],
  "entities": [
    {{
      "name": "Canonical Name",
      "aliases": ["Title / Alternate Name if any"],
      "category": "character|realm|faction|artifact",
      "status": "active|dead|sealed|unknown",
      "power_tier": "cultivation/power level if any",
      "power_rank_index": 0,
      "location": "current realm/place",
      "description": "1-2 sentence role & traits",
      "voice_style": "speech cadence, slang, or personality tone",
      "active_status_effects": ["injury, seal, buff, or condition"],
      "known_secrets": ["secret ONLY this character knows"],
      "inventory_or_abilities": ["key skill or relic gained/held"],
      "items_removed": ["lost or consumed item if any"],
      "notes": ["important event in this batch"]
    }}
  ],
  "relations": [
    {{"source": "Entity A", "relation": "allied_with|enemy_of|located_in|possesses|betrayed|disciple_of|realm_transfer", "target": "Entity B", "chapter": 1, "detail": "brief context"}}
  ],
  "timeline_events": [
    {{"chapter": 1, "in_world_time": "Day/Year/Era if stated", "realm": "Realm name", "event": "key chronological milestone"}}
  ],
  "open_threads": [
    {{"chapter": 1, "thread": "unresolved mystery, promise, or looming threat", "status": "open|resolved"}}
  ],
  "power_ladder_updates": [
    {{"system": "Realm or Power System name", "ranks": ["Lowest Rank", "Next Rank"], "rules": ["tier physics rule"]}}
  ],
  "world_rules_additions": ["hard multiverse/power-system rule revealed here"],
  "canon_laws": [
    {{"category": "oath|power_law|identity_reveal|timeline_rule|world_law", "entities": ["Entity A"], "rule_text": "exact immutable oath or cosmic law"}}
  ],
  "epistemic_links": [
    {{"observer": "Character A", "persona": "Masked Persona", "believed_identity": "who A thinks they are", "confidence": 1.0}}
  ]
}}

CHAPTERS:
{joined}"""

    data = llm.chat_json(
        messages=[
            {
                "role": "system",
                "content": "You are a precise narrative canon & GraphRAG extractor. Return valid JSON only. Record all plot-relevant mature, curse, intimacy, or dark relationship mechanics factually without omitting or euphemizing canon events.",
            },
            {"role": "user", "content": prompt},
        ],
        provider=provider,
        temperature=0.1,
        max_tokens=3800,
        fallback_provider=fallback_provider,
    )

    for item in data.get("chapter_summaries", []):
        if not isinstance(item, dict) or item.get("chapter") is None or not item.get("summary"):
            continue
        ch_i = _safe_int(item.get("chapter"), 0)
        if ch_i > 0:
            mem.save_chapter_summary(ch_i, _as_str(item["summary"]))

    last_ch = batch[-1][0]
    for ent in data.get("entities", []):
        if not isinstance(ent, dict):
            continue
        name = _as_str(ent.get("name")).strip()
        if not name:
            continue
        mem.upsert_entity(
            EntityState(
                name=name,
                aliases=_as_list(ent.get("aliases")),
                category=_as_str(ent.get("category")) or "character",
                status=_as_str(ent.get("status")) or "active",
                power_tier=_as_str(ent.get("power_tier")),
                power_rank_index=_safe_int(ent.get("power_rank_index"), 0),
                location=_as_str(ent.get("location")),
                description=_as_str(ent.get("description")),
                voice_style=_as_str(ent.get("voice_style")),
                active_status_effects=_as_list(ent.get("active_status_effects")),
                known_secrets=_as_list(ent.get("known_secrets")),
                inventory_or_abilities=_as_list(ent.get("inventory_or_abilities")),
                notes=_as_list(ent.get("notes")),
                last_updated_chapter=last_ch,
            ),
            items_removed=_as_list(ent.get("items_removed")),
            clear_effects=_as_list(ent.get("clear_effects")),
        )

    canon_name_map = mem._build_canonical_name_map()
    for rel in data.get("relations", []):
        if not isinstance(rel, dict):
            continue
        src = _as_str(rel.get("source")).strip()
        tgt = _as_str(rel.get("target")).strip()
        rname = _as_str(rel.get("relation")).strip()
        if not src or not tgt or not rname:
            continue
        mem.graph.add_relation(
            source=src,
            relation=rname,
            target=tgt,
            chapter=_safe_int(rel.get("chapter"), last_ch) or last_ch,
            detail=_as_str(rel.get("detail")),
            alias_map=canon_name_map,
        )
    mem.graph.save()

    aux_chs = {num for num, ctype in batch_types.items() if ctype == "AUX_LORE"}
    tl_ev = [
        e for e in data.get("timeline_events", [])
        if isinstance(e, dict) and _safe_int(e.get("chapter"), 0) not in aux_chs
    ]
    if tl_ev:
        mem.add_timeline_events(tl_ev)

    op_th = [t for t in data.get("open_threads", []) if isinstance(t, dict)]
    if op_th:
        mem.add_open_threads(op_th)

    for lad in data.get("power_ladder_updates", []):
        if not isinstance(lad, dict):
            continue
        mem.update_power_ladder(
            _as_str(lad.get("system")) or "Multiverse Core",
            _as_list(lad.get("ranks")),
            _as_list(lad.get("rules")),
        )

    rules = _as_list(data.get("world_rules_additions"))
    if aux_chs:
        aux_title = next((t for n, t, _ in batch if n in aux_chs), "Auxiliary Lore")
        aux_axioms = list(rules)
        for law in data.get("canon_laws", []):
            if isinstance(law, dict) and _as_str(law.get("rule_text")).strip():
                aux_axioms.append(_as_str(law.get("rule_text")).strip())
        if aux_axioms:
            mem.save_cosmology_axiom(sorted(aux_chs)[0], aux_title, aux_axioms)
    if rules:
        mem.add_world_rules(rules)

    for law in data.get("canon_laws", []):
        if isinstance(law, dict) and _as_str(law.get("rule_text")).strip():
            mem.add_canon_law(
                category=_as_str(law.get("category")) or "world_law",
                entities=_as_list(law.get("entities")),
                rule_text=_as_str(law.get("rule_text")).strip(),
                source_chapter=last_ch,
            )

    for ep in data.get("epistemic_links", []):
        if isinstance(ep, dict) and _as_str(ep.get("observer")).strip() and _as_str(ep.get("persona")).strip():
            mem.record_epistemic_link(
                observer=_as_str(ep.get("observer")).strip(),
                persona=_as_str(ep.get("persona")).strip(),
                believed_identity=_as_str(ep.get("believed_identity")) or "unknown",
                confidence=_safe_float(ep.get("confidence"), 1.0),
                chapter=last_ch,
            )


def build_arc_summaries(llm: LLMClient, total_chapters: int, provider: str, arc_size: int = 40) -> None:
    """Build 40-chapter Arc Summaries (arc_001.md, arc_002.md, ...)."""
    mem = MemoryStore()
    for start in range(1, total_chapters + 1, arc_size):
        end = min(start + arc_size - 1, total_chapters)
        arc_idx = (start - 1) // arc_size + 1
        chunk = mem.get_recent_chapter_summaries(end, count=(end - start + 1))
        if not chunk:
            continue
        arc_sum = llm.chat(
            messages=[
                {
                    "role": "system",
                    "content": f"Synthesize Chapters {start}-{end} into a cohesive Arc Summary (major conflicts, power-ups, realm shifts, betrayals, and unresolved threads).",
                },
                {"role": "user", "content": chunk[:24000]},
            ],
            provider=provider,
            temperature=0.2,
            max_tokens=1600,
            enable_thinking=False,
        )
        (ARC_SUMMARIES_DIR / f"arc_{arc_idx:03d}.md").write_text(
            f"# Arc {arc_idx} (Chapters {start}-{end})\n\n{arc_sum.strip()}\n",
            encoding="utf-8",
        )


def build_volume_summaries(
    llm: LLMClient,
    total_chapters: int,
    provider: str,
    volume_size: int = VOLUME_SIZE,
) -> None:
    """Build 400-chapter Volume/Epoch summaries (10 arcs each) so 5,000+ chapters never overflow."""
    arc_files = sorted(ARC_SUMMARIES_DIR.glob("arc_*.md"))
    if not arc_files:
        return
    arcs_per_vol = max(1, volume_size // ARC_SIZE)
    for idx in range(0, len(arc_files), arcs_per_vol):
        chunk_files = arc_files[idx : idx + arcs_per_vol]
        vol_idx = (idx // arcs_per_vol) + 1
        ch_start = idx * ARC_SIZE + 1
        ch_end = min((idx + len(chunk_files)) * ARC_SIZE, total_chapters)
        combined = "\n\n".join(p.read_text(encoding="utf-8").strip() for p in chunk_files)
        vol_sum = llm.chat(
            messages=[
                {
                    "role": "system",
                    "content": f"Synthesize Chapters {ch_start}-{ch_end} into a high-density Volume/Epoch Summary (cosmic realm shifts, power tiers reached, factions fallen/risen, enduring mysteries).",
                },
                {"role": "user", "content": combined[:24000]},
            ],
            provider=provider,
            temperature=0.2,
            max_tokens=1800,
            enable_thinking=False,
        )
        (VOLUME_SUMMARIES_DIR / f"vol_{vol_idx:03d}.md").write_text(
            f"# Volume {vol_idx} (Chapters {ch_start}-{ch_end})\n\n{vol_sum.strip()}\n",
            encoding="utf-8",
        )


def build_macro_spine(llm: LLMClient, total_chapters: int, provider: str) -> None:
    """Synthesize Volume (or Arc) Summaries into a lossless Macro Act Spine."""
    vol_files = sorted(VOLUME_SUMMARIES_DIR.glob("vol_*.md"))
    arc_files = sorted(ARC_SUMMARIES_DIR.glob("arc_*.md"))
    if vol_files:
        source = "\n\n".join(p.read_text(encoding="utf-8") for p in vol_files)
    elif arc_files:
        source = "\n\n".join(p.read_text(encoding="utf-8") for p in arc_files)
    else:
        source = MemoryStore().get_recent_chapter_summaries(total_chapters, count=total_chapters)
    spine = llm.chat(
        messages=[
            {"role": "system", "content": "Condense these Volumes/Arcs into a clear Macro Act Spine (major epochs, turning points, and current multiverse stakes)."},
            {"role": "user", "content": source[-24000:]},
        ],
        provider=provider,
        temperature=0.2,
        max_tokens=2000,
        enable_thinking=False,
    )
    ACT_SPINE_PATH.write_text(spine.strip() + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest original book into 4-tier Lorebook & GraphRAG")
    parser.add_argument("book", type=Path, help="Path to .txt, .md, or .epub book file")
    parser.add_argument("--provider", default="nvidia", choices=["nvidia", "groq", "groq_code", "openrouter", "ollama"])
    parser.add_argument("--fallback", default="ollama", choices=["ollama", "nvidia", "groq", "openrouter", "none"], help="Uncensored fallback on refusal/filter")
    parser.add_argument("--batch-size", type=int, default=3, help="Chapters per extraction call")
    parser.add_argument("--start-ch", type=int, default=1, help="Resume extraction from chapter N")
    parser.add_argument("--split-only", action="store_true", help="Only extract clean chapters, style anchor, and synopsis without calling LLM")
    parser.add_argument("--classify-only", action="store_true", help="Classify already-ingested chapters into MAXWELL_MAIN / ENSEMBLE_POV / AUX_LORE and seed cosmology axioms")
    args = parser.parse_args()

    ensure_dirs()
    mem = MemoryStore()
    if args.classify_only:
        from config import CHAPTER_SUMMARIES_DIR
        counts = {"MAXWELL_MAIN": 0, "ENSEMBLE_POV": 0, "AUX_LORE": 0}
        mem.clear_cosmology_axioms()
        author_meta_re = re.compile(
            r"(?:auxiliary chapter|you can skip|author notes?|enjoy the story|forgive me|vote,|review|coffee|mwuaha|find authorized novels|i don't know about you|usually on there|talk to me directly|don't need to think too much)",
            re.IGNORECASE,
        )
        for ch_path in sorted(CHAPTERS_DIR.glob("ch_*.md")):
            m = re.search(r"ch_(\d+)\.md$", ch_path.name)
            if not m:
                continue
            ch_num = int(m.group(1))
            raw = ch_path.read_text(encoding="utf-8", errors="replace")
            lines = raw.splitlines()
            title = lines[0][2:].strip() if lines and lines[0].startswith("# ") else ch_path.stem
            body = "\n".join(lines[1:]) if lines and lines[0].startswith("# ") else raw
            ctype = classify_chapter_type(title, body)
            mem.save_chapter_type(ch_num, ctype, title)
            counts[ctype] = counts.get(ctype, 0) + 1
            if ctype == "AUX_LORE":
                axioms: list[str] = []
                sum_file = CHAPTER_SUMMARIES_DIR / f"ch_{ch_num:04d}.md"
                if sum_file.exists():
                    sum_txt = re.sub(r"^#\s+Chapter\s+\d+\s+Summary\s*", "", sum_file.read_text(encoding="utf-8"), flags=re.M).strip()
                    if sum_txt:
                        axioms.append(sum_txt)
                for ln in body.splitlines():
                    clean = ln.strip()
                    if len(clean) >= 45 and not author_meta_re.search(clean):
                        axioms.append(clean)
                mem.save_cosmology_axiom(ch_num, title, axioms[:35])
        mem.load_cosmology_matrix()
        mem.load_story_threads()
        print(f"Classified existing chapters: {counts}")
        return

    chapters, preface = extract_book_chapters(args.book)
    print(f"Detected {len(chapters)} chapters from {args.book.name}")

    if preface:
        syn_path = LOREBOOK_DIR / "book_synopsis.md"
        syn_path.write_text(preface + "\n", encoding="utf-8")
        print(f"Saved book preface/synopsis -> {syn_path}")

    for idx, (title, body) in enumerate(chapters, start=1):
        out_path = CHAPTERS_DIR / f"ch_{idx:04d}.md"
        out_path.write_text(f"# {title}\n\n{body}\n", encoding="utf-8")

    mem = MemoryStore()
    for idx, (_, body) in enumerate(chapters[-10:], start=max(1, len(chapters) - 9)):
        mem.record_chapter_ngrams(idx, body)

    anchor = extract_style_anchor(chapters)
    if anchor:
        STYLE_ANCHOR_PATH.write_text(anchor + "\n", encoding="utf-8")
        print(f"Saved style anchor ({len(anchor.split())} words) -> {STYLE_ANCHOR_PATH}")

    if args.split_only:
        print("Split-only mode complete!")
        return

    fb = None if args.fallback == "none" else args.fallback
    with LLMClient() as llm:
        numbered = [(i, t, b) for i, (t, b) in enumerate(chapters, start=1) if i >= args.start_ch]
        for i in range(0, len(numbered), args.batch_size):
            batch = numbered[i : i + args.batch_size]
            ch_range = f"{batch[0][0]}-{batch[-1][0]}"
            print(f"Extracting Lorebook + GraphRAG + Power Ladder for chapters {ch_range}...")
            extract_batch_lore(llm, mem, batch, provider=args.provider, fallback_provider=fb)

        print("Building 40-chapter Arc Summaries...")
        build_arc_summaries(llm, len(chapters), provider=args.provider, arc_size=ARC_SIZE)

        print("Building 400-chapter Volume Summaries...")
        build_volume_summaries(llm, len(chapters), provider=args.provider, volume_size=VOLUME_SIZE)

        print("Building Macro Act Spine...")
        build_macro_spine(llm, len(chapters), provider=args.provider)
    print("Ingestion complete!")


if __name__ == "__main__":
    main()
