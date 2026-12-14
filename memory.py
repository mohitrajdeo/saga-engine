"""5-Tier Cognitive Memory: Dynamic Lorebook + Aliases, 2-Hop GraphRAG, BM25 RAG, Volume/Arc/Working Memory."""

from __future__ import annotations

import json
import math
import os
import re
import sqlite3
import statistics
from collections import Counter
from pathlib import Path
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, Field, field_validator

try:
    import networkx as nx  # type: ignore[import-not-found]
except ImportError:
    nx = None  # type: ignore[assignment]

try:
    from sklearn.decomposition import TruncatedSVD  # type: ignore[import-not-found]
    from sklearn.feature_extraction.text import TfidfVectorizer  # type: ignore[import-not-found]
    from sklearn.preprocessing import normalize  # type: ignore[import-not-found]
    _HAS_SKLEARN = True
except ImportError:
    TruncatedSVD = None  # type: ignore[assignment]
    TfidfVectorizer = None  # type: ignore[assignment]
    normalize = None  # type: ignore[assignment]
    _HAS_SKLEARN = False

from config import (
    ACT_SPINE_PATH,
    ARCHIVED_GRAPH_EDGES_PATH,
    ARCHIVED_THREADS_PATH,
    ARCHIVED_TIMELINE_PATH,
    ARC_MOTIFS_PATH,
    ARC_PLANS_DIR,
    ARC_SIZE,
    ARC_SUMMARIES_DIR,
    ARTIFACTS_DIR,
    AXIOM_PRECEDENCE_PATH,
    BANNED_AI_WORDS,
    BANNED_SLOP_REGEXES,
    CANON_LEDGER_DB_PATH,
    CAUSAL_DAG_PATH,
    CHAPTERS_DIR,
    CHAPTER_SUMMARIES_DIR,
    CHAPTER_TYPES_PATH,
    CHARACTERS_DIR,
    CONTEXT_BUDGET_CLOUD_CHARS,
    CONTEXT_BUDGET_LOCAL_CHARS,
    COSMOLOGY_AXIOMS_PATH,
    COSMOLOGY_MATRIX_PATH,
    EDGE_ARCHIVE_AGE_CHAPTERS,
    ENTITY_INDEX_PATH,
    EPOCH_SIZE,
    EPOCH_SUMMARIES_DIR,
    EPISTEMIC_LINKS_PATH,
    EXEMPLAR_BANK_PATH,
    FACTIONS_DIR,
    GRAPH_PATH,
    LOREBOOK_DIR,
    MAX_COSMOLOGY_AXIOMS_CHARS_CLOUD,
    MAX_COSMOLOGY_AXIOMS_CHARS_LOCAL,
    MAX_COSMOLOGY_MATRIX_CHARS_CLOUD,
    MAX_COSMOLOGY_MATRIX_CHARS_LOCAL,
    MAX_OPEN_THREADS_ACTIVE,
    MAX_POWER_LADDER_CHARS_CLOUD,
    MAX_POWER_LADDER_CHARS_LOCAL,
    MAX_WORLD_RULES_CHARS_CLOUD,
    MAX_SITUATION_CHAPTERS,
    MAX_SITUATION_MUTATIONS,
    MAX_TIMELINE_HOT_EVENTS,
    MAX_WORLD_RULES_CHARS_LOCAL,
    MIN_SITUATION_CHAPTERS,
    OPEN_THREADS_PATH,
    POWER_LADDER_PATH,
    PROMPT_TELEMETRY_PATH,
    REALMS_DIR,
    RECENT_NGRAMS_PATH,
    RECENT_PATTERNS_PATH,
    SITUATION_STATE_PATH,
    SITUATIONS_DIR,
    STATE_PATCHES_PATH,
    STORY_THREADS_PATH,
    STYLE_ANCHOR_PATH,
    THREAD_ARCHIVE_AGE_CHAPTERS,
    TIMELINE_PATH,
    VECTOR_INDEX_DB_PATH,
    VOLUME_SIZE,
    VOLUME_SUMMARIES_DIR,
    WORLD_RULES_PATH,
    ensure_dirs,
)

_THREAD_STOPWORDS = frozenset({
    "the", "and", "for", "that", "this", "with", "from", "into", "about", "over",
    "under", "after", "before", "between", "through", "during", "while", "where",
    "when", "what", "which", "who", "whom", "whose", "their", "there", "these",
    "those", "have", "has", "had", "been", "being", "will", "would", "could",
    "should", "must", "still", "more", "most", "some", "such", "only", "also",
    "than", "then", "them", "they", "his", "her", "its", "our", "your", "are",
    "was", "were", "not", "but", "can", "all", "any", "how", "why", "resolved",
})


def _coerce_str_list(v: object) -> list[str]:
    """Safely coerce a list, tuple, set, or bare string into list[str] without char-by-char splitting."""
    if v is None:
        return []
    if isinstance(v, (list, tuple, set)):
        return [str(x).strip() for x in v if x is not None and str(x).strip()]
    s = str(v).strip()
    return [s] if s else []


def _atomic_write_text(path: Path, content: str) -> None:
    """Write text atomically via temp file + os.replace to prevent corruption on crash."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    tmp.write_text(content, encoding="utf-8")
    os.replace(tmp, path)


def _atomic_write_json(path: Path, data: Any) -> None:
    _atomic_write_text(path, json.dumps(data, indent=2, ensure_ascii=False))


def _normalize_category(raw_cat: str) -> str:
    """Map noisy LLM categories like 'character|faction' or 'artifact/AI' to a canonical bucket."""
    low = (raw_cat or "").strip().lower()
    if not low:
        return "character"
    primary = re.split(r"[|/,;(]+", low)[0].strip()
    if primary in ("character", "protagonist", "person", "npc", "enemy", "creature", "entity", "god", "dragon"):
        return "character"
    if primary in ("realm", "location", "world", "planet", "dimension", "continent", "place"):
        return "realm"
    if primary in ("faction", "organization", "company", "guild", "empire", "clan", "sect", "academy", "group"):
        return "faction"
    if primary in ("artifact", "item", "weapon", "relic", "vehicle", "ability", "system", "project", "technology", "tool"):
        return "artifact"
    for valid in ("character", "realm", "faction", "artifact"):
        if valid in low:
            return valid
    return "character"


def _content_token_set(text: str) -> set[str]:
    return {t for t in _tokenize_bm25(text) if t not in _THREAD_STOPWORDS}


def _jaccard_similarity(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    inter = len(a & b)
    if inter == 0:
        return 0.0
    return inter / len(a | b)


def slugify(name: str) -> str:
    """Convert an entity name into a safe filename slug."""
    return re.sub(r"[^a-z0-9]+", "_", name.strip().lower()).strip("_") or "unknown"


def _tokenize_bm25(text: str) -> list[str]:
    """Simple lowercase alphanumeric tokenizer for zero-dependency BM25 retrieval."""
    return [t for t in re.findall(r"[a-z0-9]{3,}", text.lower())]


SCENE_TURN_TYPES: tuple[str, ...] = (
    "cosmic_awe",
    "quiet_dread",
    "dark_humor",
    "hard_cut_to_other_pov",
    "escalation_rupture",
    "intimate_aftermath",
    "unintended_paradox",
)


def classify_chapter_type(title: str, body: str = "") -> Literal["MAXWELL_MAIN", "ENSEMBLE_POV", "AUX_LORE"]:
    """Classify a chapter into MAXWELL_MAIN, ENSEMBLE_POV, or AUX_LORE without LLM calls."""
    t_low = (title or "").strip().lower()
    head_low = (body or "")[:260].lower()
    if re.search(r"(?:auxiliary|_auxiliary_chapter|\bpowers?\s+and\s+abilities\b|\bmultiverse\s+auxiliary\b)", t_low):
        return "AUX_LORE"
    if (re.search(r"(?:\b_?pov\b|_pov\b)", t_low) and "maxwell" not in t_low) or any(
        tag in t_low for tag in ("dragon god ingra", "the death mage", "factions within legion", "primordial sin of lust")
    ):
        return "ENSEMBLE_POV"
    if "this is an auxiliary chapter" in head_low:
        return "AUX_LORE"

    # Narrator pronoun check on non-dialogue prose in the opening ~3500 chars
    if body:
        narr = re.sub(r'["“][^"”]*["”]', " ", body[:3500])
        first_p = len(re.findall(r"\b(?:I|I'm|I've|I'd|I'll|my|mine|myself)\b", narr))
        third_p = len(re.findall(r"\b(?:he|him|his|she|her|hers|they|them|their)\b", narr, flags=re.I))
        if first_p <= 2 and third_p >= 10:
            return "ENSEMBLE_POV"
    return "MAXWELL_MAIN"


class EntityState(BaseModel):
    """Mutable Lorebook sheet with Aliases, Active Status Effects & Perspective-Bounded Memory."""

    name: str
    aliases: list[str] = Field(default_factory=list)
    category: str  # character | realm | faction | artifact
    status: str = "active"
    power_tier: str = ""
    power_rank_index: int = 0
    location: str = ""
    description: str = ""
    core_identity: str = ""
    voice_style: str = ""
    active_status_effects: list[str] = Field(default_factory=list)
    known_secrets: list[str] = Field(default_factory=list)
    core_secrets: list[str] = Field(default_factory=list)
    inventory_or_abilities: list[str] = Field(default_factory=list)
    soul_bound_traits: list[str] = Field(default_factory=list)
    relationship_stances: dict[str, str] = Field(default_factory=dict)
    world_line_id: str = "prime"
    notes: list[str] = Field(default_factory=list)
    last_updated_chapter: int = 0

    @field_validator("relationship_stances", mode="before")
    @classmethod
    def _coerce_stances(cls, v: object) -> dict[str, str]:
        if not isinstance(v, dict):
            return {}
        return {str(k).strip(): str(val).strip() for k, val in v.items() if str(k).strip() and str(val).strip()}

    @field_validator(
        "aliases",
        "active_status_effects",
        "known_secrets",
        "core_secrets",
        "inventory_or_abilities",
        "soul_bound_traits",
        "notes",
        mode="before",
    )
    @classmethod
    def _coerce_str_list(cls, v: object) -> list[str]:
        """LLM JSON often returns a bare string instead of list[str]; never crash on it."""
        if v is None:
            return []
        if isinstance(v, list):
            return [str(x) for x in v if x is not None and str(x).strip()]
        s = str(v).strip()
        return [s] if s else []


class StatePatchOp(BaseModel):
    """Typed atomic event-sourced state mutation (FlowState / NSTAgent pattern)."""

    op: Literal["ADD", "SUPERSEDE", "REVOKE", "BRANCH"]
    entity: str
    field: Literal["status", "location", "power_tier", "inventory_or_abilities", "active_status_effects", "soul_bound_traits", "known_secrets"]
    value: str
    replaces_value: str = ""
    scope: Literal["branch_local", "soul_bound"] = "branch_local"


class ChapterStatePatch(BaseModel):
    """Dual-axis time-tagged state patch emitted once per chapter."""

    chapter: int
    world_line_id: str = "prime"
    mc_loop_index: int = 0
    mc_subjective_clock: str = ""
    ops: list[StatePatchOp] = Field(default_factory=list)


def analyze_prose_metrics(text: str) -> dict[str, Any]:
    """Compute algorithmic anti-slop telemetry: phrase hits, regex tells, burstiness, em-dashes."""
    lower = text.lower()
    phrase_hits = [w for w in BANNED_AI_WORDS if w in lower]
    regex_hits: dict[str, int] = {}
    for name, pattern in BANNED_SLOP_REGEXES.items():
        matches = pattern.findall(text)
        if matches:
            regex_hits[name] = len(matches)

    sentences = [s.strip() for s in re.split(r"[.!?]+", text) if len(s.strip().split()) >= 1]
    lengths = [len(s.split()) for s in sentences]
    burstiness = round(statistics.pstdev(lengths), 2) if len(lengths) >= 2 else 0.0
    words = len(text.split())
    em_dashes = text.count("—") + text.count("--")

    return {
        "word_count": words,
        "phrase_hits": phrase_hits,
        "regex_hits": regex_hits,
        "em_dash_count": em_dashes,
        "sentence_burstiness": burstiness,
    }


_DOUBLE_QUOTED_RE = re.compile(r'["“][^"”\n]{1,1200}["”]')
_PAST_TENSE_SLIP_RE = re.compile(
    r"\b(?:I|[Hh]e|[Ss]he|[Tt]hey|[Ww]e|[Ii]t|Maxwell|[A-Z][a-z]{2,14}|(?:[Tt]he|[Aa]n?|[Mm]y|[Hh]is|[Hh]er|[Tt]heir)\s+[a-z]{2,14})\s+"
    r"(was|were|had|did|said|asked|replied|answered|told|spoke|shouted|yelled|screamed|whispered|muttered|"
    r"murmured|mumbled|groaned|sighed|laughed|chuckled|scoffed|snorted|smiled|grinned|frowned|scowled|nodded|shook|"
    r"walked|stepped|turned|looked|stared|glanced|watched|moved|ran|rushed|leaped|jumped|crossed|entered|exited|"
    r"collapsed|dropped|fell|stood|sat|knelt|leaned|slumped|rose|sank|froze|trembled|shivered|flinched|winced|"
    r"reached|grabbed|held|pulled|pushed|threw|swung|slammed|struck|blocked|dodged|fired|shot|broke|shattered|"
    r"opened|closed|raised|lowered|lifted|checked|tapped|pressed|clenched|relaxed|commanded|ordered|"
    r"thought|felt|knew|saw|heard|found|took|gave|made|kept|left|went|came|became|began|started|stopped|paused|"
    r"hesitated|continued|followed|waited|listened|blinked|exhaled|inhaled|vanished|appeared|emerged|shifted|"
    r"tried|wanted|needed|realized|noticed|pulsed|glowed|hummed|flickered|cracked|snapped|roared|hissed|growled)\b"
)
_AUX_OR_CONDITIONAL_BEFORE_RE = re.compile(
    r"\b(?:if|as\s+if|even\s+if|though|wish|wished|would|could|should|might|may|will|"
    r"can|must|have|has|had|having|is|are|am|be|being|been|to|never|ever)\s+$",
    re.IGNORECASE,
)
_POV_3RD_MAXWELL_RE = re.compile(
    r"\b(?:Maxwell\s+(?:is|was|has|had|does|did|thinks?|feels?|decides?|realizes?|knows?|wants?|needs?|hopes?|fears?|"
    r"thought|felt|decided|realized|knew|glances?|glanced|looks?|looked|watches?|watched|walks?|walked|steps?|stepped|"
    r"turns?|turned|sighs?|sighed|says?|said|asks?|asked|speaks?|spoke|commands?|commanded|orders?|ordered|"
    r"stands?|stood|sits?|sat|moves?|moved|reaches?|reached|grabs?|grabbed|holds?|held|runs?|ran|collapses?|collapsed|"
    r"nods?|nodded|shakes?|shook|whispers?|whispered|replies?|replied|smiles?|smiled|frowns?|frowned|stares?|stared)|"
    r"Maxwell's\s+(?:mind|thoughts|eyes|heart|stomach|jaw|hands?|fingers|brow|face|gaze|chest))\b"
)
_FIRST_PERSON_I_RE = re.compile(r"\bI(?:'m|'ve|'ll|'d)?\b")


def lint_present_tense_and_voice(
    text: str,
    pov_character: str = "Maxwell",
    baseline: dict[str, float] | None = None,
    chapter_type: str = "MAXWELL_MAIN",
) -> dict[str, Any]:
    """Zero-LLM deterministic linter for 1st-person present-tense drift and stylometric distance."""
    raw = text or ""
    quoted_chars = sum(len(m.group(0)) for m in _DOUBLE_QUOTED_RE.finditer(raw))
    dialogue_ratio = round(quoted_chars / max(1, len(raw)), 3)

    # Lint ONLY prose narration outside quotation marks (spoken dialogue naturally uses past tense)
    narration = _DOUBLE_QUOTED_RE.sub(" ", raw)
    narr_words = max(1, len(narration.split()))

    past_examples: list[str] = []
    for m in _PAST_TENSE_SLIP_RE.finditer(narration):
        prefix = narration[max(0, m.start() - 32) : m.start()]
        if _AUX_OR_CONDITIONAL_BEFORE_RE.search(prefix):
            continue
        snippet = narration[max(0, m.start() - 20) : min(len(narration), m.end() + 28)].strip()
        past_examples.append(re.sub(r"\s+", " ", snippet))

    eff_pov = (pov_character or "Maxwell").lower()
    pov_examples: list[str] = []
    if "maxwell" in eff_pov:
        for m in _POV_3RD_MAXWELL_RE.finditer(narration):
            snippet = narration[max(0, m.start() - 15) : min(len(narration), m.end() + 25)].strip()
            pov_examples.append(re.sub(r"\s+", " ", snippet))

    past_density = round(len(past_examples) / narr_words * 1000.0, 2)
    sentences = [s.strip() for s in re.split(r"[.!?]+", raw) if s.strip()]
    avg_sent_len = round(sum(len(s.split()) for s in sentences) / max(1, len(sentences)), 2)

    # Compare against human Ch. 1-226 baseline (tolerate flashbacks if baseline allows higher density)
    base = baseline or {}
    max_allowed_density = max(8.0, base.get("p90_past_density_per_1k", 6.0) * 1.4)
    is_maxwell_main = chapter_type == "MAXWELL_MAIN" and "maxwell" in eff_pov
    if is_maxwell_main and narr_words >= 80:
        first_person_hits = len(_FIRST_PERSON_I_RE.findall(narration))
        if first_person_hits < max(3, narr_words // 150):
            pov_examples.append(f"Low 1st-person 'I' narration ({first_person_hits} hits in {narr_words} narration words)")
    passed = (past_density <= max_allowed_density) and (len(pov_examples) == 0 if is_maxwell_main else True)

    style_distance = 0.0
    if base:
        len_diff = abs(avg_sent_len - float(base.get("median_sentence_len", avg_sent_len))) / max(1.0, float(base.get("median_sentence_len", 12.0)))
        dial_diff = abs(dialogue_ratio - float(base.get("median_dialogue_ratio", dialogue_ratio)))
        style_distance = round(len_diff + 2.0 * dial_diff, 3)

    return {
        "narration_words": narr_words,
        "past_tense_slips": len(past_examples),
        "past_density_per_1k": past_density,
        "past_tense_examples": past_examples[:5],
        "pov_3rd_slips": len(pov_examples),
        "pov_3rd_examples": pov_examples[:3],
        "dialogue_ratio": dialogue_ratio,
        "avg_sentence_len": avg_sent_len,
        "style_distance": style_distance,
        "passed": passed,
    }


def _numpy_tfidf_matrix(docs: list[str], max_features: int = 6000) -> np.ndarray:
    """Zero-dependency L2-normalized TF-IDF matrix (unigrams + bigrams) using numpy."""
    doc_toks: list[list[str]] = []
    df: Counter[str] = Counter()
    for d in docs:
        uni = re.findall(r"[a-z0-9']{2,}", d.lower())
        bi = [f"{uni[i]}_{uni[i+1]}" for i in range(len(uni) - 1)]
        toks = uni + bi
        doc_toks.append(toks)
        for t in set(toks):
            df[t] += 1
    vocab = [t for t, _ in df.most_common(max_features)]
    v_idx = {t: i for i, t in enumerate(vocab)}
    n_docs = len(docs)
    if not vocab:
        return np.zeros((n_docs, 1), dtype=np.float32)
    mat = np.zeros((n_docs, len(vocab)), dtype=np.float32)
    for row_i, toks in enumerate(doc_toks):
        tf = Counter(toks)
        for t, cnt in tf.items():
            col = v_idx.get(t)
            if col is not None:
                idf = math.log((1.0 + n_docs) / (1.0 + df[t])) + 1.0
                mat[row_i, col] = (1.0 + math.log(cnt)) * idf
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms = np.where(norms > 1e-12, norms, 1.0)
    return mat / norms


def compute_vendi_score(texts: list[str]) -> float:
    """Compute TF-IDF cosine Vendi Score (effective number of distinct styles/scenes in a chapter window)."""
    clean = [t.strip() for t in texts if t and len(t.split()) >= 20]
    if len(clean) < 2:
        return float(len(clean))
    if _HAS_SKLEARN and TfidfVectorizer is not None and normalize is not None:
        vec = TfidfVectorizer(ngram_range=(1, 2), max_features=6000, sublinear_tf=True)
        mat = normalize(vec.fit_transform(clean)).toarray()
    else:
        mat = _numpy_tfidf_matrix(clean, max_features=6000)
    sim = (mat @ mat.T) / len(clean)
    eigvals = np.linalg.eigvalsh(sim)
    eigvals = eigvals[eigvals > 1e-12]
    entropy = -float(np.sum(eigvals * np.log(eigvals)))
    return round(float(np.exp(entropy)), 3)


_SCENE_MODE_KEYWORDS: dict[str, tuple[str, ...]] = {
    "mature": (
        "lust", "kiss", "lips", "skin", "naked", "bare", "moan", "groan", "desire",
        "pleasure", "thigh", "breast", "waist", "bed", "breathe", "flush", "erosire",
    ),
    "combat": (
        "sword", "blade", "strike", "slash", "explosion", "blood", "aura", "barrier",
        "dodge", "shatter", "kill", "wound", "spear", "punch", "shockwave", "qi",
        "gore", "torture", "mutilate", "decapitate", "dismember", "slaughter", "massacre",
        "brutal", "visceral", "bloodbath", "execute", "vomit", "puke",
    ),
    "time_loop": (
        "timeline", "rewind", "future", "past", "loop", "paradox", "epoch", "anchor",
        "dimension", "parallel", "artifact", "chrono", "reset", "portal",
    ),
    "scheming": (
        "scheme", "trap", "faction", "patriarch", "elder", "emperor", "secret", "plot",
        "ally", "betray", "bargain", "bribe", "spy", "mask", "identity",
    ),
}


def classify_scene_mode(query: str) -> str:
    """Classify a chapter/beat query into an exemplar mode."""
    low = (query or "").lower()
    if not low:
        return "general"
    best_mode = "general"
    best_score = 0
    for mode, kws in _SCENE_MODE_KEYWORDS.items():
        score = sum(1 for kw in kws if kw in low)
        if score > best_score:
            best_score = score
            best_mode = mode
    if best_score == 0 and any(k in low for k in ("talk", "argue", "banter", "negotiate", "conver", "dialogue")):
        return "dialogue"
    return best_mode


def build_exemplar_bank(
    max_human_chapter: int = 226,
    per_mode: int = 14,
    out_path: Path = EXEMPLAR_BANK_PATH,
) -> dict[str, Any]:
    """Scan original human chapters (<=226) to build a scene-matched exemplar bank + baseline."""
    files = sorted(CHAPTERS_DIR.glob("ch_*.md"))
    candidates: dict[str, list[dict[str, Any]]] = {
        "mature": [],
        "combat": [],
        "time_loop": [],
        "scheming": [],
        "dialogue": [],
        "general": [],
    }
    sent_lens: list[float] = []
    burst_vals: list[float] = []
    dlg_ratios: list[float] = []
    past_densities: list[float] = []

    for p in files:
        m = re.search(r"ch_(\d+)\.md$", p.name)
        if not m:
            continue
        ch_num = int(m.group(1))
        if ch_num > max_human_chapter:
            continue
        raw = p.read_text(encoding="utf-8", errors="replace").strip()
        lines = raw.splitlines()
        title = lines[0][2:].strip() if lines and lines[0].startswith("# ") else p.stem
        body = "\n".join(lines[1:]).strip() if lines and lines[0].startswith("# ") else raw
        if classify_chapter_type(title, body) != "MAXWELL_MAIN":
            continue
        if len(body.split()) < 250:
            continue

        metrics = analyze_prose_metrics(body)
        lint = lint_present_tense_and_voice(body)
        sent_lens.append(lint["avg_sentence_len"])
        burst_vals.append(metrics["sentence_burstiness"])
        dlg_ratios.append(lint["dialogue_ratio"])
        past_densities.append(lint["past_density_per_1k"])

        paras = [x.strip() for x in re.split(r"\n\s*\n", body) if x.strip()]
        windows: list[str] = []
        buf: list[str] = []
        wc = 0
        for para in paras:
            pw = len(para.split())
            if buf and wc + pw > 680:
                if wc >= 420:
                    windows.append("\n\n".join(buf))
                buf = [para]
                wc = pw
            else:
                buf.append(para)
                wc += pw
        if buf and wc >= 420:
            windows.append("\n\n".join(buf))

        for w in windows:
            wm = analyze_prose_metrics(w)
            if wm["sentence_burstiness"] < 4.5 or wm["phrase_hits"]:
                continue
            wl = lint_present_tense_and_voice(w)
            low = w.lower()
            scores = {
                mode: sum(low.count(kw) for kw in kws)
                for mode, kws in _SCENE_MODE_KEYWORDS.items()
            }
            top_mode = max(scores, key=lambda k: scores[k])
            if scores[top_mode] >= 3:
                mode = top_mode
                score = float(scores[top_mode]) * 2.0 + wm["sentence_burstiness"] - wl["past_density_per_1k"] * 0.2
            elif wl["dialogue_ratio"] >= 0.38:
                mode = "dialogue"
                score = wl["dialogue_ratio"] * 20.0 + wm["sentence_burstiness"]
            else:
                mode = "general"
                score = wm["sentence_burstiness"] - wl["past_density_per_1k"] * 0.25
            candidates[mode].append(
                {
                    "chapter": ch_num,
                    "score": round(score, 2),
                    "words": wm["word_count"],
                    "burstiness": wm["sentence_burstiness"],
                    "text": w,
                }
            )

    selected: dict[str, list[dict[str, Any]]] = {}
    for mode, pool in candidates.items():
        pool.sort(key=lambda x: x["score"], reverse=True)
        picked: list[dict[str, Any]] = []
        used_ch: set[int] = set()
        for item in pool:
            if item["chapter"] in used_ch:
                continue
            used_ch.add(item["chapter"])
            picked.append(item)
            if len(picked) >= per_mode:
                break
        selected[mode] = picked

    sorted_past = sorted(past_densities)
    p90_idx = min(len(sorted_past) - 1, int(0.9 * len(sorted_past))) if sorted_past else 0
    baseline = {
        "max_human_chapter": max_human_chapter,
        "chapters_analyzed": len(sent_lens),
        "median_sentence_len": round(statistics.median(sent_lens), 2) if sent_lens else 14.0,
        "median_burstiness": round(statistics.median(burst_vals), 2) if burst_vals else 7.0,
        "median_dialogue_ratio": round(statistics.median(dlg_ratios), 3) if dlg_ratios else 0.25,
        "median_past_density_per_1k": round(statistics.median(past_densities), 2) if past_densities else 2.0,
        "p90_past_density_per_1k": round(sorted_past[p90_idx], 2) if sorted_past else 6.0,
    }
    bank = {"baseline": baseline, "modes": selected}
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(bank, indent=2, ensure_ascii=False), encoding="utf-8")
    return bank


class _FallbackMultiDiGraph:
    """Lightweight stdlib MultiDiGraph compatible with networkx node_link JSON schema."""

    def __init__(self) -> None:
        self._nodes: dict[Any, dict[str, Any]] = {}
        # Scoped per (u, v) pair just like networkx.MultiDiGraph so key=0 across distinct targets never collides
        self._out: dict[Any, dict[Any, dict[Any, dict[str, Any]]]] = {}
        self._in: dict[Any, dict[Any, dict[Any, dict[str, Any]]]] = {}

    def clear(self) -> None:
        self._nodes.clear()
        self._out.clear()
        self._in.clear()

    def __len__(self) -> int:
        return len(self._nodes)

    def __contains__(self, n: Any) -> bool:
        return n in self._nodes

    def has_node(self, n: Any) -> bool:
        return n in self._nodes

    def has_edge(self, u: Any, v: Any, key: Any = None) -> bool:
        edge_map = self._out.get(u, {}).get(v)
        if not edge_map:
            return False
        return True if key is None else (key in edge_map)

    def number_of_nodes(self) -> int:
        return len(self._nodes)

    def number_of_edges(self) -> int:
        return sum(len(kmap) for nbrs in self._out.values() for kmap in nbrs.values())

    @property
    def nodes(self) -> list[Any]:
        return list(self._nodes.keys())

    def add_node(self, n: Any, **attrs: Any) -> None:
        if n not in self._nodes:
            self._nodes[n] = dict(attrs)
            self._out[n] = {}
            self._in[n] = {}
        elif attrs:
            self._nodes[n].update(attrs)

    def add_edge(self, u: Any, v: Any, key: Any = None, **attrs: Any) -> Any:
        self.add_node(u)
        self.add_node(v)
        kmap = self._out[u].setdefault(v, {})
        if key is None:
            k: Any = 0
            while k in kmap:
                k += 1
        else:
            k = key
        data = dict(attrs)
        kmap[k] = data
        self._in[v].setdefault(u, {})[k] = data
        return k

    def remove_edge(self, u: Any, v: Any, key: Any = None) -> None:
        nbrs = self._out.get(u)
        if not nbrs or v not in nbrs:
            return
        kmap = nbrs[v]
        if key is not None:
            kmap.pop(key, None)
            if v in self._in and u in self._in[v]:
                self._in[v][u].pop(key, None)
        elif kmap:
            first_k = next(iter(kmap))
            kmap.pop(first_k, None)
            if v in self._in and u in self._in[v]:
                self._in[v][u].pop(first_k, None)
        if not kmap:
            nbrs.pop(v, None)
            if v in self._in:
                self._in[v].pop(u, None)

    def out_edges(self, n: Any, data: bool = False, keys: bool = False) -> list[Any]:
        out = []
        for v, kmap in self._out.get(n, {}).items():
            for k, d in kmap.items():
                if keys and data:
                    out.append((n, v, k, d))
                elif data:
                    out.append((n, v, d))
                elif keys:
                    out.append((n, v, k))
                else:
                    out.append((n, v))
        return out

    def in_edges(self, n: Any, data: bool = False, keys: bool = False) -> list[Any]:
        out = []
        for u, kmap in self._in.get(n, {}).items():
            for k, d in kmap.items():
                if keys and data:
                    out.append((u, n, k, d))
                elif data:
                    out.append((u, n, d))
                elif keys:
                    out.append((u, n, k))
                else:
                    out.append((u, n))
        return out

    def edges(self, nbunch: Any = None, data: bool = False, keys: bool = False) -> list[Any]:
        if nbunch is not None:
            if isinstance(nbunch, (list, tuple, set)):
                out_b: list[Any] = []
                for n in nbunch:
                    out_b.extend(self.out_edges(n, data=data, keys=keys))
                return out_b
            return self.out_edges(nbunch, data=data, keys=keys)
        out: list[Any] = []
        for u in self._nodes:
            out.extend(self.out_edges(u, data=data, keys=keys))
        return out

    def to_node_link_data(self) -> dict[str, Any]:
        nodes = [{"id": n, **attrs} for n, attrs in self._nodes.items()]
        links = []
        for u, nbrs in self._out.items():
            for v, kmap in nbrs.items():
                for k, d in kmap.items():
                    entry = dict(d)
                    entry["source"] = u
                    entry["target"] = v
                    entry["key"] = k
                    links.append(entry)
        return {"directed": True, "multigraph": True, "graph": {}, "nodes": nodes, "links": links}

    @classmethod
    def from_node_link_data(cls, payload: dict[str, Any]) -> "_FallbackMultiDiGraph":
        g = cls()
        for nd in payload.get("nodes", []):
            nid = nd.get("id")
            if nid is not None:
                attrs = {k: v for k, v in nd.items() if k != "id"}
                g.add_node(nid, **attrs)
        for lk in payload.get("links", []):
            u = lk.get("source")
            v = lk.get("target")
            if u is None or v is None:
                continue
            attrs = {k: val for k, val in lk.items() if k not in ("source", "target", "key")}
            g.add_edge(u, v, key=lk.get("key"), **attrs)
        return g


class StoryGraph:
    """GraphRAG engine supporting alias-aware 1-hop & 2-hop traversal (NetworkX or stdlib fallback)."""

    def __init__(self, path: Path = GRAPH_PATH) -> None:
        self.path = path
        self.graph: Any = nx.MultiDiGraph() if nx is not None else _FallbackMultiDiGraph()
        if path.exists():
            data = json.loads(path.read_text(encoding="utf-8"))
            if nx is not None:
                self.graph = nx.node_link_graph(data, edges="links")
            else:
                self.graph = _FallbackMultiDiGraph.from_node_link_data(data)

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if nx is not None:
            data = nx.node_link_data(self.graph, edges="links")
        else:
            data = self.graph.to_node_link_data()
        _atomic_write_json(self.path, data)

    _SUPERSEDE_MAP: dict[str, set[str]] = {
        "allied_with": {"enemy_of", "betrayed", "hostile_to"},
        "enemy_of": {"allied_with", "loyal_to"},
        "betrayed": {"allied_with", "loyal_to"},
        "located_in": {"located_in"},
        "possesses": {"lost", "stolen_by", "destroyed"},
    }
    # Singleton relations supersede ANY active prior edge of the same relation from src,
    # even when the target changes (e.g., character moves from Earth -> Azula).
    _SINGLETON_RELATIONS: frozenset[str] = frozenset({"located_in"})

    def add_relation(
        self,
        source: str,
        relation: str,
        target: str,
        chapter: int,
        detail: str = "",
        world_line_id: str = "prime",
        alias_map: dict[str, str] | None = None,
    ) -> None:
        src = source.strip()
        tgt = target.strip()
        rel = relation.strip()
        if not src or not tgt or not rel:
            return
        if alias_map:
            src_canon = alias_map.get(src.lower())
            tgt_canon = alias_map.get(tgt.lower())
            if src_canon:
                src = src_canon
            if tgt_canon:
                tgt = tgt_canon
        self.graph.add_node(src)
        self.graph.add_node(tgt)

        rel_low = rel.lower()
        supersedes = self._SUPERSEDE_MAP.get(rel_low, set())
        is_singleton = rel_low in self._SINGLETON_RELATIONS

        wl_norm = (world_line_id or "prime").strip().lower()
        for _, v, d in self.graph.edges(src, data=True):
            if d.get("valid_until_ch") is not None:
                continue
            edge_wl = str(d.get("world_line_id") or "prime").strip().lower()
            if edge_wl != wl_norm:
                continue
            edge_tgt = v if v is not None else d.get("target")
            old_rel = str(d.get("relation", "")).lower()
            old_ch = int(d.get("chapter", 0) or 0)
            if edge_tgt == tgt and old_rel == rel_low:
                # Deduplicate identical active edge (same chapter or unchanged detail)
                if old_ch == chapter or (
                    detail.strip().lower() == str(d.get("detail", "")).strip().lower()
                ):
                    return
            if is_singleton and old_rel in supersedes:
                if (edge_tgt != tgt and chapter >= old_ch) or old_ch < chapter:
                    d["valid_until_ch"] = chapter
                    d["superseded_by"] = rel
            elif edge_tgt == tgt and old_rel in supersedes and chapter >= old_ch:
                d["valid_until_ch"] = chapter
                d["superseded_by"] = rel

        self.graph.add_edge(
            src,
            tgt,
            relation=rel,
            target=tgt,
            chapter=chapter,
            valid_from_ch=chapter,
            valid_until_ch=None,
            superseded_by=None,
            world_line_id=world_line_id,
            detail=detail.strip(),
        )

    def _collect_node_edges(
        self,
        node: Any,
        seen: set[tuple[str, str, str, int]],
        collected: list[tuple[int, str, Any, Any]],
        include_historical: bool = False,
        world_line_id: str | None = None,
    ) -> None:
        wl_filter = world_line_id.strip().lower() if world_line_id and world_line_id.strip() else None
        for u, v, d in list(self.graph.out_edges(node, data=True)) + list(
            self.graph.in_edges(node, data=True)
        ):
            if not include_historical and d.get("valid_until_ch") is not None:
                continue
            if wl_filter:
                edge_wl = str(d.get("world_line_id") or "prime").strip().lower()
                if edge_wl not in (wl_filter, "prime"):
                    continue
            ch = int(d.get("chapter", 0))
            rel = d.get("relation", "relates_to")
            key = (str(u), rel, str(v), ch)
            if key in seen:
                continue
            seen.add(key)
            detail = f" ({d['detail']})" if d.get("detail") else ""
            hist = f" [superseded@Ch{d['valid_until_ch']}]" if d.get("valid_until_ch") is not None else ""
            collected.append((ch, f"- [Ch {ch}] {u} --[{rel}]--> {v}{detail}{hist}", u, v))

    def query_subgraph(
        self,
        entities: list[str],
        max_edges: int = 35,
        hops: int = 2,
        alias_map: dict[str, str] | None = None,
        include_historical: bool = False,
        world_line_id: str | None = None,
    ) -> list[str]:
        """Return active 1-hop and 2-hop relationship lines, filtering superseded edges by default."""
        seen: set[tuple[str, str, str, int]] = set()
        hop1_edges: list[tuple[int, str, Any, Any]] = []
        nodes_lower = {str(n).lower(): n for n in self.graph.nodes}

        wanted_canons: set[str] = set()
        for ent in entities:
            low = ent.strip().lower()
            canon = alias_map.get(low, low) if alias_map else low
            wanted_canons.add(canon)
            wanted_canons.add(low)

        resolved_starts: list[Any] = []
        for n_low, node in nodes_lower.items():
            n_canon = alias_map.get(n_low, n_low) if alias_map else n_low
            if n_low in wanted_canons or n_canon in wanted_canons:
                if node not in resolved_starts:
                    resolved_starts.append(node)

        for node in resolved_starts:
            self._collect_node_edges(
                node, seen, hop1_edges, include_historical=include_historical, world_line_id=world_line_id
            )

        hop1_edges.sort(key=lambda x: x[0], reverse=True)
        results = [item[1] for item in hop1_edges[:max_edges]]

        if hops >= 2 and len(results) < max_edges:
            neighbors: set[Any] = set()
            for _, _, u, v in hop1_edges[:15]:
                neighbors.add(u)
                neighbors.add(v)
            hop2_edges: list[tuple[int, str, Any, Any]] = []
            for nb in neighbors - set(resolved_starts):
                self._collect_node_edges(
                    nb, seen, hop2_edges, include_historical=include_historical, world_line_id=world_line_id
                )
            hop2_edges.sort(key=lambda x: x[0], reverse=True)
            remaining = max_edges - len(results)
            results.extend(item[1] for item in hop2_edges[:remaining])

        return results

    def rollback_to_chapter(self, keep_up_to: int) -> dict[str, int]:
        """Remove edges created after keep_up_to and reactivate older edges superseded after keep_up_to."""
        removed = 0
        restored = 0
        to_remove: list[tuple[Any, Any, Any]] = []
        for u, v, k, d in list(self.graph.edges(keys=True, data=True)):
            ch = int(d.get("chapter", 0) or 0)
            if ch > keep_up_to:
                to_remove.append((u, v, k))
                continue
            until_ch = d.get("valid_until_ch")
            if until_ch is not None and int(until_ch) > keep_up_to:
                d["valid_until_ch"] = None
                d["superseded_by"] = None
                restored += 1
        for u, v, k in to_remove:
            self.graph.remove_edge(u, v, key=k)
            removed += 1
        if removed or restored:
            self.save()
        return {"removed_edges": removed, "restored_edges": restored}


class MemoryStore:
    """Coordinates all 5 disk-backed memory tiers for 5,000+ chapter scale."""

    CATEGORY_DIRS = {
        "character": CHARACTERS_DIR,
        "realm": REALMS_DIR,
        "faction": FACTIONS_DIR,
        "artifact": ARTIFACTS_DIR,
    }

    def __init__(self) -> None:
        ensure_dirs()
        self._file_cache: dict[str, tuple[float, int, Any]] = {}
        self.graph = StoryGraph()

    def _read_json_cached(self, path: Path, default: Any) -> Any:
        """Read and parse a JSON file using an mtime+size cache to avoid repeated parsing."""
        if not path.exists():
            return default
        try:
            st = path.stat()
            key = str(path)
            cached = self._file_cache.get(key)
            if cached is not None and cached[0] == st.st_mtime and cached[1] == st.st_size:
                return cached[2]
            raw = path.read_text(encoding="utf-8").strip()
            val = json.loads(raw) if raw else default
            self._file_cache[key] = (st.st_mtime, st.st_size, val)
            return val
        except Exception:
            return default

    def _invalidate_cache(self, path: Path) -> None:
        self._file_cache.pop(str(path), None)

    def _resolve_stored_entity_path(self, raw_path: str, category: str = "character", name: str = "") -> Path:
        """Resolve stored Windows/Linux absolute or relative entity paths against current LOREBOOK_DIR."""
        if raw_path:
            # Normalize Windows backslashes so Kaggle/Linux/relocated lorebooks resolve inside current LOREBOOK_DIR first
            norm = raw_path.replace("\\", "/")
            marker = "/lorebook/"
            if marker in norm.lower():
                idx_m = norm.lower().rfind(marker)
                rel = norm[idx_m + len(marker) :]
                candidate = LOREBOOK_DIR / Path(rel)
                if candidate.exists():
                    return candidate
            p = Path(raw_path)
            if p.exists():
                return p
            # Check relative to LOREBOOK_DIR or CATEGORY_DIRS by basename
            basename = norm.rsplit("/", 1)[-1]
            if basename.endswith(".json"):
                folder = self.CATEGORY_DIRS.get(_normalize_category(category), CHARACTERS_DIR)
                cand = folder / basename
                if cand.exists():
                    return cand
                for f in self.CATEGORY_DIRS.values():
                    alt = f / basename
                    if alt.exists():
                        return alt
        folder = self.CATEGORY_DIRS.get(_normalize_category(category), CHARACTERS_DIR)
        return folder / f"{slugify(name)}.json"

    def _portable_entity_path(self, path: Path) -> str:
        """Store paths relative to LOREBOOK_DIR when possible for cross-OS portability."""
        try:
            rel = path.resolve().relative_to(LOREBOOK_DIR.resolve())
            return f"lorebook/{rel.as_posix()}"
        except Exception:
            return str(path)

    def _load_entity_index(self) -> dict[str, dict[str, Any]]:
        data = self._read_json_cached(ENTITY_INDEX_PATH, {})
        return data if isinstance(data, dict) else {}

    def _save_entity_index(self, idx: dict[str, dict[str, Any]]) -> None:
        _atomic_write_json(ENTITY_INDEX_PATH, idx)
        self._invalidate_cache(ENTITY_INDEX_PATH)

    def _build_alias_map(self, idx: dict[str, dict[str, Any]]) -> dict[str, str]:
        """Map every lowercased name and alias to its canonical lowercased index key."""
        alias_map: dict[str, str] = {}
        for canon_key, meta in idx.items():
            alias_map[canon_key] = canon_key
            for a in meta.get("aliases", []):
                al = a.strip().lower()
                if al:
                    alias_map.setdefault(al, canon_key)
        return alias_map

    def _build_canonical_name_map(self, idx: dict[str, dict[str, Any]] | None = None) -> dict[str, str]:
        """Map lowercase entity names and aliases to display-case canonical names for GraphRAG node merging."""
        if idx is None:
            idx = self._load_entity_index()
        canon_map: dict[str, str] = {}
        for key, meta in idx.items():
            display = str(meta.get("name") or key).strip()
            if not display:
                continue
            canon_map[key.lower()] = display
            canon_map[display.lower()] = display
            for al in meta.get("aliases", []):
                al_low = str(al).strip().lower()
                if al_low and al_low not in canon_map:
                    canon_map[al_low] = display
        return canon_map

    def _resolve_existing_path(self, name: str, aliases: list[str], category: str) -> Path:
        """Resolve an entity (or any of its aliases) to its canonical file to avoid duplicate sheets."""
        norm_cat = _normalize_category(category)
        idx = self._load_entity_index()
        alias_map = self._build_alias_map(idx)
        for cand in [name, *aliases]:
            cl = cand.strip().lower()
            canon_key = alias_map.get(cl)
            if canon_key and canon_key in idx:
                meta = idx[canon_key]
                p = self._resolve_stored_entity_path(
                    str(meta.get("path", "")),
                    category=str(meta.get("category", norm_cat)),
                    name=str(meta.get("name", name)),
                )
                if p.exists():
                    return p
        folder = self.CATEGORY_DIRS.get(norm_cat, CHARACTERS_DIR)
        return folder / f"{slugify(name)}.json"

    def upsert_entity(
        self,
        state: EntityState,
        items_removed: list[str] | None = None,
        clear_effects: list[str] | None = None,
    ) -> None:
        """Merge updates into the canonical Lorebook sheet, deduplicating aliases and pruning lost items."""
        path = self._resolve_existing_path(state.name, state.aliases, state.category)
        if path.exists():
            existing = EntityState.model_validate_json(path.read_text(encoding="utf-8"))
            if state.name and state.name != existing.name and state.name not in existing.aliases:
                existing.aliases.append(state.name)
            for a in state.aliases:
                if a and a != existing.name and a not in existing.aliases:
                    existing.aliases.append(a)
            if state.status:
                existing.status = state.status
            if state.power_tier:
                existing.power_tier = state.power_tier
            if state.power_rank_index > 0:
                existing.power_rank_index = state.power_rank_index
            if state.location:
                existing.location = state.location
            if state.core_identity and not existing.core_identity:
                existing.core_identity = state.core_identity
            elif not existing.core_identity and existing.description:
                existing.core_identity = existing.description
            if state.description:
                if not existing.core_identity:
                    existing.core_identity = state.description
                existing.description = state.description
            if state.voice_style:
                existing.voice_style = state.voice_style

            for eff in state.active_status_effects:
                if eff and eff not in existing.active_status_effects:
                    existing.active_status_effects.append(eff)
            if clear_effects:
                clr = {c.strip().lower() for c in clear_effects if c.strip()}
                existing.active_status_effects = [
                    e for e in existing.active_status_effects if e.strip().lower() not in clr
                ]

            for csec in state.core_secrets:
                if csec and csec not in existing.core_secrets:
                    existing.core_secrets.append(csec)
            for sec in state.known_secrets:
                if sec and sec not in existing.known_secrets:
                    existing.known_secrets.append(sec)
            existing.known_secrets = existing.known_secrets[-40:]
            if state.relationship_stances:
                for target_ent, stance in state.relationship_stances.items():
                    if target_ent and stance:
                        existing.relationship_stances[target_ent] = stance[:160]
                if len(existing.relationship_stances) > 15:
                    keys = list(existing.relationship_stances.keys())[-15:]
                    existing.relationship_stances = {k: existing.relationship_stances[k] for k in keys}

            for item in state.inventory_or_abilities:
                if item and item not in existing.inventory_or_abilities:
                    existing.inventory_or_abilities.append(item)
            if items_removed:
                rm_lower = {r.strip().lower() for r in items_removed if r.strip()}
                existing.inventory_or_abilities = [
                    it for it in existing.inventory_or_abilities if it.strip().lower() not in rm_lower
                ]

            for trait in state.soul_bound_traits:
                if trait and trait not in existing.soul_bound_traits:
                    existing.soul_bound_traits.append(trait)
            if state.world_line_id and state.world_line_id != "prime":
                existing.world_line_id = state.world_line_id

            for note in state.notes:
                if note and note not in existing.notes:
                    existing.notes.append(note)
            existing.notes = existing.notes[-25:]
            existing.last_updated_chapter = max(existing.last_updated_chapter, state.last_updated_chapter)
            state = existing

        if not state.core_identity and state.description:
            state.core_identity = state.description
        state.category = _normalize_category(state.category)
        _atomic_write_text(path, state.model_dump_json(indent=2))
        idx = dict(self._load_entity_index())
        idx[state.name.lower()] = {
            "name": state.name,
            "aliases": state.aliases,
            "category": state.category,
            "location": state.location,
            "status": state.status,
            "power_tier": state.power_tier,
            "power_rank_index": state.power_rank_index,
            "last_updated_chapter": state.last_updated_chapter,
            "path": self._portable_entity_path(path),
        }
        self._save_entity_index(idx)

    def find_matching_entities(self, query_names: list[str]) -> list[EntityState]:
        """Load canonical Lorebook sheets ranked by match precision: exact name > exact alias > boundary/substring > location."""
        wanted = [q.strip().lower() for q in query_names if q.strip()]
        wanted_set = set(wanted)
        short_patterns = [re.compile(rf"\b{re.escape(w)}\b") for w in wanted if len(w) <= 3]
        long_wanted = [w for w in wanted if len(w) >= 4]
        idx = self._load_entity_index()
        results: list[EntityState] = []
        seen_paths: set[str] = set()
        if idx:
            scored: list[tuple[int, int, str, dict[str, Any]]] = []
            for key, meta in idx.items():
                aliases_low = [str(a).strip().lower() for a in meta.get("aliases", []) if str(a).strip()]
                loc_low = str(meta.get("location", "")).strip().lower()
                score = 0
                if key in wanted_set:
                    score = 100
                elif any(al in wanted_set for al in aliases_low):
                    score = 80
                elif any(w in key for w in long_wanted) or any(p.search(key) for p in short_patterns):
                    score = 45
                elif any(w in al for al in aliases_low for w in long_wanted) or any(
                    p.search(al) for al in aliases_low for p in short_patterns
                ):
                    score = 40
                elif loc_low and any(w in loc_low for w in long_wanted):
                    score = 10
                if score > 0:
                    last_ch = int(meta.get("last_updated_chapter", 0) or 0)
                    scored.append((score, last_ch, key, meta))
            scored.sort(key=lambda x: (-x[0], -x[1], x[2]))
            for _, _, key, meta in scored:
                p = self._resolve_stored_entity_path(
                    str(meta.get("path", "")),
                    category=str(meta.get("category", "character")),
                    name=str(meta.get("name", key)),
                )
                p_str = str(p)
                if p_str not in seen_paths and p.exists():
                    seen_paths.add(p_str)
                    results.append(EntityState.model_validate_json(p.read_text(encoding="utf-8")))
            return results
        for folder in self.CATEGORY_DIRS.values():
            for p in folder.glob("*.json"):
                ent = EntityState.model_validate_json(p.read_text(encoding="utf-8"))
                if ent.name.lower() in wanted or any(w in ent.name.lower() for w in wanted):
                    results.append(ent)
        return results

    def list_all_entity_names(self, limit: int = 120) -> list[str]:
        idx = self._load_entity_index()
        if idx:
            ordered = sorted(idx.values(), key=lambda m: m.get("last_updated_chapter", 0), reverse=True)
            return [m["name"] for m in ordered[:limit]]
        names: list[str] = []
        for folder in self.CATEGORY_DIRS.values():
            for p in folder.glob("*.json"):
                ent = EntityState.model_validate_json(p.read_text(encoding="utf-8"))
                names.append(ent.name)
        return names[:limit]

    # --- Power Ladder & Realm Physics Registry ---
    def update_power_ladder(
        self,
        realm_or_system: str,
        ranks: list[str] | str,
        rules: list[str] | str | None = None,
    ) -> None:
        """Persist ordered cultivation/power ranks per realm or multiverse system (fuzzy-merged to avoid explosion)."""
        data: dict[str, dict[str, Any]] = dict(self._read_json_cached(POWER_LADDER_PATH, {}))
        raw_key = str(realm_or_system or "").strip() or "Multiverse Core"
        # Canonicalize against existing system keys by case-insensitive match or high token overlap
        key = raw_key
        raw_low = raw_key.lower()
        raw_toks = _content_token_set(raw_key)
        for existing_k in data.keys():
            if existing_k.lower() == raw_low:
                key = existing_k
                break
            if raw_toks and _jaccard_similarity(raw_toks, _content_token_set(existing_k)) >= 0.75:
                key = existing_k
                break
        entry = data.setdefault(key, {"ranks": [], "rules": []})
        entry["ranks"] = _coerce_str_list(entry.get("ranks"))
        entry["rules"] = _coerce_str_list(entry.get("rules"))
        ranks_low = {x.lower() for x in entry["ranks"]}
        for rs in _coerce_str_list(ranks):
            if rs.lower() not in ranks_low:
                entry["ranks"].append(rs)
                ranks_low.add(rs.lower())
        rules_low = {x.lower() for x in entry["rules"]}
        for rls in _coerce_str_list(rules):
            if rls.lower() not in rules_low:
                entry["rules"].append(rls)
                rules_low.add(rls.lower())
        _atomic_write_json(POWER_LADDER_PATH, data)
        self._invalidate_cache(POWER_LADDER_PATH)

    def get_power_ladder_text(
        self,
        active_entities: list[str] | None = None,
        query: str = "",
        max_chars: int | None = None,
    ) -> str:
        """Return power-scaling systems, relevance-ranked and bounded when max_chars is specified."""
        data = self._read_json_cached(POWER_LADDER_PATH, {})
        if not isinstance(data, dict) or not data:
            return ""
        q_toks = _content_token_set(" ".join(_coerce_str_list(active_entities)) + " " + (query or ""))
        core_hints = (
            "time", "magic", "mage", "circle", "god", "divine", "aspect", "dragon",
            "soul", "multiverse", "bounds", "post-aspectual", "toon", "dao",
            "cultivation", "tribunal", "equation", "swarm", "hive", "narrative",
            "retcon", "digital",
        )
        scored: list[tuple[float, str]] = []
        for sys_name, info in data.items():
            if not isinstance(info, dict):
                continue
            ranks_list = _coerce_str_list(info.get("ranks"))
            rules_list = _coerce_str_list(info.get("rules"))
            ranks = " -> ".join(f"[{i+1}] {r}" for i, r in enumerate(ranks_list[:12]))
            rules = "; ".join(rules_list[:4])
            line = f"- **{sys_name}**: {ranks or '(unranked)'}" + (f" | Rules: {rules}" if rules else "")
            if q_toks or max_chars is not None:
                l_toks = _content_token_set(f"{sys_name} {ranks} {rules}")
                overlap = len(q_toks & l_toks)
                core_bonus = 0.5 if any(h in sys_name.lower() for h in core_hints) else 0.0
                richness = min(1.0, len(ranks_list) * 0.15)
                score = overlap * 3.0 + core_bonus + richness
            else:
                score = 1.0
            scored.append((score, line))
        if q_toks or max_chars is not None:
            scored.sort(key=lambda x: x[0], reverse=True)
        out: list[str] = []
        used = 0
        for _, line in scored:
            if max_chars is not None and out and used + len(line) + 1 > max_chars:
                break
            out.append(line)
            used += len(line) + 1
        return "\n".join(out)

    def add_world_rules(self, rules: list[str] | str) -> int:
        """Append deduplicated world rules atomically (blocks near-duplicate bloat at 5,000ch scale)."""
        rules = _coerce_str_list(rules)
        if not rules:
            return 0
        existing = WORLD_RULES_PATH.read_text(encoding="utf-8") if WORLD_RULES_PATH.exists() else "# World & Multiverse Rules\n"
        existing_lines = [ln.strip() for ln in existing.splitlines() if ln.strip().startswith("-")]
        existing_low = {ln.lstrip("- ").strip().lower() for ln in existing_lines}
        existing_toks = [_content_token_set(ln) for ln in existing_lines[-400:]]
        new_lines: list[str] = []
        for r in rules:
            clean = str(r or "").strip().lstrip("- ").strip()
            if not clean or len(clean) < 12:
                continue
            clow = clean.lower()
            if clow in existing_low:
                continue
            rtoks = _content_token_set(clean)
            if rtoks and any(_jaccard_similarity(rtoks, et) >= 0.80 for et in existing_toks):
                continue
            new_lines.append(f"- {clean}")
            existing_low.add(clow)
            existing_toks.append(rtoks)
        if new_lines:
            _atomic_write_text(WORLD_RULES_PATH, existing.rstrip() + "\n" + "\n".join(new_lines) + "\n")
            self._invalidate_cache(WORLD_RULES_PATH)
        return len(new_lines)

    def get_relevant_world_rules(
        self,
        active_entities: list[str] | None = None,
        query: str = "",
        max_chars: int = MAX_WORLD_RULES_CHARS_CLOUD,
    ) -> str:
        """Select top relevance-scored world rules within max_chars instead of dumping 130KB+ raw text."""
        if not WORLD_RULES_PATH.exists():
            return ""
        raw = WORLD_RULES_PATH.read_text(encoding="utf-8").strip()
        if len(raw) <= max_chars:
            return raw
        lines = [ln.strip() for ln in raw.splitlines() if ln.strip() and not ln.strip().startswith("#")]
        if not lines:
            return raw[:max_chars]
        q_toks = _content_token_set(" ".join(active_entities or []) + " " + (query or ""))
        total = len(lines)
        scored: list[tuple[float, int, str]] = []
        for idx, ln in enumerate(lines):
            ltoks = _content_token_set(ln)
            overlap = len(q_toks & ltoks) if q_toks else 0
            # Mild recency bonus + preference for concise high-signal rules
            recency = (idx / max(1, total)) * 0.6
            scored.append((overlap * 3.0 + recency, idx, ln))
        scored.sort(key=lambda x: x[0], reverse=True)
        picked: list[tuple[int, str]] = []
        used = 0
        for _, idx, ln in scored:
            if picked and used + len(ln) + 1 > max_chars:
                continue
            if not picked and len(ln) > max_chars:
                picked.append((idx, ln[:max_chars]))
                break
            picked.append((idx, ln))
            used += len(ln) + 1
            if used >= max_chars - 60:
                break
        picked.sort(key=lambda x: x[0])
        return "\n".join(ln for _, ln in picked)

    # --- Indexed SQLite FTS5 Okapi BM25 Episodic Search across 5,000+ chapters ---
    def _ensure_summary_fts(self, conn: sqlite3.Connection) -> bool:
        try:
            conn.execute(
                """CREATE VIRTUAL TABLE IF NOT EXISTS chapter_summaries_fts
                USING fts5(chapter UNINDEXED, summary, tokenize='porter unicode61')"""
            )
            conn.execute(
                """CREATE TABLE IF NOT EXISTS chapter_summaries_meta (
                    chapter INTEGER PRIMARY KEY,
                    mtime REAL NOT NULL
                )"""
            )
            return True
        except sqlite3.OperationalError:
            return False

    def _sync_summary_fts(self, conn: sqlite3.Connection) -> None:
        """Incrementally sync any new/modified chapter summary .md files into SQLite FTS5."""
        existing = {
            int(row[0]): float(row[1])
            for row in conn.execute("SELECT chapter, mtime FROM chapter_summaries_meta").fetchall()
        }
        to_upsert: list[tuple[int, float, str]] = []
        for p in CHAPTER_SUMMARIES_DIR.glob("ch_*.md"):
            m = re.match(r"ch_(\d+)\.md$", p.name)
            if not m:
                continue
            ch_num = int(m.group(1))
            mtime = p.stat().st_mtime
            if existing.get(ch_num) != mtime:
                txt = p.read_text(encoding="utf-8", errors="replace").strip()
                if txt:
                    to_upsert.append((ch_num, mtime, txt))
        if to_upsert:
            with conn:
                for ch_num, mtime, txt in to_upsert:
                    conn.execute("DELETE FROM chapter_summaries_fts WHERE chapter = ?", (ch_num,))
                    conn.execute(
                        "INSERT INTO chapter_summaries_fts (chapter, summary) VALUES (?, ?)",
                        (ch_num, txt),
                    )
                    conn.execute(
                        "INSERT OR REPLACE INTO chapter_summaries_meta (chapter, mtime) VALUES (?, ?)",
                        (ch_num, mtime),
                    )

    def search_episodic_bm25(
        self,
        query: str,
        exclude_recent_from: int = 0,
        top_k: int = 5,
    ) -> list[str]:
        """Search all older chapter summaries with SQLite FTS5 BM25 (O(log N), <10ms at 5,000ch)."""
        q_tokens = list(dict.fromkeys(_tokenize_bm25(query)))[:24]
        if not q_tokens:
            return []

        # Fast path: SQLite FTS5 BM25
        conn = self._ensure_canon_ledger_db()
        try:
            if self._ensure_summary_fts(conn):
                self._sync_summary_fts(conn)
                fts_query = " OR ".join(f'"{t}"' for t in q_tokens)
                if exclude_recent_from:
                    rows = conn.execute(
                        """SELECT chapter, summary FROM chapter_summaries_fts
                        WHERE chapter_summaries_fts MATCH ? AND CAST(chapter AS INTEGER) < ?
                        ORDER BY bm25(chapter_summaries_fts)
                        LIMIT ?""",
                        (fts_query, int(exclude_recent_from), int(top_k)),
                    ).fetchall()
                else:
                    rows = conn.execute(
                        """SELECT chapter, summary FROM chapter_summaries_fts
                        WHERE chapter_summaries_fts MATCH ?
                        ORDER BY bm25(chapter_summaries_fts)
                        LIMIT ?""",
                        (fts_query, int(top_k)),
                    ).fetchall()
                return [f"- [Ch {int(ch)}] {txt}" for ch, txt in rows]
        except sqlite3.OperationalError:
            pass
        finally:
            conn.close()

        # Pure-Python fallback if FTS5 is unavailable
        docs: list[tuple[str, str, list[str]]] = []
        for p in sorted(CHAPTER_SUMMARIES_DIR.glob("ch_*.md")):
            m = re.match(r"ch_(\d+)\.md$", p.name)
            if not m:
                continue
            ch_num = int(m.group(1))
            if exclude_recent_from and ch_num >= exclude_recent_from:
                continue
            txt = p.read_text(encoding="utf-8").strip()
            toks = _tokenize_bm25(txt)
            if toks:
                docs.append((f"Ch {ch_num}", txt, toks))

        if not docs:
            return []

        N = len(docs)
        avgdl = sum(len(d[2]) for d in docs) / N
        df: Counter[str] = Counter()
        for _, _, toks in docs:
            for t in set(toks):
                df[t] += 1

        k1, b = 1.5, 0.75
        scored: list[tuple[float, str, str]] = []
        for label, txt, toks in docs:
            tf = Counter(toks)
            dl = len(toks)
            score = 0.0
            for qt in q_tokens:
                if qt not in tf:
                    continue
                idf = math.log((N - df[qt] + 0.5) / (df[qt] + 0.5) + 1.0)
                num = tf[qt] * (k1 + 1.0)
                den = tf[qt] + k1 * (1.0 - b + b * dl / avgdl)
                score += idf * (num / den)
            if score > 0:
                scored.append((score, label, txt))

        scored.sort(key=lambda x: x[0], reverse=True)
        return [f"- [{label}] {txt}" for _, label, txt in scored[:top_k]]

    # --- Hybrid Semantic Vector (TF-IDF + Char N-gram + SVD LSA) + BM25 RRF over Raw Chapters ---
    @staticmethod
    def _chunk_chapter_paragraphs(text: str, target_words: int = 280) -> list[str]:
        paras = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
        chunks: list[str] = []
        cur: list[str] = []
        cur_wc = 0
        for p in paras:
            if p.startswith("# "):
                continue
            wc = len(p.split())
            if cur and cur_wc + wc > target_words:
                chunks.append("\n\n".join(cur))
                cur = [p]
                cur_wc = wc
            else:
                cur.append(p)
                cur_wc += wc
        if cur:
            chunks.append("\n\n".join(cur))
        return chunks

    def _ensure_vector_db(self) -> sqlite3.Connection:
        VECTOR_INDEX_DB_PATH.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(VECTOR_INDEX_DB_PATH)
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS chapter_chunks (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                chapter INTEGER NOT NULL,
                chunk_idx INTEGER NOT NULL,
                text TEXT NOT NULL,
                vec BLOB,
                UNIQUE(chapter, chunk_idx)
            )
            """
        )
        try:
            conn.execute("ALTER TABLE chapter_chunks ADD COLUMN vec BLOB")
        except sqlite3.OperationalError:
            pass
        try:
            conn.execute(
                "CREATE VIRTUAL TABLE IF NOT EXISTS chapter_chunks_fts USING fts5(chunk_id UNINDEXED, chapter UNINDEXED, text)"
            )
        except sqlite3.OperationalError:
            pass
        return conn

    @staticmethod
    def _has_vector_fts(conn: sqlite3.Connection) -> bool:
        try:
            row = conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='chapter_chunks_fts'"
            ).fetchone()
            return row is not None
        except sqlite3.OperationalError:
            return False

    def _sync_vector_fts(self, conn: sqlite3.Connection) -> bool:
        if not self._has_vector_fts(conn):
            return False
        try:
            n_base = conn.execute("SELECT COUNT(*) FROM chapter_chunks").fetchone()[0]
            n_fts = conn.execute("SELECT COUNT(*) FROM chapter_chunks_fts").fetchone()[0]
            if n_base != n_fts:
                with conn:
                    conn.execute("DELETE FROM chapter_chunks_fts")
                    conn.execute(
                        "INSERT INTO chapter_chunks_fts (chunk_id, chapter, text) SELECT id, chapter, text FROM chapter_chunks"
                    )
            return True
        except sqlite3.OperationalError:
            return False

    _onnx_embedder: Any = None

    @classmethod
    def _get_onnx_embedder(cls) -> Any:
        """Lazy-load CPU ONNX BAAI/bge-small-en-v1.5 embedder (zero GPU VRAM)."""
        if cls._onnx_embedder is not None:
            return cls._onnx_embedder
        try:
            from fastembed import TextEmbedding

            cls._onnx_embedder = TextEmbedding(
                model_name="BAAI/bge-small-en-v1.5",
                providers=["CPUExecutionProvider"],
            )
            return cls._onnx_embedder
        except Exception:
            return None

    def _embed_texts_f16_blobs(self, texts: list[str]) -> list[bytes | None]:
        emb = self._get_onnx_embedder()
        if emb is None or not texts:
            return [None] * len(texts)
        vecs = list(emb.embed(texts, batch_size=32))
        out: list[bytes | None] = []
        for v in vecs:
            arr = np.asarray(v, dtype=np.float32)
            norm = float(np.linalg.norm(arr))
            if norm > 0:
                arr = arr / norm
            out.append(arr.astype(np.float16).tobytes())
        return out

    def index_chapter_vectors(self, chapter_num: int, text: str) -> int:
        """Store raw paragraph chunks + float16 ONNX embeddings into SQLite."""
        chunks = self._chunk_chapter_paragraphs(text)
        if not chunks:
            return 0
        blobs = self._embed_texts_f16_blobs(chunks)
        conn = self._ensure_vector_db()
        try:
            with conn:
                conn.execute("DELETE FROM chapter_chunks WHERE chapter = ?", (chapter_num,))
                conn.executemany(
                    "INSERT INTO chapter_chunks (chapter, chunk_idx, text, vec) VALUES (?, ?, ?, ?)",
                    [(chapter_num, idx, ck, blobs[idx]) for idx, ck in enumerate(chunks)],
                )
                if self._has_vector_fts(conn):
                    conn.execute("DELETE FROM chapter_chunks_fts WHERE chapter = ?", (chapter_num,))
                    conn.execute(
                        "INSERT INTO chapter_chunks_fts (chunk_id, chapter, text) "
                        "SELECT id, chapter, text FROM chapter_chunks WHERE chapter = ?",
                        (chapter_num,),
                    )
        finally:
            conn.close()
        return len(chunks)

    def rebuild_vector_index(self) -> int:
        """Index all existing raw chapters in chapters/ into the local SQLite ONNX vector corpus."""
        total = 0
        for p in sorted(CHAPTERS_DIR.glob("ch_*.md")):
            m = re.match(r"ch_(\d+)\.md$", p.name)
            if not m:
                continue
            ch_num = int(m.group(1))
            total += self.index_chapter_vectors(ch_num, p.read_text(encoding="utf-8", errors="replace"))
        return total

    def search_hybrid_rag(
        self,
        query: str,
        exclude_recent_from: int = 0,
        top_k: int = 4,
    ) -> list[str]:
        """Hybrid CPU ONNX Dense Vector (bge-small) + BM25 RRF over raw chunks (TF-IDF/SVD fallback)."""
        if not query.strip() or not VECTOR_INDEX_DB_PATH.exists():
            return []
        conn = self._ensure_vector_db()
        try:
            if exclude_recent_from:
                total_rows = conn.execute(
                    "SELECT COUNT(*) FROM chapter_chunks WHERE chapter < ?",
                    (exclude_recent_from,),
                ).fetchone()[0]
            else:
                total_rows = conn.execute("SELECT COUNT(*) FROM chapter_chunks").fetchone()[0]

            rows = []
            # O(log N) FTS5 pre-filter for large corpora (>400 chunks) so 5,000-chapter RAG stays fast
            if total_rows > 400 and self._sync_vector_fts(conn):
                q_toks = [re.sub(r"[^a-z0-9]", "", t) for t in _tokenize_bm25(query)]
                q_toks = [t for t in q_toks if len(t) >= 2][:16]
                if q_toks:
                    fts_query = " OR ".join(f'"{t}"' for t in dict.fromkeys(q_toks))
                    try:
                        if exclude_recent_from:
                            rows = conn.execute(
                                "SELECT c.id, c.chapter, c.chunk_idx, c.text, c.vec "
                                "FROM chapter_chunks_fts f JOIN chapter_chunks c ON c.id = f.chunk_id "
                                "WHERE chapter_chunks_fts MATCH ? AND c.chapter < ? "
                                "ORDER BY bm25(chapter_chunks_fts) LIMIT 160",
                                (fts_query, exclude_recent_from),
                            ).fetchall()
                        else:
                            rows = conn.execute(
                                "SELECT c.id, c.chapter, c.chunk_idx, c.text, c.vec "
                                "FROM chapter_chunks_fts f JOIN chapter_chunks c ON c.id = f.chunk_id "
                                "WHERE chapter_chunks_fts MATCH ? "
                                "ORDER BY bm25(chapter_chunks_fts) LIMIT 160",
                                (fts_query,),
                            ).fetchall()
                    except sqlite3.OperationalError:
                        rows = []
            if not rows:
                if exclude_recent_from:
                    rows = conn.execute(
                        "SELECT id, chapter, chunk_idx, text, vec FROM chapter_chunks WHERE chapter < ? ORDER BY chapter, chunk_idx",
                        (exclude_recent_from,),
                    ).fetchall()
                else:
                    rows = conn.execute(
                        "SELECT id, chapter, chunk_idx, text, vec FROM chapter_chunks ORDER BY chapter, chunk_idx"
                    ).fetchall()
        finally:
            conn.close()

        if not rows:
            return []

        texts = [r[3] for r in rows]
        n_docs = len(texts)

        emb = self._get_onnx_embedder()
        sem_scores: np.ndarray | None = None
        if emb is not None:
            missing_indices = [i for i, r in enumerate(rows) if r[4] is None]
            if missing_indices:
                missing_texts = [texts[i] for i in missing_indices]
                new_blobs = self._embed_texts_f16_blobs(missing_texts)
                conn = self._ensure_vector_db()
                try:
                    with conn:
                        conn.executemany(
                            "UPDATE chapter_chunks SET vec = ? WHERE id = ?",
                            [(new_blobs[j], rows[idx][0]) for j, idx in enumerate(missing_indices) if new_blobs[j] is not None],
                        )
                finally:
                    conn.close()
                for j, idx in enumerate(missing_indices):
                    r = rows[idx]
                    rows[idx] = (r[0], r[1], r[2], r[3], new_blobs[j])

            if all(r[4] is not None for r in rows):
                q_arr = np.asarray(list(emb.embed([query]))[0], dtype=np.float32)
                q_norm = float(np.linalg.norm(q_arr))
                if q_norm > 0:
                    q_arr = q_arr / q_norm
                doc_mat = np.vstack([np.frombuffer(r[4], dtype=np.float16).astype(np.float32) for r in rows])
                sem_scores = (doc_mat @ q_arr).ravel()

        if sem_scores is None:
            if _HAS_SKLEARN and TfidfVectorizer is not None and TruncatedSVD is not None and normalize is not None:
                word_vec = TfidfVectorizer(ngram_range=(1, 2), max_features=12000, sublinear_tf=True)
                w_mat = word_vec.fit_transform(texts)
                q_w = word_vec.transform([query])
                w_scores = (w_mat @ q_w.T).toarray().ravel()

                char_vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), max_features=15000, sublinear_tf=True)
                c_mat = char_vec.fit_transform(texts)
                q_c = char_vec.transform([query])
                c_scores = (c_mat @ q_c.T).toarray().ravel()

                svd_scores = np.zeros(n_docs, dtype=float)
                n_comp = min(128, w_mat.shape[0] - 1, w_mat.shape[1] - 1)
                if n_comp >= 8:
                    svd = TruncatedSVD(n_components=n_comp, random_state=42)
                    doc_emb = normalize(svd.fit_transform(w_mat))
                    q_emb = normalize(svd.transform(q_w))
                    svd_scores = (doc_emb @ q_emb.T).ravel()

                sem_scores = 0.45 * w_scores + 0.30 * c_scores + 0.25 * svd_scores
            else:
                mat = _numpy_tfidf_matrix(texts + [query], max_features=8000)
                sem_scores = (mat[:-1] @ mat[-1]).ravel()

        q_tokens = _tokenize_bm25(query)
        bm25_scores = np.zeros(n_docs, dtype=float)
        if q_tokens:
            doc_toks = [_tokenize_bm25(t) for t in texts]
            avgdl = (sum(len(dt) for dt in doc_toks) / n_docs) or 1.0
            df: Counter[str] = Counter()
            for dt in doc_toks:
                for tok in set(dt):
                    df[tok] += 1
            k1, b = 1.5, 0.75
            for idx, dt in enumerate(doc_toks):
                tf = Counter(dt)
                dl = len(dt) or 1
                sc = 0.0
                for qt in q_tokens:
                    if qt not in tf:
                        continue
                    idf = math.log((n_docs - df[qt] + 0.5) / (df[qt] + 0.5) + 1.0)
                    f = tf[qt]
                    sc += idf * (f * (k1 + 1)) / (f + k1 * (1 - b + b * dl / avgdl))
                bm25_scores[idx] = sc

        sem_order = np.argsort(-sem_scores)
        bm25_order = np.argsort(-bm25_scores)
        rrf = np.zeros(n_docs, dtype=float)
        for rank, doc_idx in enumerate(sem_order):
            if sem_scores[doc_idx] > 0:
                rrf[doc_idx] += 1.0 / (60.0 + rank)
        for rank, doc_idx in enumerate(bm25_order):
            if bm25_scores[doc_idx] > 0:
                rrf[doc_idx] += 1.0 / (60.0 + rank)

        top_indices = np.argsort(-rrf)[:top_k]
        out: list[str] = []
        for idx in top_indices:
            if rrf[idx] <= 0:
                continue
            ch, ck_idx, txt = rows[int(idx)][1], rows[int(idx)][2], rows[int(idx)][3]
            excerpt = re.sub(r"\s+", " ", txt).strip()[:750]
            out.append(f"- [Ch {ch} §{ck_idx + 1}] {excerpt}")
        return out

    # --- Open Threads, Arc Plans, Volumes, Timeline, Anti-Loop & N-gram Guard ---
    def add_open_threads(self, threads: list[dict[str, Any]]) -> None:
        """Upsert plot threads with fuzzy token-Jaccard matching so resolutions actually close open threads."""
        existing: list[dict[str, Any]] = list(self._read_json_cached(OPEN_THREADS_PATH, []))
        titles = {str(t.get("thread", "")).strip().lower(): t for t in existing}
        token_index: list[tuple[set[str], dict[str, Any]]] = [
            (_content_token_set(str(t.get("thread", ""))), t) for t in existing
        ]
        for t in threads:
            if not isinstance(t, dict):
                continue
            raw_text = str(t.get("thread", "")).strip()
            key = raw_text.lower()
            if not key:
                continue
            if key in titles:
                titles[key].update(t)
                continue
            # Fuzzy match against existing threads (especially open ones when resolving)
            new_toks = _content_token_set(raw_text)
            is_resolving = str(t.get("status", "open")).strip().lower() != "open"
            threshold = 0.45 if is_resolving else 0.65
            best_sim = 0.0
            best_target: dict[str, Any] | None = None
            for old_toks, old_entry in token_index:
                if is_resolving and old_entry.get("status", "open") != "open":
                    continue
                sim = _jaccard_similarity(new_toks, old_toks)
                if sim > best_sim:
                    best_sim = sim
                    best_target = old_entry
            if best_target is not None and best_sim >= threshold:
                best_target["status"] = t.get("status", best_target.get("status", "open"))
                if t.get("chapter"):
                    best_target["last_updated_chapter"] = t["chapter"]
                if is_resolving:
                    best_target["resolution_note"] = raw_text[:260]
                else:
                    best_target["thread"] = raw_text
            else:
                entry = dict(t)
                entry.setdefault("status", "open")
                existing.append(entry)
                titles[key] = entry
                token_index.append((new_toks, entry))
        _atomic_write_json(OPEN_THREADS_PATH, existing)
        self._invalidate_cache(OPEN_THREADS_PATH)

    def get_open_threads_text(self, limit: int = 15, active_entities: list[str] | None = None) -> str:
        """Surface both recent open threads AND old threads matching active entities/realms."""
        if not OPEN_THREADS_PATH.exists():
            return "(none recorded yet)"
        threads = self._read_json_cached(OPEN_THREADS_PATH, [])
        active = [t for t in threads if t.get("status", "open") == "open"]
        if not active:
            return "(none)"
        selected: list[dict[str, Any]] = []
        seen_keys: set[str] = set()
        # Surface overdue/active major_mystery foreshadowing seeds first so long-range arcs pay off
        for t in active:
            if str(t.get("tier", "tactical")).strip().lower() == "major_mystery" and t.get("dormant_flagged"):
                txt = t.get("thread", "").lower()
                if txt not in seen_keys:
                    selected.append(t)
                    seen_keys.add(txt)
        if active_entities:
            terms = [e.strip().lower() for e in active_entities if e.strip()]
            for t in active:
                txt = t.get("thread", "").lower()
                if txt not in seen_keys and any(term in txt for term in terms):
                    selected.append(t)
                    seen_keys.add(txt)
        for t in active:
            if str(t.get("tier", "tactical")).strip().lower() == "major_mystery":
                txt = t.get("thread", "").lower()
                if txt not in seen_keys and len(selected) < limit:
                    selected.append(t)
                    seen_keys.add(txt)
        for t in reversed(active):
            txt = t.get("thread", "").lower()
            if txt not in seen_keys:
                selected.append(t)
                seen_keys.add(txt)
            if len(selected) >= limit:
                break
        selected = selected[:limit]
        lines = []
        for t in selected:
            is_major = str(t.get("tier", "tactical")).strip().lower() == "major_mystery"
            if is_major and t.get("dormant_flagged"):
                tag = " [MAJOR MYSTERY >200ch - PAY OFF]"
            elif is_major:
                tag = " [MAJOR MYSTERY]"
            elif t.get("dormant_flagged"):
                tag = " [DORMANT >200ch - PAY OFF OR CLOSE]"
            else:
                tag = ""
            lines.append(f"- [Ch {t.get('chapter', '?')}]{tag} {t.get('thread')}")
        return "\n".join(lines)

    # --- Rank 4: Event-Sourced State Diffs + Epistemic Persona Matrix ---
    def validate_and_apply_state_patch(self, patch: ChapterStatePatch) -> list[str]:
        """Validate state transitions deterministically (dead-char/inventory/branch invariants) and log patch."""
        violations: list[str] = []
        applied_ops: list[StatePatchOp] = []

        for op in patch.ops:
            path = self._resolve_existing_path(op.entity, [], "character")
            if not path.exists():
                applied_ops.append(op)
                continue
            ent = EntityState.model_validate_json(path.read_text(encoding="utf-8"))

            # Zero-LLM invariant 1: dead character cannot move or acquire buffs unless BRANCH/REVIVE
            if ent.status.lower() == "dead" and op.op != "BRANCH":
                if not (op.field == "status" and op.value.lower() in ("active", "revived")):
                    violations.append(
                        f"Invariant blocked [{op.entity}.{op.field}={op.value}]: entity status is dead (use BRANCH/status=active for timeline reset)."
                    )
                    continue

            # Zero-LLM invariant 2: non-empty scalar assignment + inventory ownership check on REVOKE/SUPERSEDE
            if op.field in ("status", "location", "power_tier") and not (op.value or "").strip():
                violations.append(f"Invariant blocked [{op.entity}.{op.field}]: empty scalar transition.")
                continue
            if op.field == "inventory_or_abilities" and op.op in ("REVOKE", "SUPERSEDE") and patch.chapter > 0:
                owned = {x.strip().lower() for x in ent.inventory_or_abilities}
                target_item = (op.value if op.op == "REVOKE" else op.replaces_value).strip().lower()
                if owned and target_item and not any(target_item in o or o in target_item for o in owned):
                    violations.append(
                        f"Invariant blocked [{op.entity} {op.op} '{target_item}']: item/ability not owned in inventory."
                    )
                    continue

            if op.field in ("status", "location", "power_tier"):
                setattr(ent, op.field, op.value)
            elif op.field in ("inventory_or_abilities", "active_status_effects", "soul_bound_traits", "known_secrets"):
                lst: list[str] = list(getattr(ent, op.field))
                if op.op == "REVOKE":
                    target_low = op.value.strip().lower()
                    lst = [x for x in lst if x.strip().lower() != target_low]
                elif op.op == "SUPERSEDE":
                    rep_low = op.replaces_value.strip().lower()
                    lst = [x for x in lst if x.strip().lower() != rep_low]
                    if op.value and op.value not in lst:
                        lst.append(op.value)
                else:  # ADD / BRANCH
                    if op.value and op.value not in lst:
                        lst.append(op.value)
                setattr(ent, op.field, lst)

            if op.op == "BRANCH" and op.scope == "branch_local":
                ent.world_line_id = patch.world_line_id
            ent.last_updated_chapter = patch.chapter
            path.write_text(ent.model_dump_json(indent=2), encoding="utf-8")
            applied_ops.append(op)

        if applied_ops:
            STATE_PATCHES_PATH.parent.mkdir(parents=True, exist_ok=True)
            logged = ChapterStatePatch(
                chapter=patch.chapter,
                world_line_id=patch.world_line_id,
                mc_loop_index=patch.mc_loop_index,
                mc_subjective_clock=patch.mc_subjective_clock,
                ops=applied_ops,
            )
            with STATE_PATCHES_PATH.open("a", encoding="utf-8") as fh:
                fh.write(logged.model_dump_json() + "\n")
        return violations

    def record_epistemic_link(
        self,
        observer: str,
        persona: str,
        believed_identity: str,
        confidence: float = 1.0,
        chapter: int = 0,
    ) -> None:
        """Record what an observer character believes a masked/hidden persona's identity is."""
        obs = observer.strip()
        pers = persona.strip()
        if not obs or not pers:
            return
        data: dict[str, dict[str, Any]] = {}
        if EPISTEMIC_LINKS_PATH.exists():
            try:
                data = json.loads(EPISTEMIC_LINKS_PATH.read_text(encoding="utf-8"))
            except Exception:
                data = {}
        key = f"{obs.lower()}::{pers.lower()}"
        data[key] = {
            "observer": obs,
            "persona": pers,
            "believed_identity": believed_identity.strip(),
            "confidence": round(float(confidence), 2),
            "ch_learned": chapter,
        }
        _atomic_write_json(EPISTEMIC_LINKS_PATH, data)
        self._invalidate_cache(EPISTEMIC_LINKS_PATH)

    def get_epistemic_view_text(self, active_entities: list[str]) -> str:
        """Return observer-scoped persona beliefs so masked identities do not leak omnisciently."""
        if not EPISTEMIC_LINKS_PATH.exists():
            return ""
        try:
            data = json.loads(EPISTEMIC_LINKS_PATH.read_text(encoding="utf-8"))
        except Exception:
            return ""
        terms = {e.strip().lower() for e in active_entities if e.strip()}
        lines = []
        for entry in data.values():
            obs = entry.get("observer", "")
            pers = entry.get("persona", "")
            if not terms or obs.lower() in terms or pers.lower() in terms:
                lines.append(
                    f"- {obs} views [{pers}] as '{entry.get('believed_identity')}' "
                    f"(conf={entry.get('confidence', 1.0)}, since Ch {entry.get('ch_learned', '?')})"
                )
        return "\n".join(lines[:20])

    # --- Rank 5: Immutable Canon Law Ledger & Arc-End GC Consolidation ---
    def _ensure_canon_ledger_db(self) -> sqlite3.Connection:
        CANON_LEDGER_DB_PATH.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(CANON_LEDGER_DB_PATH))
        conn.execute(
            """CREATE TABLE IF NOT EXISTS canon_laws (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                category TEXT NOT NULL,
                entities_json TEXT NOT NULL,
                rule_text TEXT NOT NULL UNIQUE,
                source_chapter INTEGER NOT NULL
            )"""
        )
        conn.commit()
        return conn

    def add_canon_law(
        self,
        category: str,
        entities: list[str],
        rule_text: str,
        source_chapter: int,
    ) -> None:
        """Persist an immutable canon oath, power law, or timeline constraint (never lossy-summarized)."""
        rule = (rule_text or "").strip()
        if not rule:
            return
        conn = self._ensure_canon_ledger_db()
        try:
            conn.execute(
                "INSERT OR IGNORE INTO canon_laws (category, entities_json, rule_text, source_chapter) VALUES (?, ?, ?, ?)",
                (category.strip() or "world_law", json.dumps(_coerce_str_list(entities)), rule, source_chapter),
            )
            conn.commit()
        finally:
            conn.close()

    def query_canon_laws(self, active_entities: list[str], limit: int = 12) -> list[str]:
        """Retrieve exact un-summarized canon laws matching active entities or global timeline/world laws."""
        if not CANON_LEDGER_DB_PATH.exists():
            return []
        conn = self._ensure_canon_ledger_db()
        try:
            rows = conn.execute(
                "SELECT category, entities_json, rule_text, source_chapter FROM canon_laws ORDER BY source_chapter ASC"
            ).fetchall()
        finally:
            conn.close()
        terms = [e.strip().lower() for e in active_entities if e.strip()]
        matched: list[str] = []
        global_laws: list[str] = []
        for cat, ent_json, rule, ch in rows:
            ents = [x.lower() for x in json.loads(ent_json)]
            line = f"- [Ch {ch} | {cat}] {rule}"
            if any(t in ents or t in rule.lower() for t in terms):
                matched.append(line)
            elif cat in ("timeline_rule", "world_law", "power_law"):
                global_laws.append(line)
        combined = matched[:limit]
        for g in global_laws:
            if len(combined) >= limit:
                break
            if g not in combined:
                combined.append(g)
        return combined

    def consolidate_arc_memory(
        self,
        current_chapter: int,
        dormant_ttl: int = 200,
        archive_age: int = THREAD_ARCHIVE_AGE_CHAPTERS,
        max_active_threads: int = MAX_OPEN_THREADS_ACTIVE,
        edge_archive_age: int = EDGE_ARCHIVE_AGE_CHAPTERS,
    ) -> dict[str, int]:
        """Arc-end GC job: flag dormant threads, archive resolved/stale threads & old superseded graph edges."""
        flagged_threads = 0
        archived_threads = 0
        if OPEN_THREADS_PATH.exists():
            threads = list(self._read_json_cached(OPEN_THREADS_PATH, []))
            kept: list[dict[str, Any]] = []
            to_archive: list[dict[str, Any]] = []
            for t in threads:
                status = str(t.get("status", "open")).strip().lower()
                ch = int(t.get("last_updated_chapter") or t.get("chapter") or current_chapter)
                age = current_chapter - ch
                if status != "open":
                    t["archived_at_chapter"] = current_chapter
                    to_archive.append(t)
                    continue
                is_major = str(t.get("tier", "tactical")).strip().lower() == "major_mystery"
                if age >= archive_age and not is_major:
                    t["status"] = "archived_dormant"
                    t["archived_at_chapter"] = current_chapter
                    to_archive.append(t)
                    continue
                if age >= dormant_ttl and not t.get("dormant_flagged"):
                    t["dormant_flagged"] = True
                    flagged_threads += 1
                kept.append(t)

            # Enforce hard cap on tactical threads while preserving open major_mystery seeds
            if len(kept) > max_active_threads:
                majors = [x for x in kept if str(x.get("tier", "tactical")).strip().lower() == "major_mystery"]
                tacticals = [x for x in kept if str(x.get("tier", "tactical")).strip().lower() != "major_mystery"]
                tacticals.sort(key=lambda x: int(x.get("last_updated_chapter") or x.get("chapter") or 0))
                tactical_cap = max(0, max_active_threads - len(majors))
                if len(tacticals) > tactical_cap:
                    overflow = tacticals[: len(tacticals) - tactical_cap]
                    tacticals = tacticals[len(tacticals) - tactical_cap :]
                    for ov in overflow:
                        ov["status"] = "archived_overflow"
                        ov["archived_at_chapter"] = current_chapter
                        to_archive.append(ov)
                kept = majors + tacticals

            if to_archive:
                ARCHIVED_THREADS_PATH.parent.mkdir(parents=True, exist_ok=True)
                with ARCHIVED_THREADS_PATH.open("a", encoding="utf-8") as fh:
                    for item in to_archive:
                        fh.write(json.dumps(item, ensure_ascii=False) + "\n")
                archived_threads = len(to_archive)

            if flagged_threads or archived_threads:
                _atomic_write_json(OPEN_THREADS_PATH, kept)
                self._invalidate_cache(OPEN_THREADS_PATH)

        pruned_edges = 0
        archived_edge_rows: list[dict[str, Any]] = []
        to_remove: list[tuple[Any, Any, Any]] = []
        for u, v, k, d in self.graph.graph.edges(keys=True, data=True):
            until_ch = d.get("valid_until_ch")
            if until_ch is not None and (current_chapter - int(until_ch)) > edge_archive_age:
                to_remove.append((u, v, k))
                archived_edge_rows.append({"source": u, "target": v, "archived_at_chapter": current_chapter, **d})
        for u, v, k in to_remove:
            self.graph.graph.remove_edge(u, v, key=k)
            pruned_edges += 1
        if archived_edge_rows:
            ARCHIVED_GRAPH_EDGES_PATH.parent.mkdir(parents=True, exist_ok=True)
            with ARCHIVED_GRAPH_EDGES_PATH.open("a", encoding="utf-8") as fh:
                for row in archived_edge_rows:
                    fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        if pruned_edges:
            self.graph.save()
        archived_timeline = 0
        if TIMELINE_PATH.exists():
            tl_all = list(self._read_json_cached(TIMELINE_PATH, []))
            if len(tl_all) > MAX_TIMELINE_HOT_EVENTS:
                tl_all.sort(key=lambda x: int(x.get("chapter", 0) or 0))
                tl_old = tl_all[: len(tl_all) - MAX_TIMELINE_HOT_EVENTS]
                tl_hot = tl_all[len(tl_all) - MAX_TIMELINE_HOT_EVENTS :]
                ARCHIVED_TIMELINE_PATH.parent.mkdir(parents=True, exist_ok=True)
                with ARCHIVED_TIMELINE_PATH.open("a", encoding="utf-8") as fh:
                    for row in tl_old:
                        fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                _atomic_write_json(TIMELINE_PATH, tl_hot)
                self._invalidate_cache(TIMELINE_PATH)
                archived_timeline = len(tl_old)
        ladder_stats = self.consolidate_power_ladder() if current_chapter % 100 == 0 else {"merged_systems": 0, "pruned_rules": 0}
        return {
            "flagged_dormant_threads": flagged_threads,
            "archived_threads": archived_threads,
            "pruned_stale_edges": pruned_edges,
            "archived_timeline_events": archived_timeline,
            **ladder_stats,
        }

    def consolidate_power_ladder(self, max_systems: int = 80) -> dict[str, int]:
        """Deduplicate near-identical power-ladder systems and strip malformed/short rules."""
        data: dict[str, dict[str, Any]] = dict(self._read_json_cached(POWER_LADDER_PATH, {}))
        if not data:
            return {"merged_systems": 0, "pruned_rules": 0}
        pruned_rules = 0
        cleaned: dict[str, dict[str, Any]] = {}
        for k, v in data.items():
            ranks = [r for r in _coerce_str_list((v or {}).get("ranks")) if len(r) >= 3]
            raw_rules = _coerce_str_list((v or {}).get("rules"))
            good_rules: list[str] = []
            seen_r: set[str] = set()
            for r in raw_rules:
                if len(r) < 8 or r.lower() in seen_r:
                    pruned_rules += 1
                    continue
                seen_r.add(r.lower())
                good_rules.append(r)
            cleaned[k] = {"ranks": ranks, "rules": good_rules}

        merged_systems = 0
        out: dict[str, dict[str, Any]] = {}
        for k, v in cleaned.items():
            k_norm = re.sub(r"'s\b", "", k.lower())
            k_tokens = set(re.findall(r"[a-z0-9]{2,}", k_norm)) - {"the", "of", "and", "or", "tier", "power", "system", "structure", "hierarchy"}
            target_key = None
            if k_tokens:
                for ek in out:
                    ek_norm = re.sub(r"'s\b", "", ek.lower())
                    ek_tokens = set(re.findall(r"[a-z0-9]{2,}", ek_norm)) - {"the", "of", "and", "or", "tier", "power", "system", "structure", "hierarchy"}
                    if not ek_tokens:
                        continue
                    jacc = len(k_tokens & ek_tokens) / max(1, len(k_tokens | ek_tokens))
                    if jacc >= 0.72:
                        target_key = ek
                        break
            if target_key is None:
                out[k] = v
            else:
                merged_systems += 1
                dst = out[target_key]
                for r in v["ranks"]:
                    if r not in dst["ranks"]:
                        dst["ranks"].append(r)
                for r in v["rules"]:
                    if r not in dst["rules"]:
                        dst["rules"].append(r)

        if len(out) > max_systems:
            ranked = sorted(out.items(), key=lambda kv: len(kv[1]["ranks"]) + len(kv[1]["rules"]), reverse=True)
            out = dict(ranked[:max_systems])

        if merged_systems or pruned_rules or len(out) != len(data):
            _atomic_write_json(POWER_LADDER_PATH, out)
            self._invalidate_cache(POWER_LADDER_PATH)
        return {"merged_systems": merged_systems, "pruned_rules": pruned_rules}

    def get_arc_plan(self, chapter_num: int) -> str:
        arc_idx = self.get_or_assign_arc_schedule(chapter_num)["arc_idx"]
        p = ARC_PLANS_DIR / f"arc_{arc_idx:03d}_plan.md"
        return p.read_text(encoding="utf-8").strip() if p.exists() else ""

    def save_arc_plan(self, arc_idx: int, text: str) -> None:
        p = ARC_PLANS_DIR / f"arc_{arc_idx:03d}_plan.md"
        p.write_text(text.strip() + "\n", encoding="utf-8")

    def get_relevant_arc_summaries(self, active_entities: list[str], recent_count: int = 2) -> str:
        """Return latest N arc summaries PLUS any older arc summaries mentioning active entities/realms."""
        arc_files = sorted(ARC_SUMMARIES_DIR.glob("arc_*.md"))
        if not arc_files:
            return ""
        chosen: list[Path] = list(arc_files[-recent_count:])
        terms = [e.strip().lower() for e in active_entities if len(e.strip()) >= 3]
        if terms:
            for p in arc_files[:-recent_count]:
                text_lower = p.read_text(encoding="utf-8").lower()
                if any(t in text_lower for t in terms):
                    chosen.insert(0, p)
                if len(chosen) >= recent_count + 2:
                    break
        return "\n\n".join(p.read_text(encoding="utf-8").strip() for p in chosen)

    def get_relevant_volume_summaries(self, active_entities: list[str], recent_count: int = 1) -> str:
        """Return latest 400-chapter Volume summary plus older matching Volume summaries."""
        vol_files = sorted(VOLUME_SUMMARIES_DIR.glob("vol_*.md"))
        if not vol_files:
            return ""
        chosen: list[Path] = list(vol_files[-recent_count:])
        terms = [e.strip().lower() for e in active_entities if len(e.strip()) >= 3]
        if terms:
            for p in vol_files[:-recent_count]:
                if any(t in p.read_text(encoding="utf-8").lower() for t in terms):
                    chosen.insert(0, p)
                if len(chosen) >= recent_count + 1:
                    break
        return "\n\n".join(p.read_text(encoding="utf-8").strip() for p in chosen)

    def record_chapter_pattern(
        self,
        chapter_num: int,
        pattern: str,
        scene_turn: str = "",
        pacing_mode: str = "",
    ) -> None:
        """Track recent conflict/plot patterns, scene turns, and pacing modes to prevent repetitive loops."""
        if not pattern.strip() and not scene_turn.strip() and not pacing_mode.strip():
            return
        items: list[dict[str, Any]] = [
            it for it in self._read_json_cached(RECENT_PATTERNS_PATH, [])
            if it.get("chapter") != chapter_num
        ]
        entry: dict[str, Any] = {"chapter": chapter_num, "pattern": pattern.strip()}
        if scene_turn.strip():
            entry["scene_turn"] = scene_turn.strip()
        if pacing_mode.strip():
            entry["pacing_mode"] = pacing_mode.strip()
        items.append(entry)
        items = items[-20:]
        _atomic_write_json(RECENT_PATTERNS_PATH, items)
        self._invalidate_cache(RECENT_PATTERNS_PATH)

    def recommend_pacing_mode(
        self,
        chapter_num: int,
        situation: dict[str, Any] | None = None,
    ) -> tuple[str, str]:
        """Pacing cadence valve: trigger a grounded decompression/character chapter after 3+ crisis chapters."""
        items = self._read_json_cached(RECENT_PATTERNS_PATH, []) if RECENT_PATTERNS_PATH.exists() else []
        recent = items[-4:]
        high_streak = 0
        for it in reversed(recent):
            pm = str(it.get("pacing_mode", "")).strip().lower()
            pat = str(it.get("pattern", "")).strip().lower()
            st = str(it.get("scene_turn", "")).strip().lower()
            if pm == "decompression" or any(k in pat for k in ("aftermath", "breather", "recovery", "quiet", "interlude", "scheming")):
                break
            if pm == "high_intensity" or st in ("escalation_rupture", "cliffhanger_ambush", "betrayal_snap", "costly_sacrifice") or pat:
                high_streak += 1
        just_resolved = bool(
            situation
            and str(situation.get("status", "")).strip().upper() == "RESOLVED"
            and int(situation.get("last_chapter", 0) or 0) == chapter_num - 1
        )
        if high_streak >= 3 or just_resolved:
            return (
                "decompression",
                "PACING CONTRAST (DECOMPRESSION / CHARACTER BREATHER): The last several chapters were non-stop high-stakes crisis. "
                "Make this chapter a grounded aftermath, quiet character interaction, political/tactical scheming, or interpersonal bond/friction scene—"
                "NO universe-ending barrier collapse or apocalyptic escalation. Let recent losses, curses, and relationships breathe on-page.",
            )
        return ("high_intensity", "")

    def get_recent_patterns_text(self, limit: int = 8) -> str:
        if not RECENT_PATTERNS_PATH.exists():
            return "(none yet)"
        items = self._read_json_cached(RECENT_PATTERNS_PATH, [])[-limit:]
        lines = []
        for i in items:
            st = f" [turn={i['scene_turn']}]" if i.get("scene_turn") else ""
            lines.append(f"- [Ch {i['chapter']}] {i['pattern']}{st}")
        return "\n".join(lines) or "(none yet)"

    def get_recent_scene_turns(self, limit: int = 4) -> list[str]:
        if not RECENT_PATTERNS_PATH.exists():
            return []
        items = self._read_json_cached(RECENT_PATTERNS_PATH, [])[-limit:]
        return [str(i["scene_turn"]) for i in items if i.get("scene_turn")]

    def get_repeated_trigrams(self, limit: int = 12) -> list[str]:
        """Return only genuinely repeated trigrams across recent chapters (never raw opener/closer words)."""
        if not RECENT_NGRAMS_PATH.exists():
            return []
        records = self._read_json_cached(RECENT_NGRAMS_PATH, [])
        counts: Counter[str] = Counter()
        for r in records:
            counts.update(r.get("trigrams", []))
        return [ng for ng, c in counts.most_common(limit) if c >= 2]

    def record_chapter_ngrams(self, chapter_num: int, text: str) -> None:
        """Store top recurring 3-grams and opening/closing lines to block cross-chapter slop repetition."""
        tokens = re.findall(r"[a-z']+", text.lower())
        trigrams = Counter(" ".join(tokens[i : i + 3]) for i in range(max(0, len(tokens) - 2)))
        common = [ng for ng, cnt in trigrams.most_common(40) if cnt >= 2]
        paras = [p.strip() for p in text.strip().split("\n\n") if p.strip() and not p.strip().startswith("#")]
        opening = paras[0][:180] if paras else ""
        closing = paras[-1][-180:] if paras else ""

        records: list[dict[str, Any]] = []
        if RECENT_NGRAMS_PATH.exists():
            records = json.loads(RECENT_NGRAMS_PATH.read_text(encoding="utf-8"))
        records = [r for r in records if r.get("chapter") != chapter_num]
        records.append({"chapter": chapter_num, "trigrams": common, "opening": opening, "closing": closing})
        records = records[-10:]
        _atomic_write_json(RECENT_NGRAMS_PATH, records)
        self._invalidate_cache(RECENT_NGRAMS_PATH)

    def get_cross_chapter_avoid_text(self) -> str:
        if not RECENT_NGRAMS_PATH.exists():
            return ""
        records = json.loads(RECENT_NGRAMS_PATH.read_text(encoding="utf-8"))
        counts: Counter[str] = Counter()
        for r in records:
            counts.update(r.get("trigrams", []))
        repeated = [ng for ng, c in counts.most_common(12) if c >= 2]
        hooks = [
            f"- Ch {r['chapter']} Open: \"{r.get('opening', '')[:130]}...\" | End: \"...{r.get('closing', '')[-90:]}\""
            for r in records[-6:]
        ]
        parts: list[str] = []
        if repeated:
            parts.append("Overused recent phrases to avoid: " + ", ".join(repeated))
        if hooks:
            parts.append(
                "Recent openers/endings from EARLIER chapters - you must NOT reuse, copy, or lightly rephrase "
                "any of these lines as your own opening or closing (they belong to previous chapters):\n"
                + "\n".join(hooks)
            )
        return "\n".join(parts)

    def add_timeline_events(self, events: list[dict[str, Any]]) -> None:
        """Append dual-axis chronological canon events (world_line_id + mc_loop_index) to lorebook/timeline.json."""
        existing: list[dict[str, Any]] = []
        if TIMELINE_PATH.exists():
            existing = json.loads(TIMELINE_PATH.read_text(encoding="utf-8"))
        seen = {(e.get("chapter"), e.get("world_line_id", "prime"), e.get("event", "").lower()) for e in existing}
        for ev in events:
            wl = str(ev.get("world_line_id") or "prime")
            key = (ev.get("chapter"), wl, ev.get("event", "").strip().lower())
            if key[2] and key not in seen:
                seen.add(key)
                ev.setdefault("world_line_id", wl)
                ev.setdefault("mc_loop_index", 0)
                existing.append(ev)
        existing.sort(key=lambda x: int(x.get("chapter", 0)))
        _atomic_write_json(TIMELINE_PATH, existing)
        self._invalidate_cache(TIMELINE_PATH)

    def get_recent_timeline_text(self, limit: int = 20) -> str:
        if not TIMELINE_PATH.exists():
            return "(none recorded yet)"
        events = self._read_json_cached(TIMELINE_PATH, [])[-limit:]
        lines = []
        for e in events:
            wl = e.get("world_line_id", "prime")
            loop = e.get("mc_loop_index", 0)
            subj = f" | Subj={e['mc_subjective_clock']}" if e.get("mc_subjective_clock") else ""
            lines.append(
                f"- [Ch {e.get('chapter', '?')} | WL={wl} | Loop={loop}{subj} | {e.get('in_world_time', '?')} | {e.get('realm', '?')}] {e.get('event')}"
            )
        return "\n".join(lines)

    def _load_arc_motifs(self) -> dict[str, Any]:
        if ARC_MOTIFS_PATH.exists():
            try:
                return json.loads(ARC_MOTIFS_PATH.read_text(encoding="utf-8"))
            except Exception:
                pass
        return {"arcs": [], "recent_motifs": []}

    def _save_arc_motifs(self, data: dict[str, Any]) -> None:
        _atomic_write_json(ARC_MOTIFS_PATH, data)
        self._invalidate_cache(ARC_MOTIFS_PATH)

    # --- Phase 1: Chapter Classification & Non-Narrative Auxiliary Cosmology Axioms ---
    def get_all_chapter_types(self) -> dict[str, dict[str, Any]]:
        if CHAPTER_TYPES_PATH.exists():
            try:
                return json.loads(CHAPTER_TYPES_PATH.read_text(encoding="utf-8"))
            except Exception:
                pass
        return {}

    def save_chapter_type(self, chapter_num: int, chapter_type: str, title: str = "") -> None:
        data = self.get_all_chapter_types()
        data[str(chapter_num)] = {"type": chapter_type, "title": title}
        _atomic_write_json(CHAPTER_TYPES_PATH, data)
        self._invalidate_cache(CHAPTER_TYPES_PATH)

    def get_chapter_type(self, chapter_num: int) -> str:
        entry = self.get_all_chapter_types().get(str(chapter_num))
        if isinstance(entry, dict) and entry.get("type"):
            return str(entry["type"])
        p = CHAPTERS_DIR / f"ch_{chapter_num:04d}.md"
        if p.exists():
            raw = p.read_text(encoding="utf-8", errors="replace")
            lines = raw.splitlines()
            title = lines[0][2:].strip() if lines and lines[0].startswith("# ") else p.stem
            body = "\n".join(lines[1:]) if lines and lines[0].startswith("# ") else raw
            return classify_chapter_type(title, body)
        return "MAXWELL_MAIN"

    def clear_cosmology_axioms(self) -> None:
        COSMOLOGY_AXIOMS_PATH.parent.mkdir(parents=True, exist_ok=True)
        COSMOLOGY_AXIOMS_PATH.write_text("[]\n", encoding="utf-8")

    def save_cosmology_axiom(self, source_chapter: int, title: str, axioms: list[str] | str) -> None:
        existing: list[dict[str, Any]] = []
        if COSMOLOGY_AXIOMS_PATH.exists():
            try:
                existing = json.loads(COSMOLOGY_AXIOMS_PATH.read_text(encoding="utf-8"))
            except Exception:
                existing = []
        seen = {a.get("axiom", "").strip().lower() for a in existing if isinstance(a, dict)}
        for clean in _coerce_str_list(axioms):
            if clean.lower() not in seen:
                seen.add(clean.lower())
                existing.append({"source_chapter": source_chapter, "title": title, "axiom": clean})
        _atomic_write_json(COSMOLOGY_AXIOMS_PATH, existing)
        self._invalidate_cache(COSMOLOGY_AXIOMS_PATH)

    def get_cosmology_axioms_text(
        self,
        limit: int = 12,
        query: str = "",
        max_chars: int | None = None,
    ) -> str:
        if not COSMOLOGY_AXIOMS_PATH.exists():
            return ""
        try:
            items = json.loads(COSMOLOGY_AXIOMS_PATH.read_text(encoding="utf-8"))
        except Exception:
            return ""
        if not isinstance(items, list) or not items:
            return ""
        q_toks = _content_token_set(query or "")
        if q_toks:
            total_n = max(1, len(items))
            scored: list[tuple[float, int, dict[str, Any]]] = []
            for idx, it in enumerate(items):
                if not isinstance(it, dict):
                    continue
                ax_txt = str(it.get("axiom", "")).strip()
                if not ax_txt:
                    continue
                overlap = len(q_toks & _content_token_set(ax_txt))
                recency = 0.35 * (idx / total_n)
                scored.append((overlap * 2.5 + recency, idx, it))
            scored.sort(key=lambda x: x[0], reverse=True)
            chosen_items = [it for _, _, it in scored[:limit]]
        else:
            chosen_items = [it for it in items[-limit:] if isinstance(it, dict)]

        lines: list[str] = []
        used = 0
        for it in chosen_items:
            ln = f"- [Ch {it.get('source_chapter', '?')}] {it.get('axiom', '')}"
            if max_chars is not None and lines and used + len(ln) + 1 > max_chars:
                break
            if max_chars is not None and not lines and len(ln) > max_chars:
                ln = ln[: max(20, max_chars - 3)].rstrip() + "..."
            lines.append(ln)
            used += len(ln) + 1
        return "\n".join(lines)

    # --- Phase 2: Cosmology Matrix & Domain-Collision Engine ---
    def load_cosmology_matrix(self) -> dict[str, Any]:
        if COSMOLOGY_MATRIX_PATH.exists():
            try:
                return json.loads(COSMOLOGY_MATRIX_PATH.read_text(encoding="utf-8"))
            except Exception:
                pass
        seeded = {
            "active_domains": [
                "Temporal_Mechanics",
                "Quantum_AI_Tech",
                "Magic_Runic_Theory",
                "Spiritual_Samsara_Karma",
                "Divine_Pantheons",
                "Demonic_Sins_Occult",
                "Alien_Origin_Titans",
                "Alternate_History_Empire",
                "Digital_Game_System_Realms",
                "Xianxia_Dao_Cultivation_Realms",
                "Symbiotic_Bio_Hive_Swarms",
                "Fictional_Media_Gate_Realities",
                "Psychonic_Parascience_Substrates",
                "Shonen_Bloodline_Domain_Arenas",
            ],
            "frontier_domains": [
                "Dead_Timelines",
                "Synthetic_Gods",
                "Anti_Magic_Silicon_Civilizations",
                "Outer_Dimensional_Auditors",
                "Entropic_Void_Architects",
                "Cosmic_Abstract_Tribunals",
                "Living_Equation_Architectures",
                "Toon_Force_Absurdist_Realms",
                "Techno_Organic_Assimilator_Swarms",
                "Anti_Canon_Retcon_Bleed_Zones",
                "Outer_Wall_Breach_Rifts",
                "Post_Aspectual_Out_Of_Bounds",
                "Meta_Narrative_Script_Layers",
                "Celestial_Bureaucracy_Courts",
                "Conceptual_Sword_And_Law_Forges",
                "Unbound_Dream_And_Archetype_Seas",
            ],
            "bridge_axioms": [
                {
                    "domains": ["Temporal_Mechanics", "Divine_Pantheons"],
                    "axiom": "Temporal compression and localized loop isolation degrade divine authority projection by severing external prayer/concept anchors.",
                    "source_chapter": 226,
                },
                {
                    "domains": ["Quantum_AI_Tech", "Spiritual_Samsara_Karma"],
                    "axiom": "Quantum computation substrates can measure, index, and route karmic/spiritual wavelengths like high-dimensional phase signals.",
                    "source_chapter": 102,
                },
                {
                    "domains": ["Magic_Runic_Theory", "Alternate_History_Empire"],
                    "axiom": "Industrial logistics, semiconductor fabrication, and runic arrays share identical topological routing laws when scaled to planetary grids.",
                    "source_chapter": 80,
                },
                {
                    "domains": ["Cosmic_Abstract_Tribunals", "Toon_Force_Absurdist_Realms"],
                    "axiom": "Toon-Force gag logic can momentarily sidestep rigid Cosmic Tribunal verdicts only while comedic timing and escalating absurdity hold; forced seriousness or zero-audience isolation collapses slapstick invulnerability instantly.",
                    "source_chapter": 235,
                },
                {
                    "domains": ["Anti_Canon_Retcon_Bleed_Zones", "Temporal_Mechanics"],
                    "axiom": "Retcon-Immune Bleed Zones reject Time Jump merges and timeline overwrites; crossing into a bleed zone disables Maxwell's automatic paradox safety switch.",
                    "source_chapter": 235,
                },
                {
                    "domains": ["Cosmic_Abstract_Tribunals", "Post_Aspectual_Out_Of_Bounds"],
                    "axiom": "Beyond the Aspectual ceiling, numeric energy magnitude stops scaling; conflicts resolve through qualitative axiom precedence at the cost of Reality Anchor stability.",
                    "source_chapter": 235,
                },
            ],
            "collision_history": [],
        }
        self.save_cosmology_matrix(seeded)
        return seeded

    def save_cosmology_matrix(self, data: dict[str, Any]) -> None:
        COSMOLOGY_MATRIX_PATH.parent.mkdir(parents=True, exist_ok=True)
        _atomic_write_json(COSMOLOGY_MATRIX_PATH, data)
        self._invalidate_cache(COSMOLOGY_MATRIX_PATH)

    def record_domain_collision(
        self,
        domain_a: str,
        domain_b: str,
        bridge_axiom: str,
        chapter: int,
        is_new_axiom: bool = False,
    ) -> None:
        matrix = self.load_cosmology_matrix()
        matrix.setdefault("active_domains", [])
        matrix.setdefault("frontier_domains", [])
        matrix.setdefault("bridge_axioms", [])
        matrix.setdefault("collision_history", [])
        if domain_a and domain_a not in matrix["active_domains"]:
            matrix["active_domains"].append(domain_a)
            if domain_a in matrix.get("frontier_domains", []):
                matrix["frontier_domains"].remove(domain_a)
        if domain_b and domain_b not in matrix["active_domains"]:
            matrix["active_domains"].append(domain_b)
            if domain_b in matrix.get("frontier_domains", []):
                matrix["frontier_domains"].remove(domain_b)
        if is_new_axiom and bridge_axiom.strip():
            matrix["bridge_axioms"].append(
                {
                    "domains": sorted([domain_a, domain_b]),
                    "axiom": bridge_axiom.strip(),
                    "source_chapter": chapter,
                }
            )
        matrix["collision_history"].append(
            {
                "chapter": chapter,
                "domains": sorted([domain_a, domain_b]),
                "bridge_axiom": bridge_axiom.strip()[:260],
            }
        )
        matrix["collision_history"] = matrix["collision_history"][-40:]
        self.save_cosmology_matrix(matrix)

    def get_cosmology_matrix_text(
        self,
        limit_collisions: int = 6,
        active_entities: list[str] | None = None,
        query: str = "",
        focus_domains: list[str] | None = None,
        max_chars: int | None = None,
        max_active_domains: int = 10,
        max_frontier_domains: int = 8,
        max_axioms: int = 8,
        prioritize_frontier: bool = False,
        exclude_domains: list[str] | None = None,
    ) -> str:
        """Return a relevance- and freshness-sampled Cosmology Matrix bounded to fit context budgets."""
        m = self.load_cosmology_matrix()
        all_active = _coerce_str_list(m.get("active_domains"))
        all_frontier = _coerce_str_list(m.get("frontier_domains"))
        focus_set = {d.lower() for d in _coerce_str_list(focus_domains)}
        exclude_set = {d.lower() for d in _coerce_str_list(exclude_domains)}
        q_toks = _content_token_set(
            " ".join(_coerce_str_list(active_entities))
            + " "
            + " ".join(_coerce_str_list(focus_domains))
            + " "
            + (query or "")
        )

        # Penalize domains used in the most recent collisions so 5,000+ chapters keep exploring fresh pairs
        recent_collisions = [c for c in (m.get("collision_history") or []) if isinstance(c, dict)][-limit_collisions:]
        recent_domain_counts: Counter[str] = Counter()
        for col in recent_collisions:
            for d in _coerce_str_list(col.get("domains")):
                recent_domain_counts[d.lower()] += 1

        def _select_domains(pool: list[str], cap: int) -> list[str]:
            if len(pool) <= cap:
                return pool
            scored: list[tuple[float, int, str]] = []
            for idx, d in enumerate(pool):
                dlow = d.lower()
                dtoks = _content_token_set(d.replace("_", " "))
                score = 0.0
                if dlow in focus_set:
                    score += 10.0
                if dlow in exclude_set:
                    score -= 8.0
                if q_toks:
                    score += len(q_toks & dtoks) * 3.0
                # Freshness bonus: prefer domains not recently collided
                score -= recent_domain_counts.get(dlow, 0) * 1.25
                # Mild deterministic tie-break favoring newer / outer entries when rotating
                score += (idx % 7) * 0.05
                scored.append((score, idx, d))
            scored.sort(key=lambda x: (-x[0], x[1]))
            return [d for _, _, d in scored[:cap]]

        eff_active_cap = max(4, max_active_domains - (2 if prioritize_frontier else 0))
        eff_frontier_cap = max_frontier_domains + (2 if prioritize_frontier else 0)
        sel_active = _select_domains(all_active, eff_active_cap)
        sel_frontier = _select_domains(all_frontier, eff_frontier_cap)
        sel_domain_set = {d.lower() for d in (sel_active + sel_frontier)}

        # Rank bridge axioms by overlap with selected/focus domains + query tokens
        raw_axioms = [a for a in (m.get("bridge_axioms") or []) if isinstance(a, dict)]
        scored_axioms: list[tuple[float, int, dict[str, Any]]] = []
        total_ax = max(1, len(raw_axioms))
        for idx, ax in enumerate(raw_axioms):
            adoms = [d.lower() for d in _coerce_str_list(ax.get("domains"))]
            ax_txt = str(ax.get("axiom", "")).strip()
            if not ax_txt:
                continue
            score = 0.0
            score += sum(4.0 for d in adoms if d in focus_set)
            score += sum(1.5 for d in adoms if d in sel_domain_set)
            if prioritize_frontier and any(d in {f.lower() for f in all_frontier} for d in adoms):
                score += 2.0
            if q_toks:
                score += len(q_toks & _content_token_set(ax_txt + " " + " ".join(adoms).replace("_", " "))) * 2.0
            score += 0.25 * (idx / total_ax)
            scored_axioms.append((score, idx, ax))
        scored_axioms.sort(key=lambda x: (-x[0], -x[1]))
        chosen_axioms = [ax for _, _, ax in scored_axioms[:max_axioms]]

        active_suffix = f" (+{len(all_active) - len(sel_active)} more)" if len(all_active) > len(sel_active) else ""
        frontier_suffix = f" (+{len(all_frontier) - len(sel_frontier)} more)" if len(all_frontier) > len(sel_frontier) else ""
        header_lines = [
            f"Active Domains ({len(sel_active)}/{len(all_active)}): {', '.join(sel_active)}{active_suffix}",
            f"Frontier Domains ({len(sel_frontier)}/{len(all_frontier)}, unexplored/out-of-bounds): {', '.join(sel_frontier)}{frontier_suffix}",
        ]
        axiom_lines = [
            f"- ({' + '.join(_coerce_str_list(a.get('domains')))}) [Ch {a.get('source_chapter', '?')}]: {a.get('axiom', '')}"
            for a in chosen_axioms
        ]
        recent_lines = [
            f"- Ch {c.get('chapter')}: {' x '.join(_coerce_str_list(c.get('domains')))} -> {str(c.get('bridge_axiom', ''))[:160]}"
            for c in recent_collisions
        ] or ["(none yet)"]

        def _render(ax_list: list[str], rec_list: list[str]) -> str:
            ax_block = "\n".join(ax_list) if ax_list else "(none)"
            rec_block = "\n".join(rec_list) if rec_list else "(none yet)"
            return (
                header_lines[0] + "\n"
                + header_lines[1] + "\n"
                + f"Bridge Axioms:\n{ax_block}\n"
                + f"Recent Collisions (prefer fresh pairs):\n{rec_block}"
            )

        out = _render(axiom_lines, recent_lines)
        if max_chars is not None and len(out) > max_chars:
            # Trim recent collisions first, then lower-ranked axioms, keeping all 4 sections intact
            rec_trim = list(recent_lines)
            ax_trim = list(axiom_lines)
            while len(out) > max_chars and len(rec_trim) > 1:
                rec_trim.pop(0)
                out = _render(ax_trim, rec_trim)
            while len(out) > max_chars and len(ax_trim) > 1:
                ax_trim.pop()
                out = _render(ax_trim, rec_trim)
            if len(out) > max_chars:
                out = out[: max(60, max_chars - 3)].rstrip() + "..."
        return out

    # --- Phase 3: Multi-Thread World Simulator (story_threads.json) ---
    def load_story_threads(self) -> list[dict[str, Any]]:
        if STORY_THREADS_PATH.exists():
            try:
                return json.loads(STORY_THREADS_PATH.read_text(encoding="utf-8"))
            except Exception:
                pass
        seeded = [
            {
                "thread_id": "legion_factions",
                "lead_entity_id": "Legion High Command",
                "pov_style": "3rd-person limited, cold strategic",
                "world_line_id": "prime",
                "domain": "Quantum_AI_Tech",
                "current_goal": "Consolidate fractured Legion divisions after internal power shifts",
                "active_crisis": "Covert factional sabotage and unauthorized temporal telemetry leaks",
                "momentum": 5,
                "chapters_since_onscreen": 0,
                "collision_distance_to_maxwell": "near",
            },
            {
                "thread_id": "chrono_reserves",
                "lead_entity_id": "Chrono Reserves",
                "pov_style": "3rd-person limited, paranoid procedural",
                "world_line_id": "prime",
                "domain": "Temporal_Mechanics",
                "current_goal": "Track paradox anomalies caused by Maxwell's timeline edits",
                "active_crisis": "Cascading timeline drift across alternate-history nodes",
                "momentum": 6,
                "chapters_since_onscreen": 0,
                "collision_distance_to_maxwell": "close",
            },
            {
                "thread_id": "primordial_sins_ingra",
                "lead_entity_id": "Dragon God Ingra & Primordial Sins",
                "pov_style": "3rd-person omniscient-tight, mythic brutal",
                "world_line_id": "prime",
                "domain": "Divine_Pantheons",
                "current_goal": "Contain or exploit god-suppression countermeasures",
                "active_crisis": "Escalating divine-demonic border ruptures",
                "momentum": 7,
                "chapters_since_onscreen": 0,
                "collision_distance_to_maxwell": "imminent",
            },
            {
                "thread_id": "alien_origin_titans",
                "lead_entity_id": "Origin / Black Markers",
                "pov_style": "3rd-person detached cosmic",
                "world_line_id": "prime",
                "domain": "Alien_Origin_Titans",
                "current_goal": "Harvest awakening planetary civilization signatures",
                "active_crisis": "Unexpected interference from human quantum-magic hybrids",
                "momentum": 4,
                "chapters_since_onscreen": 0,
                "collision_distance_to_maxwell": "distant",
            },
        ]
        self.save_story_threads(seeded)
        return seeded

    def save_story_threads(self, threads: list[dict[str, Any]]) -> None:
        STORY_THREADS_PATH.parent.mkdir(parents=True, exist_ok=True)
        _atomic_write_json(STORY_THREADS_PATH, threads)
        self._invalidate_cache(STORY_THREADS_PATH)

    def upsert_story_thread(self, thread: dict[str, Any]) -> None:
        threads = self.load_story_threads()
        tid = str(thread.get("thread_id") or "").strip()
        if not tid:
            return
        updated = False
        for idx, existing in enumerate(threads):
            if existing.get("thread_id") == tid:
                threads[idx] = {**existing, **thread}
                updated = True
                break
        if not updated:
            threads.append(thread)
        self.save_story_threads(threads)

    def get_story_threads_text(self, limit: int = 10, world_line_id: str | None = None) -> str:
        threads = self.load_story_threads()
        wl_filter = world_line_id.strip().lower() if world_line_id and world_line_id.strip() else None
        if wl_filter:
            filtered = [
                t for t in threads
                if str(t.get("world_line_id") or "prime").strip().lower() == wl_filter
                or str(t.get("collision_distance_to_maxwell") or "").strip().lower() == "imminent"
            ]
            if filtered:
                threads = filtered
        lines = []
        for t in threads[:limit]:
            lines.append(
                f"- [{t.get('thread_id')}] Lead={t.get('lead_entity_id')} | Domain={t.get('domain')} | "
                f"Momentum={t.get('momentum', 0)}/10 | Offscreen={t.get('chapters_since_onscreen', 0)} ch | "
                f"Dist={t.get('collision_distance_to_maxwell', '?')} | Goal: {t.get('current_goal')} | Crisis: {t.get('active_crisis')}"
            )
        return "\n".join(lines) or "(none)"

    # --- Typed Axiom Precedence & Reality Anchor Budget ---
    def get_axiom_precedence_text(self, domains: list[str] | None = None) -> str:
        """Return structured dominant/counter/tax rules for the active domain collision pair."""
        data = self._read_json_cached(AXIOM_PRECEDENCE_PATH, {})
        pairs = data.get("pairs", []) if isinstance(data, dict) else []
        if not pairs:
            return ""
        dom_low = {d.strip().lower() for d in (domains or []) if d and d.strip()}
        matched = []
        for p in pairs:
            p_doms = {str(x).strip().lower() for x in (p.get("domains") or [])}
            if not dom_low or (p_doms & dom_low):
                matched.append(
                    f"- {' x '.join(p.get('domains', []))} (anchor_cost={p.get('anchor_cost', 0)}): "
                    f"Dominant={p.get('dominant_under', '')} | Counter={p.get('counter_trigger', '')} | "
                    f"Tax={p.get('translation_tax', '')}"
                )
        return "\n".join(matched[:4])

    def get_reality_anchor_stability(self) -> int:
        p = LOREBOOK_DIR / "reality_anchor.json"
        if p.exists():
            try:
                data = self._read_json_cached(p, {})
                val = int(data.get("stability", 100)) if isinstance(data, dict) else 100
                return max(0, min(100, val))
            except Exception:
                pass
        return 100

    def adjust_reality_anchor(self, delta: int, chapter_num: int, reason: str = "") -> int:
        p = LOREBOOK_DIR / "reality_anchor.json"
        cur = self.get_reality_anchor_stability()
        nxt = max(0, min(100, cur + int(delta)))
        _atomic_write_json(p, {"stability": nxt, "last_chapter": chapter_num, "reason": reason[:200]})
        self._invalidate_cache(p)
        return nxt

    def get_high_momentum_threads(self, min_momentum: int = 8) -> list[dict[str, Any]]:
        return [t for t in self.load_story_threads() if int(t.get("momentum", 0) or 0) >= min_momentum]

    # --- Phase 4: Event-Driven Situation State (replacing 5-shape fixed-length cage) ---
    def load_active_situation(self) -> dict[str, Any] | None:
        if SITUATION_STATE_PATH.exists():
            try:
                data = json.loads(SITUATION_STATE_PATH.read_text(encoding="utf-8"))
                if isinstance(data, dict) and data.get("situation_id"):
                    return data
            except Exception:
                pass
        return None

    def save_active_situation(self, situation: dict[str, Any]) -> None:
        SITUATION_STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
        _atomic_write_json(SITUATION_STATE_PATH, situation)
        self._invalidate_cache(SITUATION_STATE_PATH)
        sid = str(situation.get("situation_id") or "sit_unknown")
        SITUATIONS_DIR.mkdir(parents=True, exist_ok=True)
        (SITUATIONS_DIR / f"{sid}.json").write_text(json.dumps(situation, indent=2, ensure_ascii=False), encoding="utf-8")

    def update_situation_status(self, status: str, chapter_num: int, note: str = "") -> None:
        sit = self.load_active_situation()
        if not sit:
            return
        norm_status = str(status or "CONTINUE").strip().upper()
        sit["status"] = norm_status
        sit["last_chapter"] = chapter_num
        history = sit.setdefault("history", [])
        if note or norm_status != "CONTINUE":
            history.append({"chapter": chapter_num, "status": norm_status, "note": note})
        mut_from_hist = sum(
            1 for h in history if isinstance(h, dict) and str(h.get("status", "")).strip().upper() == "ESCALATE_MUTATE"
        )
        prev_mut = int(sit.get("mutation_count", 0) or 0)
        if norm_status == "ESCALATE_MUTATE":
            sit["mutation_count"] = max(prev_mut + 1, mut_from_hist)
        else:
            sit["mutation_count"] = max(prev_mut, mut_from_hist)
        self.save_active_situation(sit)

    def situation_needs_pivot(self, situation: dict[str, Any] | None, chapter_num: int) -> tuple[bool, str]:
        """Return (should_pivot, reason) when an active situation resolved, mutated repeatedly, or stagnated."""
        if not situation:
            return True, "NO_ACTIVE_SITUATION"
        ex_status = str(situation.get("status", "CONTINUE")).strip().upper()
        ex_age = max(0, chapter_num - int(situation.get("start_chapter", chapter_num) or chapter_num))
        if ex_status in ("RESOLVED", "HIJACKED_BY_THREAD"):
            return True, ex_status
        history = situation.get("history") if isinstance(situation.get("history"), list) else []
        mut_from_hist = sum(
            1 for h in history if isinstance(h, dict) and str(h.get("status", "")).strip().upper() == "ESCALATE_MUTATE"
        )
        mutations = max(int(situation.get("mutation_count", 0) or 0), mut_from_hist)
        if ex_status == "ESCALATE_MUTATE":
            if ex_age >= MIN_SITUATION_CHAPTERS or mutations >= MAX_SITUATION_MUTATIONS:
                return True, f"ESCALATE_MUTATE(age={ex_age},mutations={mutations})"
            return False, ""
        if ex_age >= MAX_SITUATION_CHAPTERS:
            return True, f"STAGNATION_TIMEOUT(age={ex_age})"
        return False, ""

    def get_or_assign_arc_schedule(self, chapter_num: int) -> dict[str, Any]:
        """Event-driven Situation schedule (replaces fixed 5-shape / percentage template cage)."""
        if chapter_num <= 226:
            arc_idx = (chapter_num - 1) // ARC_SIZE + 1
            start_ch = (arc_idx - 1) * ARC_SIZE + 1
            end_ch = arc_idx * ARC_SIZE
            return {
                "arc_idx": arc_idx,
                "start_ch": start_ch,
                "end_ch": end_ch,
                "shape": "canon_archive",
                "shape_desc": "Original canon progression (Ch. 1-226).",
                "stage": f"Canon Arc {arc_idx} (Ch {start_ch}-{end_ch})",
                "motif_cooldown_text": "(canon archive)",
            }

        sit = self.load_active_situation()
        motifs = self._load_arc_motifs().get("recent_motifs", [])[-10:]
        cooldown = "\n".join(
            f"- {m.get('arc_idx')} ({m.get('shape')}): antagonist={m.get('antagonist_archetype')}, resolution={m.get('resolution_mechanism')}, power={m.get('power_unlock')}"
            for m in motifs
        ) or "(none recorded yet)"
        if sit:
            start_ch = int(sit.get("start_chapter", chapter_num))
            arc_idx = int(sit.get("situation_index", 7))
            pressure = sit.get("pressure_type", "butterfly_fallout")
            return {
                "arc_idx": arc_idx,
                "start_ch": start_ch,
                "end_ch": chapter_num,  # open-ended until exit_conditions trigger
                "shape": pressure,
                "shape_desc": sit.get("premise", "Open-ended event-driven situation."),
                "stage": f"Situation {sit.get('situation_id')} [{pressure}, status={sit.get('status', 'CONTINUE')}]",
                "motif_cooldown_text": cooldown,
            }
        return {
            "arc_idx": 7,
            "start_ch": max(227, chapter_num),
            "end_ch": chapter_num,
            "shape": "open_situation",
            "shape_desc": "Event-driven multiverse continuation.",
            "stage": f"Open Situation (Ch {chapter_num})",
            "motif_cooldown_text": cooldown,
        }

    def record_arc_motif(
        self,
        arc_idx: int,
        shape: str,
        antagonist_archetype: str,
        resolution_mechanism: str,
        power_unlock: str,
    ) -> None:
        data = self._load_arc_motifs()
        motifs: list[dict[str, Any]] = data.get("recent_motifs", [])
        motifs = [m for m in motifs if m.get("arc_idx") != arc_idx]
        motifs.append(
            {
                "arc_idx": arc_idx,
                "shape": shape,
                "antagonist_archetype": antagonist_archetype,
                "resolution_mechanism": resolution_mechanism,
                "power_unlock": power_unlock,
            }
        )
        data["recent_motifs"] = motifs[-20:]
        self._save_arc_motifs(data)

    # --- Rank 8: Causal Arc DAG (Event --[enables|forces|blocks]--> Event) ---
    def _load_causal_dag(self) -> list[dict[str, Any]]:
        if CAUSAL_DAG_PATH.exists():
            try:
                return json.loads(CAUSAL_DAG_PATH.read_text(encoding="utf-8"))
            except Exception:
                pass
        return []

    def add_causal_arc_event(
        self,
        event_id: str,
        arc_idx: int,
        chapter: int,
        summary: str,
        relation: str = "forces",
        consumes_ids: list[str] | None = None,
    ) -> None:
        dag = self._load_causal_dag()
        if consumes_ids:
            wanted = {c.strip() for c in consumes_ids if c.strip()}
            for ev in dag:
                if ev.get("event_id") in wanted:
                    ev["consumed_by_arc"] = arc_idx
        if not any(ev.get("event_id") == event_id for ev in dag):
            dag.append(
                {
                    "event_id": event_id.strip(),
                    "arc_idx": arc_idx,
                    "chapter": chapter,
                    "summary": summary.strip(),
                    "relation": relation.strip() or "forces",
                    "consumed_by_arc": None,
                }
            )
        _atomic_write_json(CAUSAL_DAG_PATH, dag)
        self._invalidate_cache(CAUSAL_DAG_PATH)

    def get_causal_obligations_text(self, limit: int = 8) -> str:
        dag = self._load_causal_dag()
        open_evs = [ev for ev in dag if ev.get("consumed_by_arc") is None]
        if not open_evs:
            return "(none yet — consume open plot threads cleanly)"
        return "\n".join(
            f"- [{ev['event_id']} | Arc {ev.get('arc_idx')} Ch {ev.get('chapter')} | {ev.get('relation')}] {ev['summary']}"
            for ev in open_evs[-limit:]
        )

    @staticmethod
    def arc_pacing_stage(chapter_num: int) -> str:
        """Freytag's Pyramid pacing stage within the current 40-chapter arc (Agents' Room)."""
        pos = ((chapter_num - 1) % ARC_SIZE) + 1
        if pos <= 8:
            stage = "Exposition & New Realm/Arc Setup"
        elif pos <= 20:
            stage = "Rising Action & Faction Escalation"
        elif pos <= 24:
            stage = "Midpoint Twist / Power Shift"
        elif pos <= 35:
            stage = "Pre-Climax Convergence & High Stakes"
        else:
            stage = "Arc Climax & Aftermath / Next-Arc Hook"
        return f"Chapter {pos}/{ARC_SIZE} of current Arc -> {stage}"

    def save_chapter_summary(self, chapter_num: int, summary: str) -> None:
        p = CHAPTER_SUMMARIES_DIR / f"ch_{chapter_num:04d}.md"
        clean = summary.strip()
        _atomic_write_text(p, clean + "\n")
        try:
            conn = self._ensure_canon_ledger_db()
            try:
                if self._ensure_summary_fts(conn):
                    with conn:
                        conn.execute("DELETE FROM chapter_summaries_fts WHERE chapter = ?", (chapter_num,))
                        conn.execute(
                            "INSERT INTO chapter_summaries_fts (chapter, summary) VALUES (?, ?)",
                            (chapter_num, clean),
                        )
                        conn.execute(
                            "INSERT OR REPLACE INTO chapter_summaries_meta (chapter, mtime) VALUES (?, ?)",
                            (chapter_num, p.stat().st_mtime),
                        )
            finally:
                conn.close()
        except Exception:
            pass

    def get_recent_chapter_summaries(self, up_to_chapter: int, count: int = 5) -> str:
        chunks: list[str] = []
        start = max(1, up_to_chapter - count + 1)
        for ch in range(start, up_to_chapter + 1):
            p = CHAPTER_SUMMARIES_DIR / f"ch_{ch:04d}.md"
            if p.exists():
                chunks.append(f"### Chapter {ch}\n{p.read_text(encoding='utf-8').strip()}")
        return "\n\n".join(chunks)

    def get_recent_chapters_raw(self, up_to_chapter: int, count: int = 4, max_chars: int = 18000) -> str:
        chunks: list[str] = []
        start = max(1, up_to_chapter - count + 1)
        for ch in range(start, up_to_chapter + 1):
            p = CHAPTERS_DIR / f"ch_{ch:04d}.md"
            if p.exists():
                text = p.read_text(encoding="utf-8").strip()
                chunks.append(f"## Chapter {ch}\n{text}")
        joined = "\n\n".join(chunks)
        return joined[-max_chars:] if len(joined) > max_chars else joined

    def latest_chapter_number(self) -> int:
        nums = []
        for p in CHAPTERS_DIR.glob("ch_*.md"):
            m = re.match(r"ch_(\d+)\.md$", p.name)
            if m:
                nums.append(int(m.group(1)))
        return max(nums) if nums else 0

    def get_exemplar_baseline(self) -> dict[str, float]:
        if not EXEMPLAR_BANK_PATH.exists():
            return {}
        try:
            data = self._read_json_cached(EXEMPLAR_BANK_PATH, {})
            return data.get("baseline", {}) or {}
        except Exception:
            return {}

    def get_scene_exemplar(self, mode_query: str, chapter_num: int, seed_offset: int = 0) -> tuple[str, str]:
        """Pick a rotating Ch. 1-226 human excerpt matching the scene mode to block AI voice drift."""
        if not EXEMPLAR_BANK_PATH.exists():
            return "", "general"
        try:
            data = self._read_json_cached(EXEMPLAR_BANK_PATH, {})
        except Exception:
            return "", "general"
        modes = data.get("modes", {})
        mode = classify_scene_mode(mode_query)
        pool = modes.get(mode) or modes.get("general") or []
        if not pool:
            return "", mode
        pick = pool[(max(0, chapter_num) + seed_offset) % len(pool)]
        return f"[Original Human Voice Excerpt — Ch. {pick['chapter']} | mode={mode}]\n{pick['text']}", mode

    def rollback_to_chapter(self, keep_up_to: int) -> dict[str, int]:
        """Prune all stale state from chapters > keep_up_to across SQLite, GraphRAG, and JSON stores.

        Safe to call before re-running from chapter N (pass keep_up_to = N - 1) so deleted/rolled-back
        chapters never leave phantom canon laws, vector chunks, graph edges, or summaries behind.
        """
        stats: dict[str, int] = {
            "graph_edges_removed": 0,
            "graph_edges_restored": 0,
            "canon_laws_removed": 0,
            "fts_summaries_removed": 0,
            "vector_chunks_removed": 0,
            "summary_files_removed": 0,
            "timeline_removed": 0,
            "threads_removed": 0,
            "ngrams_removed": 0,
            "patterns_removed": 0,
            "epistemic_removed": 0,
            "causal_removed": 0,
            "chapter_types_removed": 0,
            "state_patches_removed": 0,
            "situation_reset": 0,
        }

        # 1. StoryGraph (remove edges > keep_up_to and restore older edges superseded after keep_up_to)
        g_res = self.graph.rollback_to_chapter(keep_up_to)
        stats["graph_edges_removed"] = g_res["removed_edges"]
        stats["graph_edges_restored"] = g_res["restored_edges"]

        # 2. canon_ledger.sqlite (canon_laws + chapter_summaries_fts + chapter_summaries_meta)
        if CANON_LEDGER_DB_PATH.exists():
            conn = self._ensure_canon_ledger_db()
            try:
                with conn:
                    cur = conn.execute("DELETE FROM canon_laws WHERE source_chapter > ?", (keep_up_to,))
                    stats["canon_laws_removed"] = max(0, cur.rowcount)
                    if self._ensure_summary_fts(conn):
                        c_fts = conn.execute(
                            "DELETE FROM chapter_summaries_fts WHERE CAST(chapter AS INTEGER) > ?",
                            (keep_up_to,),
                        )
                        conn.execute("DELETE FROM chapter_summaries_meta WHERE chapter > ?", (keep_up_to,))
                        stats["fts_summaries_removed"] = max(0, c_fts.rowcount)
            finally:
                conn.close()

        # 3. vector_chunks.sqlite
        if VECTOR_INDEX_DB_PATH.exists():
            vconn = self._ensure_vector_db()
            try:
                with vconn:
                    vcur = vconn.execute("DELETE FROM chapter_chunks WHERE chapter > ?", (keep_up_to,))
                    if self._has_vector_fts(vconn):
                        vconn.execute("DELETE FROM chapter_chunks_fts WHERE chapter > ?", (keep_up_to,))
                    stats["vector_chunks_removed"] = max(0, vcur.rowcount)
            finally:
                vconn.close()

        # 4. Orphan chapter summary .md files
        if CHAPTER_SUMMARIES_DIR.exists():
            for sp in CHAPTER_SUMMARIES_DIR.glob("ch_*.md"):
                m = re.match(r"ch_(\d+)\.md$", sp.name)
                if m and int(m.group(1)) > keep_up_to:
                    sp.unlink(missing_ok=True)
                    stats["summary_files_removed"] += 1

        # 5. JSON list stores keyed by 'chapter'
        def _prune_json_list(path: Path, stat_key: str) -> None:
            if not path.exists():
                return
            items = self._read_json_cached(path, [])
            if not isinstance(items, list):
                return
            kept = []
            removed = 0
            for item in items:
                if isinstance(item, dict):
                    try:
                        ch = int(item.get("chapter") or 0)
                    except (TypeError, ValueError):
                        ch = 0
                    if ch > keep_up_to:
                        removed += 1
                        continue
                kept.append(item)
            if removed:
                _atomic_write_json(path, kept)
                self._invalidate_cache(path)
                stats[stat_key] = removed

        _prune_json_list(TIMELINE_PATH, "timeline_removed")
        # 5b. Open threads: prune threads opened > keep_up_to & reopen threads resolved > keep_up_to
        if OPEN_THREADS_PATH.exists():
            ot_data = self._read_json_cached(OPEN_THREADS_PATH, [])
            if isinstance(ot_data, list):
                kept_ot = []
                ot_changed = False
                for item in ot_data:
                    if not isinstance(item, dict):
                        kept_ot.append(item)
                        continue
                    open_ch = item.get("chapter") or item.get("opened_chapter") or item.get("opened_in_chapter") or 0
                    try:
                        open_ch_int = int(open_ch)
                    except (TypeError, ValueError):
                        open_ch_int = 0
                    if open_ch_int > keep_up_to:
                        stats["threads_removed"] += 1
                        ot_changed = True
                        continue
                    res_ch = item.get("resolved_chapter") or item.get("last_updated_chapter") or 0
                    try:
                        res_ch_int = int(res_ch)
                    except (TypeError, ValueError):
                        res_ch_int = 0
                    if str(item.get("status", "open")).lower() != "open" and res_ch_int > keep_up_to:
                        item = dict(item)
                        item["status"] = "open"
                        item.pop("resolved_chapter", None)
                        item.pop("resolution_note", None)
                        ot_changed = True
                    kept_ot.append(item)
                if ot_changed:
                    _atomic_write_json(OPEN_THREADS_PATH, kept_ot)
                    self._invalidate_cache(OPEN_THREADS_PATH)
        _prune_json_list(RECENT_NGRAMS_PATH, "ngrams_removed")
        _prune_json_list(RECENT_PATTERNS_PATH, "patterns_removed")
        _prune_json_list(CAUSAL_DAG_PATH, "causal_removed")

        # 6. Epistemic links (keyed by ch_learned)
        if EPISTEMIC_LINKS_PATH.exists():
            ep_data = self._read_json_cached(EPISTEMIC_LINKS_PATH, {})
            if isinstance(ep_data, dict):
                kept_ep = {
                    k: v for k, v in ep_data.items()
                    if not (isinstance(v, dict) and int(v.get("ch_learned") or 0) > keep_up_to)
                }
                if len(kept_ep) != len(ep_data):
                    stats["epistemic_removed"] = len(ep_data) - len(kept_ep)
                    _atomic_write_json(EPISTEMIC_LINKS_PATH, kept_ep)
                    self._invalidate_cache(EPISTEMIC_LINKS_PATH)

        # 7. Chapter types (dict keyed by str(chapter_num))
        if CHAPTER_TYPES_PATH.exists():
            ct_data = self.get_all_chapter_types()
            kept_ct = {
                k: v for k, v in ct_data.items()
                if not (k.isdigit() and int(k) > keep_up_to)
            }
            if len(kept_ct) != len(ct_data):
                stats["chapter_types_removed"] = len(ct_data) - len(kept_ct)
                _atomic_write_json(CHAPTER_TYPES_PATH, kept_ct)
                self._invalidate_cache(CHAPTER_TYPES_PATH)

        # 8. Event-sourced state_patches.jsonl
        if STATE_PATCHES_PATH.exists():
            kept_lines: list[str] = []
            removed_p = 0
            for raw_ln in STATE_PATCHES_PATH.read_text(encoding="utf-8").splitlines():
                if not raw_ln.strip():
                    continue
                try:
                    obj = json.loads(raw_ln)
                    if int(obj.get("chapter") or 0) > keep_up_to:
                        removed_p += 1
                        continue
                except Exception:
                    pass
                kept_lines.append(raw_ln)
            if removed_p:
                _atomic_write_text(STATE_PATCHES_PATH, ("\n".join(kept_lines) + "\n") if kept_lines else "")
                stats["state_patches_removed"] = removed_p

        # 9. Situation state (rewind or clear if started after keep_up_to)
        sit = self.load_active_situation()
        if sit:
            start_ch = int(sit.get("start_chapter") or 0)
            last_ch = int(sit.get("last_chapter") or 0)
            if start_ch > keep_up_to:
                SITUATION_STATE_PATH.unlink(missing_ok=True)
                self._invalidate_cache(SITUATION_STATE_PATH)
                stats["situation_reset"] = 1
            elif last_ch > keep_up_to:
                sit["last_chapter"] = keep_up_to
                sit["status"] = "CONTINUE"
                if isinstance(sit.get("history"), list):
                    sit["history"] = [
                        h for h in sit["history"]
                        if not (isinstance(h, dict) and int(h.get("chapter") or 0) > keep_up_to)
                    ]
                    sit["mutation_count"] = sum(
                        1 for h in sit["history"]
                        if isinstance(h, dict) and str(h.get("status", "")).strip().upper() == "ESCALATE_MUTATE"
                    )
                self.save_active_situation(sit)
                stats["situation_reset"] = 1

        return stats

    def assemble_context(
        self,
        chapter_num: int,
        active_entities: list[str],
        bm25_query: str = "",
        recent_raw_count: int = 2,
        recent_raw_max_chars: int = 9000,
        compact_for_local: bool = False,
        max_total_chars: int | None = None,
    ) -> str:
        """Assemble priority-tiered, KV-cache-friendly 5-tier context (never middle-slices critical lore)."""
        prev = chapter_num - 1
        total_budget = max_total_chars or (
            CONTEXT_BUDGET_LOCAL_CHARS if compact_for_local else CONTEXT_BUDGET_CLOUD_CHARS
        )
        if compact_for_local:
            recent_raw_count = min(recent_raw_count, 1)
            recent_raw_max_chars = min(recent_raw_max_chars, 1450)

        # Each section is (order_idx, priority_1_is_highest, text)
        # Order is KV-cache-friendly: static/semi-static prefix -> active arc/entities -> dynamic tail
        sections: list[tuple[int, int, str]] = []
        order = 0

        def add_sec(priority: int, text: str) -> None:
            nonlocal order
            if text and text.strip():
                sections.append((order, priority, text.strip()))
                order += 1

        # 1. Static / Semi-static prefix (high KV-prefix reuse across beats)
        exemplar_txt, _ = self.get_scene_exemplar(bm25_query, chapter_num)
        if exemplar_txt:
            cap = 1150 if compact_for_local else 3200
            add_sec(1, f"## HUMAN STYLE EXEMPLAR (MATCH THIS CADENCE, TENSE & POV)\n{exemplar_txt[:cap]}")
        elif STYLE_ANCHOR_PATH.exists():
            add_sec(1, f"## STYLE ANCHOR (MATCH THIS VOICE)\n{STYLE_ANCHOR_PATH.read_text(encoding='utf-8').strip()[:1800]}")

        wr = self.get_relevant_world_rules(
            active_entities=active_entities,
            query=bm25_query,
            max_chars=(MAX_WORLD_RULES_CHARS_LOCAL if compact_for_local else MAX_WORLD_RULES_CHARS_CLOUD),
        )
        if wr:
            add_sec(2, f"## WORLD & MULTIVERSE RULES (RELEVANT)\n{wr}")

        canon_laws = self.query_canon_laws(active_entities, limit=(5 if compact_for_local else 12))
        if canon_laws:
            add_sec(1, "## IMMUTABLE CANON LAW LEDGER (HARD CONSTRAINTS)\n" + "\n".join(canon_laws))

        active_sit = self.load_active_situation()
        sit_domains = _coerce_str_list(active_sit.get("domains")) if active_sit else []
        sit_query = f"{bm25_query} {' '.join(sit_domains)} {active_sit.get('bridge_axiom', '') if active_sit else ''}".strip()

        aux_axioms = self.get_cosmology_axioms_text(
            limit=(3 if compact_for_local else 8),
            query=sit_query,
            max_chars=(MAX_COSMOLOGY_AXIOMS_CHARS_LOCAL if compact_for_local else MAX_COSMOLOGY_AXIOMS_CHARS_CLOUD),
        )
        if aux_axioms:
            add_sec(3, f"## COSMOLOGY AXIOMS (AUXILIARY CANON SPECS)\n{aux_axioms}")

        cosmo_txt = self.get_cosmology_matrix_text(
            limit_collisions=(2 if compact_for_local else 5),
            active_entities=active_entities,
            query=sit_query,
            focus_domains=sit_domains,
            max_chars=(MAX_COSMOLOGY_MATRIX_CHARS_LOCAL if compact_for_local else MAX_COSMOLOGY_MATRIX_CHARS_CLOUD),
            max_active_domains=(6 if compact_for_local else 10),
            max_frontier_domains=(4 if compact_for_local else 8),
            max_axioms=(3 if compact_for_local else 7),
        )
        if cosmo_txt:
            add_sec(3, f"## COSMOLOGY MATRIX & BRIDGE AXIOMS\n{cosmo_txt}")

        prec_txt = self.get_axiom_precedence_text(sit_domains)
        anchor_val = self.get_reality_anchor_stability()
        if prec_txt or anchor_val < 100:
            anchor_note = (
                f"Reality Anchor Stability: {anchor_val}/100"
                + (" [CRITICAL <30: mandatory consequence beat — memory bleed, clone desync, or prime-timeline drift]" if anchor_val < 30 else "")
            )
            add_sec(2, f"## AXIOM PRECEDENCE & REALITY ANCHOR\n{anchor_note}" + (f"\n{prec_txt}" if prec_txt else ""))

        ladder_txt = self.get_power_ladder_text(
            active_entities=active_entities,
            query=sit_query,
            max_chars=(MAX_POWER_LADDER_CHARS_LOCAL if compact_for_local else MAX_POWER_LADDER_CHARS_CLOUD),
        )
        if ladder_txt:
            add_sec(2, f"## POWER-SCALING LADDER (RELEVANT PHYSICS CONSTRAINTS)\n{ladder_txt}")

        if ACT_SPINE_PATH.exists() and not compact_for_local:
            add_sec(3, f"## MACRO ACT SPINE\n{ACT_SPINE_PATH.read_text(encoding='utf-8').strip()[:2600]}")

        vol_text = self.get_relevant_volume_summaries(active_entities, recent_count=1)
        if vol_text and not compact_for_local:
            add_sec(3, f"## 400-CHAPTER VOLUME / EPOCH SUMMARIES\n{vol_text[:2200]}")

        # 2. Active Situation & Entity Canon (high priority — never dropped!)
        if active_sit:
            sit_block = (
                f"Situation ID: {active_sit.get('situation_id')} | Pressure: {active_sit.get('pressure_type')} | "
                f"Status: {active_sit.get('status', 'CONTINUE')}\n"
                f"Domains: {' x '.join(active_sit.get('domains', []))}\n"
                f"Bridge Axiom: {active_sit.get('bridge_axiom', '')}\n"
                f"Premise: {active_sit.get('premise', '')}\n"
                f"Exit Conditions: {'; '.join(active_sit.get('exit_conditions', []))}"
            )
            add_sec(1, f"## ACTIVE SITUATION BRIEF (EVENT-DRIVEN)\n{sit_block[: (850 if compact_for_local else 1100)]}")
        else:
            arc_plan = self.get_arc_plan(chapter_num)
            if arc_plan:
                add_sec(1, f"## CURRENT ARC BLUEPRINT\n{arc_plan[:1100]}")

        entities = self.find_matching_entities(active_entities)
        if entities:
            ent_cap = 4 if compact_for_local else 14
            desc_cap = 140 if compact_for_local else 400
            sec_cap = 3 if compact_for_local else 6
            abil_cap = 4 if compact_for_local else 8
            lore_lines = [
                f"- **{e.name}**"
                + (f" (aka {', '.join(e.aliases[: (2 if compact_for_local else 4)])})" if e.aliases else "")
                + f" [{e.category}, status={e.status}, tier={e.power_tier}, loc={e.location}"
                + (f", effects={','.join(e.active_status_effects)}" if e.active_status_effects else "")
                + f"]: {e.description[:desc_cap]}"
                + (f" | Core: {e.core_identity[:110]}" if e.core_identity and e.core_identity != e.description else "")
                + f" | Voice: {e.voice_style or 'default'} | "
                + (
                    "Stances: " + "; ".join(f"{k}={v}" for k, v in list(e.relationship_stances.items())[:3]) + " | "
                    if e.relationship_stances
                    else ""
                )
                + f"Known Secrets (ONLY this entity knows): {', '.join((e.core_secrets[:2] + [s for s in e.known_secrets if s not in e.core_secrets])[:sec_cap]) or 'none'} | "
                f"Abilities/Items: {', '.join(e.inventory_or_abilities[:abil_cap])}"
                for e in entities[:ent_cap]
            ]
            lore_block = "## ACTIVE LOREBOOK SHEETS (ALIAS-RESOLVED & PERSPECTIVE-BOUNDED)\n" + "\n".join(lore_lines)
            add_sec(1, lore_block[: (1850 if compact_for_local else 9000)])

        epistemic_view = self.get_epistemic_view_text(active_entities)
        if epistemic_view:
            add_sec(2, f"## OBSERVER EPISTEMIC PERSONA MATRIX (NO MASK LEAKS)\n{epistemic_view[:900]}")

        active_wl = str(active_sit.get("world_line_id") or "").strip() if active_sit else None
        idx = self._load_entity_index()
        alias_map = self._build_alias_map(idx)
        graph_lines = self.graph.query_subgraph(
            active_entities,
            max_edges=(10 if compact_for_local else 28),
            hops=2,
            alias_map=alias_map,
            world_line_id=active_wl or None,
        )
        if graph_lines:
            add_sec(2, "## 2-HOP GRAPHRAG RELATIONSHIPS\n" + "\n".join(graph_lines))

        threads_txt = self.get_story_threads_text(
            limit=(3 if compact_for_local else 6),
            world_line_id=active_wl or None,
        )
        if threads_txt and threads_txt != "(none)":
            add_sec(3, f"## OFF-SCREEN WORLD THREADS (MCU SIMULATOR)\n{threads_txt[:1100]}")

        arc_text = self.get_relevant_arc_summaries(active_entities, recent_count=(1 if compact_for_local else 2))
        if arc_text:
            add_sec(3, f"## ARC SUMMARIES (RECENT + ENTITY-RELEVANT)\n{arc_text[:(1000 if compact_for_local else 2000)]}")

        # 3. Dynamic per-chapter recall & working memory tail
        if bm25_query:
            bm25_hits = self.search_episodic_bm25(
                bm25_query, exclude_recent_from=max(1, prev - 14), top_k=(2 if compact_for_local else 5)
            )
            if bm25_hits:
                add_sec(2, "## BM25 DISTANT EPISODIC RECALL\n" + "\n".join(bm25_hits)[:1600])
            vec_hits = self.search_hybrid_rag(
                bm25_query, exclude_recent_from=max(1, prev - 4), top_k=(2 if compact_for_local else 4)
            )
            if vec_hits:
                add_sec(3, "## HYBRID VECTOR + BM25 RAW PASSAGE RECALL\n" + "\n".join(vec_hits)[:1800])

        add_sec(2, f"## TIMELINE LEDGER (CHRONOLOGY)\n{self.get_recent_timeline_text(limit=(5 if compact_for_local else 14))}")
        add_sec(
            2,
            f"## OPEN PLOT THREADS (PRIORITY + RECENT)\n{self.get_open_threads_text(limit=(5 if compact_for_local else 12), active_entities=active_entities)}",
        )

        recent_sum = self.get_recent_chapter_summaries(prev, count=(4 if compact_for_local else 12))
        if recent_sum:
            sum_cap = 1100 if compact_for_local else 4500
            add_sec(1, f"## RECENT CHAPTER SUMMARIES\n{recent_sum[-sum_cap:]}")

        recent_raw = self.get_recent_chapters_raw(prev, count=recent_raw_count, max_chars=recent_raw_max_chars)
        if recent_raw:
            add_sec(1, f"## IMMEDIATE PREVIOUS CHAPTERS (CONTINUITY & TONE — DO NOT COPY VERBATIM)\n{recent_raw}")

        # Priority-tiered packing: include Priority 1 first, then Priority 2, then Priority 3,
        # preserving original KV-cache-friendly section order.
        sep = "\n\n---\n\n"
        chosen: dict[int, str] = {}
        used = 0
        for prio in (1, 2, 3):
            for ord_i, p_lvl, txt in sections:
                if p_lvl != prio:
                    continue
                extra = len(txt) + (len(sep) if chosen else 0)
                if used + extra <= total_budget:
                    chosen[ord_i] = txt
                    used += extra
                elif prio in (1, 2):
                    # Trim only the excess of a priority-1/2 section rather than dropping it completely
                    rem = total_budget - used - (len(sep) if chosen else 0)
                    min_keep = 240 if prio == 1 else 300
                    if rem > min_keep:
                        chosen[ord_i] = txt[:rem].rstrip() + "..."
                        used += rem + (len(sep) if len(chosen) > 1 else 0)

        try:
            PROMPT_TELEMETRY_PATH.parent.mkdir(parents=True, exist_ok=True)
            sec_sizes = {
                txt.splitlines()[0].lstrip("# ").strip()[:40]: len(txt)
                for _, txt in sorted(chosen.items())
            }
            with PROMPT_TELEMETRY_PATH.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps({
                    "chapter": chapter_num,
                    "compact": compact_for_local,
                    "budget": total_budget,
                    "used": used,
                    "sections": sec_sizes,
                }, ensure_ascii=False) + "\n")
        except Exception:
            pass

        return sep.join(chosen[k] for k in sorted(chosen.keys()))
