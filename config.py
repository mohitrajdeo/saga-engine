"""Configuration, credential loader, and anti-slop style rules for the Novel Engine."""

from __future__ import annotations

import os
import re
from pathlib import Path

NOVEL_DIR = Path(__file__).resolve().parent
CREDENTIALS_PATH = NOVEL_DIR.parent / "CREDENTIALS.md"

CHAPTERS_DIR = NOVEL_DIR / "chapters"
LOREBOOK_DIR = NOVEL_DIR / "lorebook"
CHARACTERS_DIR = LOREBOOK_DIR / "characters"
REALMS_DIR = LOREBOOK_DIR / "realms"
FACTIONS_DIR = LOREBOOK_DIR / "factions"
ARTIFACTS_DIR = LOREBOOK_DIR / "artifacts"
SUMMARIES_DIR = NOVEL_DIR / "summaries"
CHAPTER_SUMMARIES_DIR = SUMMARIES_DIR / "chapters"
ARC_SUMMARIES_DIR = SUMMARIES_DIR / "arcs"
ARC_PLANS_DIR = SUMMARIES_DIR / "arc_plans"
SITUATIONS_DIR = SUMMARIES_DIR / "situations"
VOLUME_SUMMARIES_DIR = SUMMARIES_DIR / "volumes"
EPOCH_SUMMARIES_DIR = SUMMARIES_DIR / "epochs"
DRAFTS_DIR = NOVEL_DIR / "drafts"

WORLD_RULES_PATH = LOREBOOK_DIR / "world_rules.md"
STYLE_ANCHOR_PATH = LOREBOOK_DIR / "style_anchor.txt"
GRAPH_PATH = LOREBOOK_DIR / "story_graph.json"
ENTITY_INDEX_PATH = LOREBOOK_DIR / "entity_index.json"
OPEN_THREADS_PATH = LOREBOOK_DIR / "open_threads.json"
ARCHIVED_THREADS_PATH = LOREBOOK_DIR / "archived_threads.jsonl"
ARCHIVED_GRAPH_EDGES_PATH = LOREBOOK_DIR / "archived_graph_edges.jsonl"
ARCHIVED_TIMELINE_PATH = LOREBOOK_DIR / "archived_timeline.jsonl"
TIMELINE_PATH = LOREBOOK_DIR / "timeline.json"
POWER_LADDER_PATH = LOREBOOK_DIR / "power_ladder.json"
RECENT_PATTERNS_PATH = LOREBOOK_DIR / "recent_patterns.json"
RECENT_NGRAMS_PATH = LOREBOOK_DIR / "recent_ngrams.json"
VECTOR_INDEX_DB_PATH = LOREBOOK_DIR / "vector_chunks.sqlite"
CANON_LEDGER_DB_PATH = LOREBOOK_DIR / "canon_ledger.sqlite"
STATE_PATCHES_PATH = LOREBOOK_DIR / "state_patches.jsonl"
EPISTEMIC_LINKS_PATH = LOREBOOK_DIR / "epistemic_links.json"
CAUSAL_DAG_PATH = LOREBOOK_DIR / "causal_dag.json"
ARC_MOTIFS_PATH = LOREBOOK_DIR / "arc_motifs.json"
EXEMPLAR_BANK_PATH = LOREBOOK_DIR / "exemplar_bank.json"
BEAT_CACHE_DIR = LOREBOOK_DIR / "beat_plans_cache"
COSMOLOGY_AXIOMS_PATH = LOREBOOK_DIR / "cosmology_axioms.json"
COSMOLOGY_MATRIX_PATH = LOREBOOK_DIR / "cosmology_matrix.json"
STORY_THREADS_PATH = LOREBOOK_DIR / "story_threads.json"
SITUATION_STATE_PATH = LOREBOOK_DIR / "situation_state.json"
CHAPTER_TYPES_PATH = LOREBOOK_DIR / "chapter_types.json"
AXIOM_PRECEDENCE_PATH = LOREBOOK_DIR / "axiom_precedence.json"
PROMPT_TELEMETRY_PATH = LOREBOOK_DIR / "prompt_telemetry.jsonl"
ACT_SPINE_PATH = SUMMARIES_DIR / "act_spine.md"

ARC_SIZE = 40
VOLUME_SIZE = 400  # 10 arcs per Volume/Epoch for 5,000+ chapter compression
EPOCH_SIZE = 2000  # 5 volumes per Epoch/Saga for 20,000+ chapter compression
DEFAULT_OLLAMA_URL = "http://10.237.243.184:11434/v1"
DEFAULT_OLLAMA_MODEL = "qwen3.5-4b-uncensored"
DEFAULT_LLAMA_URL = os.environ.get("MOT_LLAMA_URL", "http://10.237.243.184:11435/v1")
DEFAULT_LLAMA_MODEL = "qwen3.5-4b-uncensored"

# 5,000+ chapter scaling budgets & quality-floor guards
CONTEXT_BUDGET_LOCAL_CHARS = 9600
CONTEXT_BUDGET_CLOUD_CHARS = 26000
MAX_WORLD_RULES_CHARS_LOCAL = 1200
MAX_WORLD_RULES_CHARS_CLOUD = 3600
MAX_POWER_LADDER_CHARS_LOCAL = 1000
MAX_POWER_LADDER_CHARS_CLOUD = 2600
MAX_COSMOLOGY_MATRIX_CHARS_LOCAL = 900
MAX_COSMOLOGY_MATRIX_CHARS_CLOUD = 2200
MAX_COSMOLOGY_AXIOMS_CHARS_LOCAL = 700
MAX_COSMOLOGY_AXIOMS_CHARS_CLOUD = 1400
MAX_OPEN_THREADS_ACTIVE = 80
THREAD_ARCHIVE_AGE_CHAPTERS = 400
EDGE_ARCHIVE_AGE_CHAPTERS = 200
MAX_TIMELINE_HOT_EVENTS = 250
BEAT_MIN_WORD_RATIO = 0.72
REWRITE_MIN_WORD_RATIO = 0.80
CUMULATIVE_MIN_WORD_RATIO = 0.78
MIN_SITUATION_CHAPTERS = 4
MAX_SITUATION_CHAPTERS = 8
MAX_SITUATION_MUTATIONS = 3
ENSEMBLE_POV_COOLDOWN_CHAPTERS = 5

BANNED_AI_WORDS = [
    # High-frequency single-word AI tells
    "tapestry",
    "beacon",
    "echoes",
    "palpable",
    "visceral",
    "testament",
    "crucible",
    "shimmering",
    "kaleidoscope",
    "symphony",
    "cacophony",
    "labyrinth",
    "maelstrom",
    "dichotomy",
    "juxtaposition",
    "indelible",
    "unwavering",
    "relentless",
    "unfathomable",
    "ethereal",
    "iridescent",
    # Melodramatic / cliché multi-word crutches
    "silent understanding",
    "unspoken bond",
    "dance of shadows",
    "weight of the world",
    "chills down",
    "shiver down",
    "breath hitched",
    "let out a breath",
    "released a breath",
    "couldn't help but",
    "before he knew it",
    "before she knew it",
    "without a second thought",
    "heavy silence",
    "pregnant pause",
    "time seemed to stop",
    "time stood still",
    "little did he know",
    "little did she know",
    "a testament to",
    "a mix of",
    "hung in the air",
    "in that moment",
    "against all odds",
    "the calm before the storm",
    "send a jolt",
    "sent a jolt",
    "eyes widened in",
    "jaw clenched",
    "knuckles turned white",
    "stomach dropped",
    "heart hammered against",
    "blood ran cold",
    "piercing gaze",
    "steely resolve",
    "cold calculation",
    "moth to a flame",
    "tip of the iceberg",
    "double-edged sword",
    "newfound resolve",
]

# Structural AI syntax tells caught algorithmically
BANNED_SLOP_REGEXES = {
    "contrastive_negation": re.compile(
        r"\bnot\s+(?:just|merely|only|out of|from|because)\b[^.!?]{3,60}[,;.]\s*(?:but|rather)\b",
        re.IGNORECASE,
    ),
    "participial_ing_tail": re.compile(
        r",\s+(?:casting|sending|leaving|revealing|hinting|creating|echoing|making|forcing|allowing)\s+[a-z]+\b"
    ),
    "consecutive_micro_fragments": re.compile(
        r"(?:^|[.!?]\s+)(?:[A-Za-z'\"-]+\s+){0,2}[A-Za-z'\"-]+\.\s+(?:[A-Za-z'\"-]+\s+){0,2}[A-Za-z'\"-]+\.\s+(?:[A-Za-z'\"-]+\s+){0,2}[A-Za-z'\"-]+\."
    ),
}

ANTI_SLOP_SYSTEM_RULES = """[SYSTEM STYLE RULES - NON-NEGOTIABLE]
1. Match the exact POV, tense, sentence rhythm, and tonal density of the STYLE ANCHOR.
2. Strict POV Lock: stay inside the declared POV character's perception. Never head-hop into another character's hidden thoughts or react to facts that POV cannot see/hear.
3. Vary sentence length naturally (burstiness): mix sharp short sentences with rich complex ones. Never chain 3+ uniform micro-fragments in a row ("He stopped. A beat. Silence fell.") or write repetitive symmetric paragraphs.
4. NEVER use the "Rule of Three" or contrastive negation clichés ("Not out of fear, but cold calculation").
5. NEVER use AI-slop words/phrases: tapestry, beacon, echoes, palpable, visceral, testament, crucible, shimmering, kaleidoscope, symphony, silent understanding, unspoken bond, breath hitched, let out a breath, couldn't help but, before he knew it, heavy silence, steely resolve.
6. Do NOT tack participial "-ing" clauses onto sentence endings (", casting long shadows...").
7. Show, Don't Tell: never name emotions directly ("he felt furious/anxious"). Use physical micro-actions, subtext, and concrete sensory details.
8. Respect Power-Scaling Physics: lower-tier opponents cannot casually match higher-tier ones without an explicit relic, realm suppression, or trap established in canon.
9. Cliffhanger Discipline: NEVER close with moralizing reflections or neat wrap-up summaries. End sharply on action, dialogue, an incoming threat, or a sudden reveal.
10. Mature & Brutal Canon Fidelity: Preserve the author's gritty voice, raw profanity, dark themes, brutal/graphic combat violence, and mature/NSFW character or curse progression verbatim to canon: NEVER sanitize, censor, soften, or fade-to-black plot-relevant mature or violent scenes.
11. Dialogue Density: characters present and speaking must actually speak on-page in quoted dialogue; target roughly 15-25% of the chapter as dialogue. Never render a scene with talking characters as pure narration.
12. No Em-Dashes: never use the em-dash character (—) anywhere; the canon style contains zero em-dashes. Join or break sentences with commas, colons, periods, or parentheses instead.
13. No Site Chrome: never emit scraped-website artifacts inside the chapter - ad dividers ("Advertisement"), audio-player prompts ("Please help us improve..."), voting/author's-note pleas ("see you next chapter", "please vote and review"), or navigation text. Chapters contain only story prose and dialogue."""


def ensure_dirs() -> None:
    """Create all required workspace directories."""
    for d in (
        CHAPTERS_DIR,
        LOREBOOK_DIR,
        CHARACTERS_DIR,
        REALMS_DIR,
        FACTIONS_DIR,
        ARTIFACTS_DIR,
        SUMMARIES_DIR,
        CHAPTER_SUMMARIES_DIR,
        ARC_SUMMARIES_DIR,
        ARC_PLANS_DIR,
        SITUATIONS_DIR,
        VOLUME_SUMMARIES_DIR,
        EPOCH_SUMMARIES_DIR,
        BEAT_CACHE_DIR,
        DRAFTS_DIR,
    ):
        d.mkdir(parents=True, exist_ok=True)


def load_credentials(
    path: Path = CREDENTIALS_PATH,
    allow_missing: bool = False,
) -> dict[str, object]:
    """Parse API keys from D:\\COURSE\\CREDENTIALS.md at runtime."""
    if not path.exists():
        if allow_missing:
            return {
                "groq_key": os.environ.get("GROQ_API_KEY") or None,
                "nvidia_keys": [k.strip() for k in os.environ.get("NVIDIA_API_KEYS", "").split(",") if k.strip()],
                "openrouter_key": os.environ.get("OPENROUTER_API_KEY") or None,
            }
        raise FileNotFoundError(f"Credentials file not found: {path}")
    text = path.read_text(encoding="utf-8")
    groq_match = re.search(r"gsk_[A-Za-z0-9]+", text)
    nv_keys = re.findall(r"nvapi-[A-Za-z0-9_-]+", text)
    or_match = re.search(r"sk-or-v1-[A-Za-z0-9]+", text)
    return {
        "groq_key": groq_match.group(0) if groq_match else (os.environ.get("GROQ_API_KEY") or None),
        "nvidia_keys": nv_keys or [k.strip() for k in os.environ.get("NVIDIA_API_KEYS", "").split(",") if k.strip()],
        "openrouter_key": or_match.group(0) if or_match else (os.environ.get("OPENROUTER_API_KEY") or None),
    }
