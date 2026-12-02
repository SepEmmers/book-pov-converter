"""
Surgical Third-Person -> First-Person POV Converter for The Liveship Traders (EPUB).

Architecture (True Span-Classification — zero free-text rewriting):
1. Dialogue (‘...’) is masked as [Q0], [Q1], ... before the model sees the paragraph.
2. Python finds every candidate span in the narration (POV character's name/possessive,
   third-person pronouns he/him/his/himself/she/her/hers/herself, and common epithets
   like "the captain", "his master", "the tall pirate") and labels them with IDs:
       [0:KENNIT] WALKED THE TIDELINE, heedless of the salt waves that washed around
       [1:his] boots as it licked the sandy beach clean of [2:his] tracks.
3. The AI ONLY classifies each ID into a closed set:
       "I" | "me" | "my" | "mine" | "myself" | "KEEP"
4. Python replaces ONLY those exact character offsets (preserving capitalization and
   all surrounding prose 100% verbatim). It is mathematically impossible for the model
   to rephrase, drop, or hallucinate a single word of Robin Hobb's prose.
"""

from __future__ import annotations

import argparse
import json
import re
import warnings
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from bs4 import BeautifulSoup, XMLParsedAsHTMLWarning

warnings.filterwarnings("ignore", category=XMLParsedAsHTMLWarning)


# ---------------------------------------------------------------------------
# 1. EPUB scene extraction
# ---------------------------------------------------------------------------

@dataclass
class Paragraph:
    index: int
    css_class: str
    text: str


@dataclass
class Scene:
    scene_index: int
    paragraphs: list[Paragraph]


@dataclass
class Span:
    span_id: int
    start: int
    end: int
    text: str


def normalize_paragraph_text(el) -> str:
    text = el.get_text("", strip=False)
    return re.sub(r"\s+", " ", text).strip()


def extract_chapter_scenes(epub_path: str, part_name: str) -> tuple[str, list[Scene]]:
    with zipfile.ZipFile(epub_path) as z:
        soup = BeautifulSoup(z.read(part_name), "xml")

    body = soup.body
    title = ""
    scenes: list[Scene] = []
    current_paras: list[Paragraph] = []
    p_idx = 0

    for child in body.children:
        if not getattr(child, "name", None):
            continue
        cls_list = child.get("class") or []
        if isinstance(cls_list, str):
            cls_list = cls_list.split()
        cls = cls_list[0] if cls_list else ""

        if child.name == "h1":
            title = " ".join(child.get_text(" ", strip=True).split())
            continue
        if child.name != "p":
            continue

        text = normalize_paragraph_text(child)
        if not text or text == "OceanofPDF.com":
            continue

        if cls == "extract" and current_paras:
            scenes.append(Scene(scene_index=len(scenes), paragraphs=current_paras))
            current_paras = []

        current_paras.append(Paragraph(index=p_idx, css_class=cls, text=text))
        p_idx += 1

    if current_paras:
        scenes.append(Scene(scene_index=len(scenes), paragraphs=current_paras))

    return title, scenes


# ---------------------------------------------------------------------------
# 2. UK curly-quote dialogue masker
# ---------------------------------------------------------------------------

def mask_dialogue(text: str) -> tuple[str, dict[str, str]]:
    placeholders: dict[str, str] = {}
    out: list[str] = []
    i = 0
    n = len(text)
    q_count = 0

    while i < n:
        ch = text[i]
        if ch == "\u2018":  # ‘
            j = i + 1
            close_idx = -1
            while j < n:
                if text[j] == "\u2019":  # ’
                    prev_ch = text[j - 1] if j > 0 else ""
                    next_ch = text[j + 1] if j + 1 < n else ""
                    if next_ch.isalpha():
                        j += 1
                        continue
                    if prev_ch.lower() == "s" and next_ch == " " and j + 2 < n:
                        rest = text[j + 1 :]
                        next_open = rest.find("\u2018")
                        next_close = rest.find("\u2019")
                        if next_close != -1 and (next_open == -1 or next_close < next_open):
                            j += 1
                            continue
                    close_idx = j
                    break
                j += 1

            if close_idx != -1:
                span = text[i : close_idx + 1]
                inner = span[1:-1]
                if " " in inner or any(p in inner for p in ",.?!"):
                    token = f"[Q{q_count}]"
                    placeholders[token] = span
                    out.append(token)
                    q_count += 1
                    i = close_idx + 1
                    continue
        out.append(ch)
        i += 1

    return "".join(out), placeholders


def unmask_dialogue(text: str, placeholders: dict[str, str]) -> str:
    for token, original in placeholders.items():
        text = text.replace(token, original)
    return text


# ---------------------------------------------------------------------------
# 3. Deterministic candidate span tagger & applier
# ---------------------------------------------------------------------------

ALLOWED_REPLACEMENTS = {"I", "me", "my", "mine", "myself", "KEEP"}

EPITHET_NOUNS = (
    "captain|master|pirate|boy|girl|woman|man|trader|merchant|priest|acolyte|"
    "sailor|mate|daughter|son|wife|husband|mother|father|ship"
)


def build_candidate_regex(pov: str) -> re.Pattern[str]:
    parts: list[str] = []
    if pov and pov != "Unknown":
        esc = re.escape(pov)
        # POV name + optional possessive (Kennit’s / Kennit's / Kennit)
        parts.append(rf"\b{esc}(?:[\u2019']s)?\b")
    # Common epithet phrases (e.g. "the tall pirate", "his captain’s", "his young captain", "the captain", "his master")
    parts.append(
        rf"\b(?:the|his|her)\s+(?:(?:young|older|tall|small|little|other|first|second)\s+)?(?:{EPITHET_NOUNS})(?:[\u2019']s)?\b"
    )
    # Third-person singular pronouns
    parts.append(r"\b(?:he|him|his|himself|she|her|hers|herself)\b")
    return re.compile("|".join(parts), re.I)


def tag_candidate_spans(masked_text: str, pov: str) -> tuple[str, list[Span]]:
    """
    Find all candidate spans outside [Q#] placeholders and wrap them as [0:text], [1:text], ...
    """
    pattern = build_candidate_regex(pov)
    # Find [Q#] intervals so we never match inside them
    quote_ranges = [(m.start(), m.end()) for m in re.finditer(r"\[Q\d+\]", masked_text)]

    def in_quote(s: int, e: int) -> bool:
        return any(qs <= s and e <= qe for qs, qe in quote_ranges)

    spans: list[Span] = []
    out: list[str] = []
    last = 0
    for m in pattern.finditer(masked_text):
        if in_quote(m.start(), m.end()):
            continue
        sid = len(spans)
        spans.append(Span(span_id=sid, start=m.start(), end=m.end(), text=m.group(0)))
        out.append(masked_text[last : m.start()])
        out.append(f"[{sid}:{m.group(0)}]")
        last = m.end()
    out.append(masked_text[last:])
    return "".join(out), spans


def match_case(original: str, replacement: str) -> str:
    if replacement == "I":
        return "I"
    if original.isupper() and len(original) > 1:
        return replacement.upper()
    if original[0].isupper():
        return replacement[0].upper() + replacement[1:]
    return replacement


def apply_classifications(
    masked_text: str,
    spans: list[Span],
    decisions: dict[str, str],
) -> tuple[str, list[str], list[str]]:
    """
    Apply closed-set classifications by exact character offsets (reverse order).
    Returns (patched_text, applied_log, warnings).
    """
    result = masked_text
    applied: list[str] = []
    notes: list[str] = []

    for sp in reversed(spans):
        raw = str(decisions.get(str(sp.span_id), "KEEP")).strip()
        # Normalize common case variations
        norm = "I" if raw.upper() == "I" else ("KEEP" if raw.upper() == "KEEP" else raw.lower())
        if norm not in ALLOWED_REPLACEMENTS:
            notes.append(f"REJECTED invalid class for [{sp.span_id}:{sp.text}]: {raw!r}")
            continue
        if norm == "KEEP":
            continue
        rep = match_case(sp.text, norm)
        result = result[: sp.start] + rep + result[sp.end :]
        applied.append(f"`[{sp.span_id}:{sp.text}]` → `{rep}`")

    applied.reverse()
    return result, applied, notes


# ---------------------------------------------------------------------------
# 4. Pluggable AI backends
# ---------------------------------------------------------------------------

CLASSIFIER_SYSTEM_PROMPT = """You are a precise coreference classifier for converting third-person-limited fiction to first-person.

You will receive a paragraph where candidate words/phrases are tagged with numeric IDs like [0:Kennit], [1:his], [2:the captain].
For EACH numeric ID, decide whether that tagged span refers to the POV CHARACTER or to SOMEONE ELSE (or an inanimate thing).

RULES:
- If the span refers to the POV CHARACTER, output one of: "I", "me", "my", "mine", "myself" matching its grammatical role:
  * Subject (e.g., "Kennit walked", "he bent", "the captain concluded"): "I"
  * Object (e.g., "rewarded him", "put him ashore", "glanced at his master", "back to the captain"): "me"
  * Possessive determiner (e.g., "his boots", "Kennit’s heels", "his captain’s fist"): "my"
  * Possessive pronoun (e.g., "it was his"): "mine"
  * Reflexive (e.g., "to himself"): "myself"
- If the span refers to ANY OTHER character (e.g., Gankis, Opal, a ship, an animal, or "any man"), output "KEEP".
- Note: For phrases like "his master" or "his captain’s" where "his" is another character (Gankis) and "master/captain" is the POV character (Kennit), the whole phrase refers to Kennit -> output "me" (for "his master") or "my" (for "his captain’s").
- Output ONLY a flat JSON object mapping EVERY span ID string to one of: "I", "me", "my", "mine", "myself", "KEEP".
Example: {"0": "I", "1": "my", "2": "KEEP"}
"""


def call_model(
    backend: str,
    model: str,
    user_prompt: str,
    base_url: str | None = None,
    system_prompt: str = CLASSIFIER_SYSTEM_PROMPT,
) -> dict[str, Any]:
    if backend == "ollama":
        import requests

        url = (base_url or "http://127.0.0.1:11434").rstrip("/") + "/api/chat"
        payload: dict[str, Any] = {
            "model": model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "format": "json",
            "stream": False,
            "options": {"temperature": 0},
        }
        if "gemma4" in model.lower() or "qwen3" in model.lower():
            payload["think"] = False
        resp = requests.post(url, json=payload, timeout=180)
        resp.raise_for_status()
        content = (resp.json().get("message", {}).get("content") or "").strip()
        if not content:
            return {}
        m = re.search(r"\{.*\}", content, re.S)
        return json.loads(m.group(0) if m else content)

    if backend == "openai":
        from openai import OpenAI

        client = OpenAI(base_url=base_url) if base_url else OpenAI()
        resp = client.chat.completions.create(
            model=model,
            temperature=0,
            response_format={"type": "json_object"},
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        )
        return json.loads(resp.choices[0].message.content)

    if backend == "gemini":
        from google import genai
        from google.genai import types

        client = genai.Client()
        resp = client.models.generate_content(
            model=model,
            contents=user_prompt,
            config=types.GenerateContentConfig(
                system_instruction=system_prompt,
                temperature=0,
                response_mime_type="application/json",
            ),
        )
        return json.loads(resp.text)

    if backend == "anthropic":
        import anthropic

        client = anthropic.Anthropic()
        resp = client.messages.create(
            model=model,
            max_tokens=1024,
            temperature=0,
            system=system_prompt,
            messages=[{"role": "user", "content": user_prompt}],
        )
        text = resp.content[0].text
        m = re.search(r"\{.*\}", text, re.S)
        return json.loads(m.group(0) if m else text)

    raise ValueError(f"Unknown backend: {backend}")


def detect_pov_character(backend: str, model: str, scene: Scene, base_url: str | None) -> str:
    sample = "\n\n".join(p.text for p in scene.paragraphs[:6])
    prompt = (
        "Identify the single third-person-limited POV character for this scene.\n"
        'Return ONLY JSON: {"pov_character": "Name"}\n\n'
        f"SCENE EXCERPT:\n{sample}"
    )
    data = call_model(
        backend,
        model,
        prompt,
        base_url,
        system_prompt="You identify the POV character of a novel scene and return valid JSON only.",
    )
    return str(data.get("pov_character", "Unknown"))


# ---------------------------------------------------------------------------
# 5. CLI
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Surgical span-classification POV converter")
    parser.add_argument("--epub", default="work/liveship.epub")
    parser.add_argument("--part", default="text/part0007.html")
    parser.add_argument("--scene", type=int, default=0)
    parser.add_argument("--limit", type=int, default=12)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--backend", choices=["ollama", "openai", "gemini", "anthropic"], default="ollama")
    parser.add_argument("--model", default="emporium-medium:latest")
    parser.add_argument("--base-url", default=None)
    parser.add_argument("--pov", default=None)
    parser.add_argument("--out", default="work/chapter1_preview.md")
    args = parser.parse_args()

    title, scenes = extract_chapter_scenes(args.epub, args.part)
    print(f"Chapter: {title} | Scenes: {len(scenes)}")
    scene = scenes[args.scene]
    paras = scene.paragraphs[: args.limit]

    if args.dry_run:
        pov = args.pov or "Kennit"
        for p in paras:
            masked, _ = mask_dialogue(p.text)
            tagged, spans = tag_candidate_spans(masked, pov)
            print(f"[P{p.index}] ({len(spans)} spans) {tagged}")
        return

    pov = args.pov or detect_pov_character(args.backend, args.model, scene, args.base_url)
    print(f"Detected POV character for Scene {args.scene}: {pov}")

    md_lines = [
        f"# POV Conversion Preview: {title} (Scene {args.scene} — {pov})",
        "",
        f"Backend: `{args.backend}` | Model: `{args.model}` | Mode: **Strict Span Classification**",
        "",
    ]

    context_window: list[str] = []
    for p in paras:
        masked, qmap = mask_dialogue(p.text)
        tagged, spans = tag_candidate_spans(masked, pov)

        if not spans:
            final_text = p.text
            applied: list[str] = []
            notes: list[str] = []
        else:
            prev_ctx = "\n".join(context_window[-2:])
            user_prompt = (
                f"POV CHARACTER: {pov}\n\n"
                f"PREVIOUS CONTEXT (for coreference only):\n{prev_ctx or '(start of scene)'}\n\n"
                f"TAGGED PARAGRAPH:\n{tagged}\n\n"
                f"Classify span IDs 0..{len(spans) - 1}."
            )
            decisions = call_model(args.backend, args.model, user_prompt, args.base_url)
            patched_masked, applied, notes = apply_classifications(masked, spans, decisions)
            final_text = unmask_dialogue(patched_masked, qmap)

        context_window.append(p.text)

        md_lines.append(f"### Paragraph {p.index}")
        md_lines.append(f"**Original:** {p.text}")
        md_lines.append("")
        md_lines.append(f"**First-Person:** {final_text}")
        if applied:
            md_lines.append("")
            md_lines.append(f"*Classified ({len(applied)}/{len(spans)} changed):* " + ", ".join(applied))
        elif spans:
            md_lines.append("")
            md_lines.append(f"*Classified (0/{len(spans)} changed — all KEEP)*")
        if notes:
            md_lines.append(f"*Guardrail notes:* {'; '.join(notes)}")
        md_lines.append("\n---\n")

        print(f"  [P{p.index}] {len(applied)}/{len(spans)} spans changed" + (f" ({len(notes)} warnings)" if notes else ""))

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(md_lines), encoding="utf-8")
    print(f"\nSaved side-by-side preview to: {out_path.resolve()}")


if __name__ == "__main__":
    main()
