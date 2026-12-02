"""
Fast, Zero-LLM Third-Person -> First-Person POV Converter using Small Classification Models:
- FCoref (DistilRoBERTa ~110M coreference model) to cluster entity mentions across a scene
- spaCy (en_core_web_sm) for grammatical role (subject/object/possessive/reflexive) & verb agreement
- UK curly-quote dialogue masker so spoken lines are 100% untouched

Usage:
    python pov_coref.py --part text/part0007.html --out work/chapter1_coref_preview.md
"""

from __future__ import annotations

import argparse
import re
import time
from collections import Counter
from pathlib import Path

import spacy
from fastcoref import FCoref

from pov_convert import (
    Paragraph,
    Scene,
    extract_chapter_scenes,
    mask_dialogue,
    match_case,
    unmask_dialogue,
)

# Verbs that strongly signal the third-person-limited POV character
POV_VERBS = {
    "feel", "think", "wonder", "know", "see", "hear", "watch", "notice",
    "realize", "remember", "sense", "believe", "suspect", "wish", "hope",
    "want", "hate", "fear", "suppose", "consider", "decide", "dismiss",
    "observe", "query", "snort", "pause", "walk", "look", "stare", "gaze",
}

PRESENT_VERB_MAP = {
    "is": "am",
    "has": "have",
    "does": "do",
    "goes": "go",
}


def pick_pov_cluster(
    doc,
    clusters: list[list[tuple[int, int]]],
    scene_text: str,
    quote_ranges: list[tuple[int, int]],
) -> tuple[int, str]:
    """
    Score each coreference cluster to automatically identify the scene's POV character.
    Returns (cluster_index, display_name).
    """
    def in_quote(s: int, e: int) -> bool:
        return any(qs <= s and e <= qe for qs, qe in quote_ranges)

    best_idx = -1
    best_score = -1.0
    best_name = "Unknown"

    for idx, cl in enumerate(clusters):
        narration_mentions = [(s, e) for s, e in cl if not in_quote(s, e)]
        if not narration_mentions:
            continue

        # Check if cluster looks like a person (has he/him/his/she/her/proper noun)
        texts = [scene_text[s:e] for s, e in narration_mentions]
        lower_texts = [t.lower() for t in texts]
        person_pronouns = sum(
            1 for t in lower_texts
            if t in {"he", "him", "his", "himself", "she", "her", "hers", "herself"}
        )
        # Skip inanimate/plural-only clusters ("it", "the island", "they", "the waves")
        non_person = sum(1 for t in lower_texts if t in {"it", "its", "itself", "they", "them", "their"})
        if person_pronouns == 0 and non_person > 0:
            continue

        score = float(len(narration_mentions)) + 0.5 * person_pronouns

        # Bonus for appearing in the first 600 chars of the scene (POV is almost always established immediately)
        if narration_mentions[0][0] < 600:
            score += 6.0

        # Bonus for being the subject of internal/perception verbs
        for s, e in narration_mentions:
            sp = doc.char_span(s, e, alignment_mode="expand")
            if sp is not None:
                head = sp.root
                if head.dep_ in ("nsubj", "nsubjpass") and head.head.lemma_.lower() in POV_VERBS:
                    score += 2.5

        # Pick most common capitalized proper-name mention as label
        PRONOUN_STOPWORDS = {
            "he", "his", "him", "himself", "she", "her", "hers", "herself",
            "the", "a", "an", "it", "its", "they", "them", "their", "i", "me", "my",
            "one", "man", "woman", "boy", "girl", "ship", "pirate", "captain",
        }
        proper_names = [
            re.sub(r"[\u2019']s$", "", t).title()
            for t in texts
            if t and t[0].isupper()
            and re.sub(r"[\u2019']s$", "", t).lower() not in PRONOUN_STOPWORDS
            and len(t.split()) <= 2
        ]
        label = Counter(proper_names).most_common(1)[0][0] if proper_names else "Unknown"

        if score > best_score:
            best_score = score
            best_idx = idx
            best_name = label

    return best_idx, best_name


def determine_replacement(doc, start: int, end: int, mention_text: str) -> str | None:
    """
    Determine the exact first-person replacement ("I", "me", "my", "mine", "myself")
    for a single POV mention span using spaCy's POS & dependency parse.
    """
    low = mention_text.strip().lower()

    # Skip whole-clause accidental spans (> 4 words) to guarantee surgical edits
    if len(mention_text.split()) > 4:
        return None

    # Reflexives
    if low in {"himself", "herself"}:
        return "myself"

    # Unambiguous pronouns
    if low in {"he", "she"}:
        return "I"
    if low == "him":
        return "me"
    if low == "hers":
        return "mine"

    # Possessives ending in 's / ’s (e.g. "Kennit’s", "his captain’s")
    if re.search(r"[\u2019']s$", low):
        return "my"

    sp = doc.char_span(start, end, alignment_mode="expand")
    head = sp.root if sp is not None else None

    if low == "his":
        # "his boots" (possessive determiner) vs "it was his" (possessive pronoun)
        if head is not None and head.dep_ == "poss":
            return "my"
        if sp is not None and end < len(doc.text) and doc.text[end : end + 1] in (" ",):
            # Look at next token
            next_tok = doc[sp.end] if sp.end < len(doc) else None
            if next_tok is not None and next_tok.pos_ in ("NOUN", "PROPN", "ADJ", "ADV", "NUM"):
                return "my"
        return "mine" if (head is not None and head.dep_ in ("attr", "dobj", "pobj", "nsubj")) else "my"

    if low == "her":
        if head is not None and head.dep_ == "poss":
            return "my"
        return "me"

    # Proper noun or epithet ("Kennit", "the captain", "his master", "the tall pirate")
    if head is not None:
        if head.dep_ == "poss":
            return "my"
        if head.dep_ in ("nsubj", "nsubjpass", "csubj", "csubjpass"):
            return "I"
        if head.dep_ in ("dobj", "iobj", "pobj", "obj", "obl", "attr", "dative"):
            return "me"
        # Check if part of a conjunction whose parent is a subject
        if head.dep_ == "conj" and head.head.dep_ in ("nsubj", "nsubjpass"):
            return "I"
        if head.dep_ == "conj" and head.head.dep_ in ("dobj", "pobj", "obj"):
            return "me"

    # Fallback: if followed by a verb/aux, subject -> I, else object -> me
    if sp is not None and sp.end < len(doc) and doc[sp.end].pos_ in ("VERB", "AUX"):
        return "I"
    return "me"


def is_sentence_start(text: str, pos: int) -> bool:
    """Return True if pos is at the start of the text or immediately after sentence-ending punctuation."""
    prefix = text[:pos].rstrip()
    if not prefix:
        return True
    return prefix[-1] in ".?!…\n"


def format_replacement(full_text: str, start: int, mention_text: str, rep: str) -> str:
    """Apply proper capitalization: 'I' is always uppercase; others only at sentence start."""
    if rep == "I":
        return "I"
    if is_sentence_start(full_text, start):
        return rep[0].upper() + rep[1:]
    return rep.lower()


def find_dialogue_ranges(text: str) -> list[tuple[int, int]]:
    """
    Return character (start, end) ranges of spoken dialogue spans.
    Automatically handles both US double quotes (“...” / "...") and UK single curly quotes (‘...’).
    """
    ranges: list[tuple[int, int]] = []

    # 1. Double curly quotes “...” (US standard)
    for m in re.finditer(r"\u201c[^\u201d]*\u201d", text):
        ranges.append((m.start(), m.end()))

    # 2. Straight double quotes "..."
    if not ranges and text.count('"') >= 2:
        for m in re.finditer(r'"[^"]*"', text):
            ranges.append((m.start(), m.end()))

    # 3. UK single curly quotes ‘...’ (only if not primarily double-quoted)
    if not ranges:
        i = 0
        n = len(text)
        while i < n:
            if text[i] == "\u2018":
                j = i + 1
                close_idx = -1
                while j < n:
                    if text[j] == "\u2019":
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
                    inner = text[i + 1 : close_idx]
                    if " " in inner or any(p in inner for p in ",.?!"):
                        ranges.append((i, close_idx + 1))
                        i = close_idx + 1
                        continue
            i += 1

    ranges.sort()
    return ranges


def normalize_dropcap_for_parse(text: str) -> str:
    """
    Convert leading ALL-CAPS chapter dropcap phrases (e.g. 'KENNIT WALKED THE TIDELINE,')
    to Title/lower case of IDENTICAL length so spaCy & FCoref parse them accurately.
    """
    m = re.match(r"^([A-Z][A-Z\u2019'\- ]{2,}[A-Z])(?=[,.;:!? ]|$)", text)
    if not m:
        return text
    lead = m.group(1)
    # Keep first char uppercase, lowercase the rest (same exact character count!)
    fixed = lead[0] + lead[1:].lower()
    return fixed + text[len(lead) :]


def convert_scene_coref(
    model: FCoref,
    nlp,
    scene: Scene,
    pov_override: str | None = None,
) -> tuple[str, list[tuple[Paragraph, str, list[str]]]]:
    """
    Convert an entire scene using FCoref + spaCy.
    Feeds the FULL unmasked text to FCoref so dialogue cues ('sir', 'Wintrow')
    improve coreference accuracy, while strictly skipping any edits inside dialogue.
    """
    raw_paras: list[str] = []
    parse_paras: list[str] = []
    offsets: list[tuple[int, int]] = []

    cursor = 0
    for p in scene.paragraphs:
        raw = p.text
        parsed = normalize_dropcap_for_parse(raw)
        raw_paras.append(raw)
        parse_paras.append(parsed)
        offsets.append((cursor, cursor + len(raw)))
        cursor += len(raw) + 2  # "\n\n"

    scene_text_parse = "\n\n".join(parse_paras)
    scene_text_raw = "\n\n".join(raw_paras)
    quote_ranges = find_dialogue_ranges(scene_text_raw)

    # Run FCoref on the full scene with dialogue context visible
    preds = model.predict(texts=[scene_text_parse])
    clusters = preds[0].get_clusters(as_strings=False)

    doc = nlp(scene_text_parse)

    if pov_override:
        best_idx = -1
        best_hits = 0
        for idx, cl in enumerate(clusters):
            hits = sum(1 for s, e in cl if pov_override.lower() in scene_text_raw[s:e].lower())
            if hits > best_hits:
                best_hits = hits
                best_idx = idx
        pov_name = pov_override
    else:
        best_idx, pov_name = pick_pov_cluster(doc, clusters, scene_text_raw, quote_ranges)

    def overlaps_quote(s: int, e: int) -> bool:
        return any(s < qe and e > qs for qs, qe in quote_ranges)

    pov_spans: list[tuple[int, int]] = []
    if best_idx != -1:
        for s, e in clusters[best_idx]:
            if overlaps_quote(s, e):
                continue
            pov_spans.append((s, e))

    # Deduplicate overlapping spans
    pov_spans.sort(key=lambda x: (x[0], -(x[1] - x[0])))
    filtered_spans: list[tuple[int, int]] = []
    for s, e in pov_spans:
        if filtered_spans and s < filtered_spans[-1][1]:
            continue
        filtered_spans.append((s, e))

    # Map each span to its paragraph and compute replacement
    para_edits: dict[int, list[tuple[int, int, str, str]]] = {i: [] for i in range(len(scene.paragraphs))}
    for s, e in filtered_spans:
        for pi, (ps, pe) in enumerate(offsets):
            if ps <= s and e <= pe:
                mention_text = scene_text_raw[s:e]
                rep = determine_replacement(doc, s, e, mention_text)
                if rep:
                    cased = format_replacement(raw_paras[pi], s - ps, mention_text, rep)
                    para_edits[pi].append((s - ps, e - ps, mention_text, cased))
                    if rep == "I":
                        sp = doc.char_span(s, e, alignment_mode="expand")
                        if sp is not None and sp.end < len(doc):
                            nxt = doc[sp.end]
                            if nxt.tag_ == "VBZ" and nxt.text.lower() in PRESENT_VERB_MAP:
                                vs, ve = nxt.idx - ps, nxt.idx + len(nxt.text) - ps
                                vrep = format_replacement(
                                    raw_paras[pi], vs, nxt.text, PRESENT_VERB_MAP[nxt.text.lower()]
                                )
                                para_edits[pi].append((vs, ve, nxt.text, vrep))
                break

    results: list[tuple[Paragraph, str, list[str]]] = []
    for pi, p in enumerate(scene.paragraphs):
        raw = raw_paras[pi]
        edits = sorted(para_edits[pi], key=lambda x: x[0], reverse=True)
        patched = raw
        log: list[str] = []
        for s, e, orig, rep in edits:
            patched = patched[:s] + rep + patched[e:]
            log.append(f"`{orig}` → `{rep}`")
        log.reverse()
        results.append((p, patched, log))

    return pov_name, results


def main() -> None:
    parser = argparse.ArgumentParser(description="Fast small-model (FCoref + spaCy) POV converter")
    parser.add_argument("--epub", default="work/liveship.epub")
    parser.add_argument("--part", default="text/part0007.html")
    parser.add_argument("--scene", type=int, default=None, help="Specific scene index (default: all scenes)")
    parser.add_argument("--limit", type=int, default=None, help="Max paragraphs per scene to write to preview")
    parser.add_argument("--out", default="work/chapter1_coref_preview.md")
    args = parser.parse_args()

    t0 = time.time()
    print("Loading spaCy (en_core_web_sm) and FCoref (DistilRoBERTa ~110M)...")
    nlp = spacy.load("en_core_web_sm")
    coref_model = FCoref(device="cpu")
    print(f"Models loaded in {time.time() - t0:.1f}s")

    title, scenes = extract_chapter_scenes(args.epub, args.part)
    print(f"Chapter: {title} | Scenes: {len(scenes)}")

    target_scenes = [scenes[args.scene]] if args.scene is not None else scenes

    md_lines = [
        f"# Fast Small-Model POV Conversion: {title}",
        "",
        "Model: `FCoref` (DistilRoBERTa ~110M) + `spaCy` (`en_core_web_sm`) — **Zero LLM / Zero Prose Rewriting**",
        "",
    ]

    total_paras = 0
    total_edits = 0
    t_run = time.time()

    for scene in target_scenes:
        ts = time.time()
        pov_name, results = convert_scene_coref(coref_model, nlp, scene)
        elapsed = time.time() - ts
        scene_edits = sum(len(log) for _, _, log in results)
        total_paras += len(results)
        total_edits += scene_edits
        print(
            f"  Scene {scene.scene_index} (POV: {pov_name}): "
            f"{len(results)} paragraphs, {scene_edits} edits in {elapsed:.2f}s"
        )

        md_lines.append(f"## Scene {scene.scene_index} — {pov_name}")
        md_lines.append("")

        shown = results[: args.limit] if args.limit else results
        for p, final_text, log in shown:
            md_lines.append(f"### Paragraph {p.index}")
            md_lines.append(f"**Original:** {p.text}")
            md_lines.append("")
            md_lines.append(f"**First-Person:** {final_text}")
            if log:
                md_lines.append("")
                md_lines.append(f"*Edits ({len(log)}):* " + ", ".join(log))
            md_lines.append("\n---\n")

    print(
        f"DONE! Converted {total_paras} paragraphs ({total_edits} surgical edits) "
        f"in {time.time() - t_run:.2f}s total."
    )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(md_lines), encoding="utf-8")
    print(f"Saved preview to: {out_path.resolve()}")


if __name__ == "__main__":
    main()
