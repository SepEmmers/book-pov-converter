"""
Full-Trilogy HTML-Preserving Third-Person -> First-Person EPUB/AZW3 Converter.

- Uses FCoref (90.5M DistilRoBERTa coreference model) + spaCy (en_core_web_sm)
- Zero generative LLM / zero prose rewriting
- Preserves 100% of EPUB HTML tags (italics <em>/<i>, dropcaps, page anchors, CSS)
- Inserts subtle POV headers (— Kennit —, — Wintrow —, — Althea —) at scene breaks
- Checkpoints every chapter to work/converted_parts/ so runs are resumable
- Repacks to .epub and converts to .azw3 via Calibre

Usage:
    python convert_epub.py
    python convert_epub.py --max-chapters 3   # quick test
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import time
import warnings
import zipfile
from pathlib import Path

import spacy
from bs4 import BeautifulSoup, NavigableString, XMLParsedAsHTMLWarning
from fastcoref import FCoref, LingMessCoref

from pov_coref import (
    PRESENT_VERB_MAP,
    determine_replacement,
    find_dialogue_ranges,
    format_replacement,
    normalize_dropcap_for_parse,
    pick_pov_cluster,
)

warnings.filterwarnings("ignore", category=XMLParsedAsHTMLWarning)

SCENE_BREAK_CLASSES = {"extract", "noindentfirst"}


# ---------------------------------------------------------------------------
# 1. HTML-preserving text node mapping & patching
# ---------------------------------------------------------------------------

def get_text_nodes_and_raw(p_el) -> tuple[list[tuple[NavigableString, int, int]], str]:
    """Return all NavigableString nodes inside <p> with their exact (start, end) offsets."""
    nodes: list[tuple[NavigableString, int, int]] = []
    parts: list[str] = []
    cursor = 0
    for desc in p_el.descendants:
        if isinstance(desc, NavigableString):
            s = str(desc)
            if not s:
                continue
            nodes.append((desc, cursor, cursor + len(s)))
            parts.append(s)
            cursor += len(s)
    return nodes, "".join(parts)


def apply_edits_to_p_element(p_el, edits: list[tuple[int, int, str]]) -> None:
    """
    Apply character-offset edits [(start, end, replacement), ...] directly to
    the NavigableString nodes of a <p> element, preserving all inline HTML tags.
    """
    if not edits:
        return

    # Sort descending by start offset so earlier offsets never shift
    for start, end, rep in sorted(edits, key=lambda x: x[0], reverse=True):
        nodes, _ = get_text_nodes_and_raw(p_el)
        first_written = False
        for node, ns, ne in nodes:
            if ne <= start or ns >= end:
                continue
            s = str(node)
            ov_start = max(start, ns) - ns
            ov_end = min(end, ne) - ns
            if not first_written:
                new_s = s[:ov_start] + rep + s[ov_end:]
                first_written = True
            else:
                new_s = s[:ov_start] + s[ov_end:]
            node.replace_with(NavigableString(new_s))


# ---------------------------------------------------------------------------
# 2. Scene splitting across all 3 books
# ---------------------------------------------------------------------------

def is_story_chapter(soup: BeautifulSoup) -> bool:
    body = soup.body
    if not body:
        return False
    ps = body.find_all("p")
    text = " ".join(body.get_text(" ", strip=True).split())
    return len(text) > 2500 and len(ps) >= 5


def get_story_paragraphs(soup: BeautifulSoup) -> list:
    """Return all content <p> elements in document order (excluding OceanofPDF footer)."""
    ps = []
    for p in soup.body.find_all("p"):
        txt = " ".join(p.get_text(" ", strip=True).split())
        if not txt or txt == "OceanofPDF.com":
            continue
        ps.append(p)
    return ps


def split_into_scenes(p_elements: list) -> list[tuple[list, bool]]:
    """
    Split chapter <p> elements into scenes.
    Returns list of (scene_p_elements, is_explicit_scene_break).
    - Book 1 uses <p class="extract">
    - Book 3 uses <p class="noindentfirst">
    - Book 2 uses uniform <p class="noindent">: if no explicit break tags exist and
      the chapter is long (>40 paragraphs), split into ~35-paragraph chunks so
      mid-chapter POV switches are still caught cleanly.
    """
    has_explicit_breaks = False
    for p in p_elements[1:]:
        cls = p.get("class") or []
        cls_set = {cls} if isinstance(cls, str) else set(cls)
        if cls_set & SCENE_BREAK_CLASSES:
            has_explicit_breaks = True
            break

    if has_explicit_breaks:
        scenes: list[tuple[list, bool]] = []
        current: list = []
        for idx, p in enumerate(p_elements):
            cls = p.get("class") or []
            cls_set = {cls} if isinstance(cls, str) else set(cls)
            if idx > 0 and (cls_set & SCENE_BREAK_CLASSES) and current:
                scenes.append((current, True))
                current = []
            current.append(p)
        if current:
            scenes.append((current, True))
        return scenes

    # Book 2 (or single-scene chapter): chunk at ~35 paragraphs for FCoref memory & POV switch detection
    if len(p_elements) <= 45:
        return [(p_elements, True)]

    chunk_size = 35
    chunks: list[tuple[list, bool]] = []
    for i in range(0, len(p_elements), chunk_size):
        chunks.append((p_elements[i : i + chunk_size], i == 0))
    return chunks


# ---------------------------------------------------------------------------
# 3. Coref conversion on a scene's <p> elements
# ---------------------------------------------------------------------------

MAX_CHUNK_CHARS = 10_000  # Safely under Longformer/LingMessCoref 4096-token limit


def detect_best_device() -> tuple[str, str, int]:
    """
    Auto-detect CUDA GPU vs CPU.
    Returns (device_str, display_label, recommended_max_chunk_chars).
    """
    import torch

    if torch.cuda.is_available():
        name = torch.cuda.get_device_name(0)
        vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        # Keep peak Longformer attention memory safe on 4GB cards like GTX 1650
        chunk_chars = 6_500 if vram_gb <= 4.5 else MAX_CHUNK_CHARS
        return "cuda:0", f"CUDA ({name}, {vram_gb:.1f} GB VRAM)", chunk_chars
    return "cpu", "CPU", MAX_CHUNK_CHARS


def _chunk_paragraphs(p_elements: list, max_chars: int = MAX_CHUNK_CHARS) -> list[list]:
    """Split a scene's paragraphs into chunks that stay safely under max_chars."""
    chunks: list[list] = []
    current: list = []
    cur_len = 0
    for p in p_elements:
        plen = len(p.get_text("", strip=False)) + 2
        if current and cur_len + plen > max_chars:
            chunks.append(current)
            current = [p]
            cur_len = plen
        else:
            current.append(p)
            cur_len += plen
    if current:
        chunks.append(current)
    return chunks


def _convert_single_chunk(
    coref_model,
    nlp,
    context_paras: list,
    target_paras: list,
    pov_hint: str | None = None,
) -> tuple[str, int]:
    """
    Run coref on (context_paras + target_paras) so pronouns at the start of target_paras
    resolve cleanly, but ONLY apply edits to target_paras.
    """
    all_paras = context_paras + target_paras
    ctx_count = len(context_paras)

    raw_paras: list[str] = []
    parse_paras: list[str] = []
    offsets: list[tuple[int, int]] = []

    cursor = 0
    for p in all_paras:
        _, raw = get_text_nodes_and_raw(p)
        raw_same_len = re.sub(r"[\r\n\t]", " ", raw)
        parsed = normalize_dropcap_for_parse(raw_same_len)
        raw_paras.append(raw_same_len)
        parse_paras.append(parsed)
        offsets.append((cursor, cursor + len(raw_same_len)))
        cursor += len(raw_same_len) + 2

    scene_text_parse = "\n\n".join(parse_paras)
    scene_text_raw = "\n\n".join(raw_paras)
    quote_ranges = find_dialogue_ranges(scene_text_raw)

    preds = coref_model.predict(texts=[scene_text_parse])
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass
    if not preds:
        return pov_hint or "Unknown", 0

    clusters = preds[0].get_clusters(as_strings=False)
    doc = nlp(scene_text_parse)

    # If we already know the scene's POV character from chunk 0, prefer the cluster matching it
    best_idx = -1
    pov_name = pov_hint or "Unknown"
    if pov_hint and pov_hint != "Unknown":
        best_hits = 0
        for idx, cl in enumerate(clusters):
            hits = sum(1 for s, e in cl if pov_hint.lower() in scene_text_raw[s:e].lower())
            if hits > best_hits:
                best_hits = hits
                best_idx = idx
    if best_idx == -1:
        best_idx, pov_name = pick_pov_cluster(doc, clusters, scene_text_raw, quote_ranges)

    def overlaps_quote(s: int, e: int) -> bool:
        return any(s < qe and e > qs for qs, qe in quote_ranges)

    pov_spans: list[tuple[int, int]] = []
    if best_idx != -1:
        for s, e in clusters[best_idx]:
            if overlaps_quote(s, e):
                continue
            pov_spans.append((s, e))

    pov_spans.sort(key=lambda x: (x[0], -(x[1] - x[0])))
    filtered_spans: list[tuple[int, int]] = []
    for s, e in pov_spans:
        if filtered_spans and s < filtered_spans[-1][1]:
            continue
        filtered_spans.append((s, e))

    para_edits: dict[int, list[tuple[int, int, str]]] = {i: [] for i in range(len(all_paras))}
    total_edits = 0

    for s, e in filtered_spans:
        for pi, (ps, pe) in enumerate(offsets):
            if pi < ctx_count:
                continue  # Never edit carry-over context paragraphs
            if ps <= s and e <= pe:
                mention_text = scene_text_raw[s:e]
                rep = determine_replacement(doc, s, e, mention_text)
                if rep:
                    cased = format_replacement(raw_paras[pi], s - ps, mention_text, rep)
                    para_edits[pi].append((s - ps, e - ps, cased))
                    total_edits += 1
                    if rep == "I":
                        sp = doc.char_span(s, e, alignment_mode="expand")
                        if sp is not None and sp.end < len(doc):
                            nxt = doc[sp.end]
                            if nxt.tag_ == "VBZ" and nxt.text.lower() in PRESENT_VERB_MAP:
                                vs, ve = nxt.idx - ps, nxt.idx + len(nxt.text) - ps
                                if 0 <= vs < ve <= len(raw_paras[pi]):
                                    vrep = format_replacement(
                                        raw_paras[pi], vs, nxt.text, PRESENT_VERB_MAP[nxt.text.lower()]
                                    )
                                    para_edits[pi].append((vs, ve, vrep))
                                    total_edits += 1
                break

    for pi in range(ctx_count, len(all_paras)):
        if para_edits[pi]:
            apply_edits_to_p_element(all_paras[pi], para_edits[pi])

    return pov_name, total_edits


def convert_scene_elements(
    coref_model,
    nlp,
    p_elements: list,
    max_chunk_chars: int = MAX_CHUNK_CHARS,
) -> tuple[str, int]:
    """
    Run coref + spaCy on a scene's BeautifulSoup <p> elements, automatically sub-chunking
    long scenes so LingMessCoref never exceeds its 4096-token limit or GPU VRAM.
    """
    chunks = _chunk_paragraphs(p_elements, max_chunk_chars)
    pov_name = "Unknown"
    total_edits = 0

    for idx, chunk in enumerate(chunks):
        # Keep up to 2 short trailing paragraphs from previous chunk as read-only context
        ctx = chunks[idx - 1][-2:] if idx > 0 else []
        # Ensure context + chunk still fits safely under MAX_CHUNK_CHARS + 2000
        if ctx and sum(len(p.get_text("", strip=False)) for p in ctx) > 2000:
            ctx = ctx[-1:]
        if ctx and sum(len(p.get_text("", strip=False)) for p in ctx) > 2000:
            ctx = []

        detected, edits = _convert_single_chunk(
            coref_model,
            nlp,
            ctx,
            chunk,
            pov_hint=pov_name if pov_name != "Unknown" else None,
        )
        if pov_name == "Unknown" and detected != "Unknown":
            pov_name = detected
        total_edits += edits

    return pov_name, total_edits


def insert_pov_header(soup: BeautifulSoup, target_p, pov_name: str) -> None:
    """Insert a subtle centered small-caps POV label before a scene's first paragraph."""
    if not pov_name or pov_name == "Unknown" or len(pov_name) > 30:
        return
    header = soup.new_tag("p")
    header["style"] = (
        "text-align:center; font-variant:small-caps; letter-spacing:0.12em; "
        "margin:1.3em 0 0.7em 0; font-size:0.9em; color:#555555;"
    )
    header.string = f"— {pov_name} —"
    target_p.insert_before(header)


# ---------------------------------------------------------------------------
# 4. EPUB repacking + Calibre AZW3 conversion
# ---------------------------------------------------------------------------

def repack_epub(
    src_epub: Path,
    converted_dir: Path,
    out_epub: Path,
    custom_title: str | None = None,
) -> None:
    import html as html_lib

    with zipfile.ZipFile(src_epub, "r") as zin, zipfile.ZipFile(out_epub, "w") as zout:
        # EPUB spec requires 'mimetype' first and uncompressed
        if "mimetype" in zin.namelist():
            zout.writestr("mimetype", zin.read("mimetype"), compress_type=zipfile.ZIP_STORED)

        for item in zin.infolist():
            if item.filename == "mimetype":
                continue
            converted_file = converted_dir / item.filename
            if converted_file.is_file():
                data = converted_file.read_bytes()
            else:
                data = zin.read(item.filename)
                # Update book title in content.opf
                if item.filename.endswith(".opf"):
                    txt = data.decode("utf-8", errors="ignore")
                    if custom_title:
                        safe_title = html_lib.escape(custom_title.strip())
                        txt = re.sub(
                            r"(<dc:title[^>]*>)(.*?)(</dc:title>)",
                            lambda m: f"{m.group(1)}{safe_title}{m.group(3)}",
                            txt,
                            count=1,
                            flags=re.S,
                        )
                    else:
                        txt = re.sub(
                            r"(<dc:title[^>]*>)(.*?)(</dc:title>)",
                            r"\1\2 (First-Person Edition)\3",
                            txt,
                            count=1,
                            flags=re.S,
                        )
                    data = txt.encode("utf-8")
            zout.writestr(item, data, compress_type=zipfile.ZIP_DEFLATED)


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert Liveship Traders EPUB/AZW3 to First-Person")
    parser.add_argument("--src-epub", default="work/liveship.epub")
    parser.add_argument("--work-dir", default="work/converted_parts_lingmess")
    parser.add_argument("--model", choices=["lingmess", "fcoref"], default="lingmess", help="Coref model: lingmess (590M, high accuracy) or fcoref (90M, fast)")
    parser.add_argument("--out-epub", default="The_Liveship_Traders_First_Person.epub")
    parser.add_argument("--out-azw3", default="The_Liveship_Traders_First_Person.azw3")
    parser.add_argument("--no-headers", action="store_true", help="Disable — POV — scene headers")
    parser.add_argument("--max-chapters", type=int, default=None, help="Limit chapters (for testing)")
    parser.add_argument("--force", action="store_true", help="Reconvert already checkpointed chapters")
    args = parser.parse_args()

    src_epub = Path(args.src_epub)
    work_dir = Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    log_path = Path(f"work/conversion_summary_{args.model}.json")

    t0 = time.time()
    device, dev_label, chunk_chars = detect_best_device()
    print(f"Loading spaCy (en_core_web_sm) and {args.model} on {dev_label}...")
    nlp = spacy.load("en_core_web_sm")
    nlp.max_length = 2_000_000
    coref_model = LingMessCoref(device=device) if args.model == "lingmess" else FCoref(device=device)
    print(f"Models loaded in {time.time() - t0:.1f}s")

    with zipfile.ZipFile(src_epub, "r") as zin:
        html_files = sorted(
            n for n in zin.namelist() if n.endswith(".html") or n.endswith(".xhtml")
        )
        story_files: list[str] = []
        for h in html_files:
            soup = BeautifulSoup(zin.read(h), "xml")
            if is_story_chapter(soup):
                story_files.append(h)

        if args.max_chapters:
            story_files = story_files[: args.max_chapters]

        print(f"Found {len(story_files)} story chapters to convert.")

        summary: dict[str, dict] = {}
        if log_path.exists() and not args.force:
            try:
                summary = json.loads(log_path.read_text(encoding="utf-8"))
            except Exception:
                summary = {}

        t_start = time.time()
        total_edits = 0
        converted_now = 0

        for idx, h in enumerate(story_files, 1):
            out_file = work_dir / h
            if out_file.exists() and not args.force:
                prev_edits = summary.get(h, {}).get("edits", 0)
                total_edits += prev_edits
                continue

            tc = time.time()
            raw_bytes = zin.read(h)
            soup = BeautifulSoup(raw_bytes, "xml")
            p_elements = get_story_paragraphs(soup)
            scenes = split_into_scenes(p_elements)

            chapter_povs: list[str] = []
            chapter_edits = 0
            last_header_pov: str | None = None

            for scene_ps, is_explicit in scenes:
                pov_name, edits = convert_scene_elements(coref_model, nlp, scene_ps, max_chunk_chars=chunk_chars)
                chapter_edits += edits
                chapter_povs.append(pov_name)

                if not args.no_headers and scene_ps:
                    # Insert header on every explicit scene break, or when POV changes across chunks
                    if is_explicit or pov_name != last_header_pov:
                        insert_pov_header(soup, scene_ps[0], pov_name)
                        last_header_pov = pov_name

            out_file.parent.mkdir(parents=True, exist_ok=True)
            out_file.write_bytes(soup.encode("utf-8"))

            summary[h] = {
                "scenes": len(scenes),
                "povs": chapter_povs,
                "edits": chapter_edits,
                "seconds": round(time.time() - tc, 2),
            }
            log_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

            total_edits += chapter_edits
            converted_now += 1
            elapsed = time.time() - t_start
            avg = elapsed / converted_now
            remaining = avg * (len(story_files) - idx)
            print(
                f"[{idx:3d}/{len(story_files)}] {h}: {len(scenes)} scenes "
                f"({', '.join(chapter_povs)}) | {chapter_edits} edits | "
                f"{time.time() - tc:.1f}s | ETA ~{remaining/60:.1f}m"
            )

    out_epub = Path(args.out_epub)
    print(f"\nRepacking EPUB -> {out_epub} ...")
    repack_epub(src_epub, work_dir, out_epub)
    print(f"EPUB written: {out_epub.resolve()} ({out_epub.stat().st_size / 1e6:.2f} MB)")

    if args.out_azw3 and args.out_azw3.lower() != "none":
        out_azw3 = Path(args.out_azw3)
        print(f"Converting EPUB -> AZW3 ({out_azw3}) via Calibre...")
        subprocess.run(
            ["ebook-convert", str(out_epub), str(out_azw3)],
            check=True,
        )
        print(f"AZW3 written: {out_azw3.resolve()} ({out_azw3.stat().st_size / 1e6:.2f} MB)")

    print(f"\nALL DONE! Total edits across {len(story_files)} chapters: {total_edits}")


if __name__ == "__main__":
    main()
