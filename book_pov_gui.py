"""
Book POV Converter — Desktop GUI (Third-Person -> First-Person)

Features:
- Works on any .epub, .azw3, .mobi, .fb2 (auto-converts non-EPUB via Calibre)
- Uses local coreference classification models (LingMessCoref 590M or FCoref 90M) + spaCy
- Zero LLM / zero prose rewriting; preserves italics, dropcaps, page anchors, and dialogue
- Real-time progress bar, chapter-by-chapter log, live ETA, total edits, and live Before/After preview
- Resumable per-chapter checkpointing + clean Stop button
"""

from __future__ import annotations

import hashlib
import json
import os
import queue
import re
import shutil
import subprocess
import threading
import time
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, scrolledtext, ttk
import zipfile

from bs4 import BeautifulSoup, XMLParsedAsHTMLWarning
import warnings

warnings.filterwarnings("ignore", category=XMLParsedAsHTMLWarning)

# Lazy-loaded ML modules (loaded inside worker thread so GUI opens instantly)
from convert_epub import (
    convert_scene_elements,
    detect_best_device,
    get_story_paragraphs,
    insert_pov_header,
    is_story_chapter,
    repack_epub,
    split_into_scenes,
)


# ---------------------------------------------------------------------------
# Color Palette (Modern Dark Slate)
# ---------------------------------------------------------------------------
BG = "#14161c"
CARD = "#1d2029"
CARD_ALT = "#252936"
FG = "#e8ecf2"
MUTED = "#9aa4b2"
ACCENT = "#5b8def"
ACCENT_HOVER = "#4a7ce0"
SUCCESS = "#3ecf8e"
DANGER = "#e55353"
BORDER = "#2e3342"


class BookPOVApp:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("Book POV Converter — 3rd Person to 1st Person")
        self.root.geometry("980x740")
        self.root.minsize(820, 620)
        self.root.configure(bg=BG)

        self.event_queue: queue.Queue[tuple[str, dict]] = queue.Queue()
        self.stop_event = threading.Event()
        self.worker_thread: threading.Thread | None = None
        self.cached_models: dict[str, tuple] = {}  # model_key -> (nlp, coref_model)
        self.start_time: float | None = None
        self.last_output_dir: Path | None = None

        self._setup_styles()
        self._build_ui()
        self._prefill_workspace_book()
        self.root.after(100, self._poll_events)

    def _setup_styles(self) -> None:
        style = ttk.Style()
        style.theme_use("clam")
        style.configure("TFrame", background=BG)
        style.configure("Card.TFrame", background=CARD)
        style.configure("TLabel", background=BG, foreground=FG, font=("Segoe UI", 10))
        style.configure("Card.TLabel", background=CARD, foreground=FG, font=("Segoe UI", 10))
        style.configure("Muted.TLabel", background=CARD, foreground=MUTED, font=("Segoe UI", 9))
        style.configure("StatVal.TLabel", background=CARD_ALT, foreground=FG, font=("Segoe UI Semibold", 13))
        style.configure("StatLbl.TLabel", background=CARD_ALT, foreground=MUTED, font=("Segoe UI", 8))
        style.configure(
            "Horizontal.TProgressbar",
            troughcolor=CARD_ALT,
            background=ACCENT,
            bordercolor=BORDER,
            lightcolor=ACCENT,
            darkcolor=ACCENT,
            thickness=18,
        )
        style.configure(
            "TCombobox",
            fieldbackground=CARD_ALT,
            background=CARD_ALT,
            foreground=FG,
            arrowcolor=FG,
        )
        style.map("TCombobox", fieldbackground=[("readonly", CARD_ALT)], foreground=[("readonly", FG)])
        style.configure("TCheckbutton", background=CARD, foreground=FG, font=("Segoe UI", 9))
        style.map("TCheckbutton", background=[("active", CARD)])

    def _build_ui(self) -> None:
        main = tk.Frame(self.root, bg=BG, padx=18, pady=14)
        main.pack(fill=tk.BOTH, expand=True)

        # Header
        hdr = tk.Frame(main, bg=BG)
        hdr.pack(fill=tk.X, pady=(0, 12))
        tk.Label(
            hdr,
            text="Book POV Converter",
            bg=BG,
            fg=FG,
            font=("Segoe UI Semibold", 17),
        ).pack(side=tk.LEFT)
        tk.Label(
            hdr,
            text="  Third-Person → First-Person  •  Zero Prose Rewriting",
            bg=BG,
            fg=MUTED,
            font=("Segoe UI", 10),
        ).pack(side=tk.LEFT, pady=(5, 0))

        # Input / Options Card
        cfg = tk.Frame(main, bg=CARD, highlightbackground=BORDER, highlightthickness=1, padx=14, pady=12)
        cfg.pack(fill=tk.X, pady=(0, 12))

        # Row 1: Input Book
        r1 = tk.Frame(cfg, bg=CARD)
        r1.pack(fill=tk.X, pady=(0, 8))
        tk.Label(r1, text="Input Book:", bg=CARD, fg=FG, font=("Segoe UI", 10), width=12, anchor="w").pack(side=tk.LEFT)
        self.input_var = tk.StringVar()
        tk.Entry(
            r1,
            textvariable=self.input_var,
            bg=CARD_ALT,
            fg=FG,
            insertbackground=FG,
            relief=tk.FLAT,
            font=("Segoe UI", 10),
        ).pack(side=tk.LEFT, fill=tk.X, expand=True, ipady=5, padx=(0, 8))
        self._btn(r1, "Browse...", self._browse_input, bg=CARD_ALT).pack(side=tk.LEFT)

        # Row 2: Output Folder
        r2 = tk.Frame(cfg, bg=CARD)
        r2.pack(fill=tk.X, pady=(0, 8))
        tk.Label(r2, text="Output Folder:", bg=CARD, fg=FG, font=("Segoe UI", 10), width=12, anchor="w").pack(side=tk.LEFT)
        self.output_dir_var = tk.StringVar()
        tk.Entry(
            r2,
            textvariable=self.output_dir_var,
            bg=CARD_ALT,
            fg=FG,
            insertbackground=FG,
            relief=tk.FLAT,
            font=("Segoe UI", 10),
        ).pack(side=tk.LEFT, fill=tk.X, expand=True, ipady=5, padx=(0, 8))
        self._btn(r2, "Browse...", self._browse_output, bg=CARD_ALT).pack(side=tk.LEFT)

        # Row 2b: Custom Book Title (used for both metadata title and output filename)
        r2b = tk.Frame(cfg, bg=CARD)
        r2b.pack(fill=tk.X, pady=(0, 8))
        tk.Label(r2b, text="Book Title:", bg=CARD, fg=FG, font=("Segoe UI", 10), width=12, anchor="w").pack(side=tk.LEFT)
        self.title_var = tk.StringVar()
        tk.Entry(
            r2b,
            textvariable=self.title_var,
            bg=CARD_ALT,
            fg=FG,
            insertbackground=FG,
            relief=tk.FLAT,
            font=("Segoe UI", 10),
        ).pack(side=tk.LEFT, fill=tk.X, expand=True, ipady=5)

        # Row 2c: Custom Cover Image (optional)
        r2c = tk.Frame(cfg, bg=CARD)
        r2c.pack(fill=tk.X, pady=(0, 10))
        tk.Label(r2c, text="Cover Image:", bg=CARD, fg=FG, font=("Segoe UI", 10), width=12, anchor="w").pack(side=tk.LEFT)
        self.cover_var = tk.StringVar()
        tk.Entry(
            r2c,
            textvariable=self.cover_var,
            bg=CARD_ALT,
            fg=FG,
            insertbackground=FG,
            relief=tk.FLAT,
            font=("Segoe UI", 10),
        ).pack(side=tk.LEFT, fill=tk.X, expand=True, ipady=5, padx=(0, 8))
        self._btn(r2c, "Browse...", self._browse_cover, bg=CARD_ALT).pack(side=tk.LEFT, padx=(0, 6))
        self._btn(r2c, "Clear", lambda: self.cover_var.set(""), bg=CARD_ALT).pack(side=tk.LEFT)

        # Row 3: Model + Checkboxes
        r3 = tk.Frame(cfg, bg=CARD)
        r3.pack(fill=tk.X)
        tk.Label(r3, text="Coref Model:", bg=CARD, fg=FG, font=("Segoe UI", 10), width=12, anchor="w").pack(side=tk.LEFT)
        self.model_var = tk.StringVar(value="LingMessCoref (590M — High Accuracy)")
        model_cb = ttk.Combobox(
            r3,
            textvariable=self.model_var,
            state="readonly",
            width=36,
            values=[
                "LingMessCoref (590M — High Accuracy)",
                "FCoref (90M — Fast)",
            ],
        )
        model_cb.pack(side=tk.LEFT, padx=(0, 16))

        self.headers_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(r3, text="Add — POV — headers", variable=self.headers_var).pack(side=tk.LEFT, padx=(0, 12))

        self.azw3_var = tk.BooleanVar(value=bool(shutil.which("ebook-convert")))
        ttk.Checkbutton(r3, text="Also export .azw3", variable=self.azw3_var).pack(side=tk.LEFT, padx=(0, 12))

        self.resume_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(r3, text="Resume checkpoint", variable=self.resume_var).pack(side=tk.LEFT)

        # Action Row
        act = tk.Frame(main, bg=BG)
        act.pack(fill=tk.X, pady=(0, 12))
        self.start_btn = self._btn(act, "▶  Start Conversion", self._start_conversion, bg=ACCENT, fg="#ffffff", bold=True, px=18)
        self.start_btn.pack(side=tk.LEFT, padx=(0, 8))

        self.stop_btn = self._btn(act, "■  Stop / Pause", self._stop_conversion, bg=DANGER, fg="#ffffff", px=14)
        self.stop_btn.configure(state=tk.DISABLED)
        self.stop_btn.pack(side=tk.LEFT, padx=(0, 8))

        self.open_btn = self._btn(act, "Open Output Folder", self._open_output_folder, bg=CARD_ALT)
        self.open_btn.pack(side=tk.LEFT)

        self.status_lbl = tk.Label(act, text="Ready.", bg=BG, fg=MUTED, font=("Segoe UI", 10))
        self.status_lbl.pack(side=tk.RIGHT)

        # Progress Card + Stat Tiles
        prog_card = tk.Frame(main, bg=CARD, highlightbackground=BORDER, highlightthickness=1, padx=14, pady=12)
        prog_card.pack(fill=tk.X, pady=(0, 12))

        self.progress_var = tk.DoubleVar(value=0.0)
        self.progress_bar = ttk.Progressbar(
            prog_card, variable=self.progress_var, maximum=100.0, style="Horizontal.TProgressbar"
        )
        self.progress_bar.pack(fill=tk.X, pady=(0, 10))

        stats_row = tk.Frame(prog_card, bg=CARD)
        stats_row.pack(fill=tk.X)
        self.stat_chapters = self._stat_tile(stats_row, "CHAPTERS", "0 / 0")
        self.stat_pct = self._stat_tile(stats_row, "PROGRESS", "0.0%")
        self.stat_edits = self._stat_tile(stats_row, "SURGICAL EDITS", "0")
        self.stat_elapsed = self._stat_tile(stats_row, "ELAPSED", "00:00")
        self.stat_eta = self._stat_tile(stats_row, "ETA", "—")
        self.stat_pov = self._stat_tile(stats_row, "ACTIVE POV", "—")

        # Bottom Split: Live Log + Live Preview
        split = tk.PanedWindow(main, orient=tk.VERTICAL, bg=BG, sashwidth=6, sashrelief=tk.FLAT)
        split.pack(fill=tk.BOTH, expand=True)

        # Live Chapter Log
        log_frame = tk.Frame(split, bg=CARD, highlightbackground=BORDER, highlightthickness=1, padx=10, pady=8)
        tk.Label(log_frame, text="Real-Time Conversion Log", bg=CARD, fg=MUTED, font=("Segoe UI Semibold", 9)).pack(anchor="w", pady=(0, 4))
        self.log_box = scrolledtext.ScrolledText(
            log_frame,
            height=9,
            bg="#101217",
            fg="#d5dce6",
            insertbackground=FG,
            relief=tk.FLAT,
            font=("Consolas", 9),
            state=tk.DISABLED,
        )
        self.log_box.pack(fill=tk.BOTH, expand=True)
        split.add(log_frame, minsize=140)

        # Live Before / After Preview
        prev_frame = tk.Frame(split, bg=CARD, highlightbackground=BORDER, highlightthickness=1, padx=10, pady=8)
        tk.Label(
            prev_frame,
            text="Live Sample Preview (Latest Converted Chapter)",
            bg=CARD,
            fg=MUTED,
            font=("Segoe UI Semibold", 9),
        ).pack(anchor="w", pady=(0, 4))

        cols = tk.Frame(prev_frame, bg=CARD)
        cols.pack(fill=tk.BOTH, expand=True)

        left_col = tk.Frame(cols, bg=CARD)
        left_col.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 6))
        tk.Label(left_col, text="Original (3rd Person)", bg=CARD, fg=MUTED, font=("Segoe UI", 8)).pack(anchor="w")
        self.orig_preview = scrolledtext.ScrolledText(
            left_col, height=6, bg="#101217", fg="#a8b2c1", relief=tk.FLAT, font=("Segoe UI", 9), wrap=tk.WORD, state=tk.DISABLED
        )
        self.orig_preview.pack(fill=tk.BOTH, expand=True)

        right_col = tk.Frame(cols, bg=CARD)
        right_col.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(6, 0))
        tk.Label(right_col, text="Converted (1st Person)", bg=CARD, fg=SUCCESS, font=("Segoe UI", 8)).pack(anchor="w")
        self.conv_preview = scrolledtext.ScrolledText(
            right_col, height=6, bg="#101217", fg="#e8f5ee", relief=tk.FLAT, font=("Segoe UI", 9), wrap=tk.WORD, state=tk.DISABLED
        )
        self.conv_preview.pack(fill=tk.BOTH, expand=True)

        split.add(prev_frame, minsize=130)

    def _btn(self, parent, text, cmd, bg=CARD_ALT, fg=FG, bold=False, px=12) -> tk.Button:
        font = ("Segoe UI Semibold", 10) if bold else ("Segoe UI", 9)
        return tk.Button(
            parent,
            text=text,
            command=cmd,
            bg=bg,
            fg=fg,
            activebackground=ACCENT_HOVER if bg == ACCENT else BORDER,
            activeforeground="#ffffff",
            relief=tk.FLAT,
            cursor="hand2",
            padx=px,
            pady=6,
            font=font,
        )

    def _stat_tile(self, parent, label: str, initial: str) -> tk.Label:
        tile = tk.Frame(parent, bg=CARD_ALT, padx=10, pady=6)
        tile.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=3)
        tk.Label(tile, text=label, bg=CARD_ALT, fg=MUTED, font=("Segoe UI", 7)).pack(anchor="w")
        val = tk.Label(tile, text=initial, bg=CARD_ALT, fg=FG, font=("Segoe UI Semibold", 12))
        val.pack(anchor="w")
        return val

    @staticmethod
    def _suggest_title(book_path: Path) -> str:
        stem = re.sub(r"^_?OceanofPDF\.com_", "", book_path.stem)
        stem = re.sub(r"[_\s]+", " ", stem).strip(" -_")
        return f"{stem} (First-Person Edition)"

    @staticmethod
    def _safe_filename(title: str) -> str:
        name = re.sub(r'[<>:"/\\|?*]+', "", title).strip()
        name = re.sub(r"\s+", "_", name)
        return name or "Converted_First_Person"

    def _prefill_workspace_book(self) -> None:
        cwd = Path.cwd()
        for ext in ("*.azw3", "*.epub"):
            matches = [p for p in sorted(cwd.glob(ext)) if "First_Person" not in p.name]
            if matches:
                self.input_var.set(str(matches[0]))
                self.output_dir_var.set(str(cwd))
                self.title_var.set(self._suggest_title(matches[0]))
                return
        self.output_dir_var.set(str(cwd))

    def _browse_input(self) -> None:
        path = filedialog.askopenfilename(
            title="Select an Ebook",
            filetypes=[
                ("Ebooks", "*.epub *.azw3 *.mobi *.fb2 *.lit *.rtf *.txt"),
                ("All files", "*.*"),
            ],
        )
        if path:
            p = Path(path)
            self.input_var.set(path)
            self.title_var.set(self._suggest_title(p))
            if not self.output_dir_var.get().strip():
                self.output_dir_var.set(str(p.parent))

    def _browse_output(self) -> None:
        d = filedialog.askdirectory(title="Select Output Folder")
        if d:
            self.output_dir_var.set(d)

    def _browse_cover(self) -> None:
        path = filedialog.askopenfilename(
            title="Select Cover Image",
            filetypes=[
                ("Image files", "*.jpg *.jpeg *.png *.webp *.bmp"),
                ("All files", "*.*"),
            ],
        )
        if path:
            self.cover_var.set(path)

    def _open_output_folder(self) -> None:
        target = self.last_output_dir or Path(self.output_dir_var.get().strip() or ".")
        if target.exists():
            os.startfile(str(target))

    def _append_log(self, msg: str) -> None:
        self.log_box.configure(state=tk.NORMAL)
        self.log_box.insert(tk.END, msg + "\n")
        self.log_box.see(tk.END)
        self.log_box.configure(state=tk.DISABLED)

    def _set_preview(self, orig: str, conv: str) -> None:
        for box, txt in ((self.orig_preview, orig), (self.conv_preview, conv)):
            box.configure(state=tk.NORMAL)
            box.delete("1.0", tk.END)
            box.insert("1.0", txt)
            box.configure(state=tk.DISABLED)

    @staticmethod
    def _fmt_time(seconds: float) -> str:
        s = max(0, int(seconds))
        h, rem = divmod(s, 3600)
        m, sec = divmod(rem, 60)
        return f"{h:d}:{m:02d}:{sec:02d}" if h else f"{m:02d}:{sec:02d}"

    def _start_conversion(self) -> None:
        in_path_str = self.input_var.get().strip()
        out_dir_str = self.output_dir_var.get().strip()
        if not in_path_str or not Path(in_path_str).is_file():
            messagebox.showerror("Missing Input", "Please select a valid ebook file (.epub, .azw3, .mobi, etc.).")
            return
        if not out_dir_str:
            out_dir_str = str(Path(in_path_str).parent)
            self.output_dir_var.set(out_dir_str)

        in_path = Path(in_path_str)
        out_dir = Path(out_dir_str)
        out_dir.mkdir(parents=True, exist_ok=True)
        self.last_output_dir = out_dir

        model_key = "lingmess" if "LingMess" in self.model_var.get() else "fcoref"
        add_headers = self.headers_var.get()
        export_azw3 = self.azw3_var.get()
        resume = self.resume_var.get()
        custom_title = self.title_var.get().strip() or self._suggest_title(in_path)
        cover_str = self.cover_var.get().strip()
        cover_path = Path(cover_str) if cover_str else None
        if cover_path and not cover_path.is_file():
            messagebox.showerror("Invalid Cover", f"Cover image not found:\n{cover_path}")
            return

        self.stop_event.clear()
        self.start_time = time.time()
        self.start_btn.configure(state=tk.DISABLED)
        self.stop_btn.configure(state=tk.NORMAL)
        self.progress_var.set(0.0)
        self.stat_chapters.configure(text="0 / ?")
        self.stat_pct.configure(text="0.0%")
        self.stat_edits.configure(text="0")
        self.stat_eta.configure(text="—")
        self.stat_pov.configure(text="Loading...")

        self._append_log("=" * 72)
        self._append_log(
            f"Starting: {in_path.name}  |  Title: {custom_title}  |  Model: {model_key}"
            + (f"  |  Cover: {cover_path.name}" if cover_path else "")
        )

        self.worker_thread = threading.Thread(
            target=self._run_worker,
            args=(in_path, out_dir, model_key, add_headers, export_azw3, resume, custom_title, cover_path),
            daemon=True,
        )
        self.worker_thread.start()

    def _stop_conversion(self) -> None:
        self.stop_event.set()
        self.stop_btn.configure(state=tk.DISABLED)
        self.status_lbl.configure(text="Stopping after current scene (progress is saved)...")
        self._append_log("[INFO] Stop requested — finishing current scene and saving checkpoint...")

    def _emit(self, kind: str, **data) -> None:
        self.event_queue.put((kind, data))

    def _run_worker(
        self,
        in_path: Path,
        out_dir: Path,
        model_key: str,
        add_headers: bool,
        export_azw3: bool,
        resume: bool,
        custom_title: str,
        cover_path: Path | None,
    ) -> None:
        try:
            # 1. Prepare working directory unique to (book + model)
            book_hash = hashlib.md5(f"{in_path.resolve()}::{model_key}".encode()).hexdigest()[:10]
            work_root = out_dir / ".pov_work" / f"{in_path.stem[:32]}_{model_key}_{book_hash}"
            parts_dir = work_root / "converted_parts"
            parts_dir.mkdir(parents=True, exist_ok=True)
            summary_path = work_root / "summary.json"

            # 2. Convert input to EPUB if needed
            if in_path.suffix.lower() == ".epub":
                src_epub = in_path
            else:
                src_epub = work_root / "source.epub"
                if not src_epub.exists():
                    if not shutil.which("ebook-convert"):
                        raise RuntimeError(
                            "Calibre's 'ebook-convert' is required to unpack non-EPUB files (.azw3/.mobi)."
                        )
                    self._emit("status", text=f"Unpacking {in_path.suffix} via Calibre...")
                    self._emit("log", text=f"Converting {in_path.name} -> working EPUB via Calibre...")
                    subprocess.run(
                        ["ebook-convert", str(in_path), str(src_epub), "--no-default-epub-cover"],
                        check=True,
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.STDOUT,
                    )

            # 3. Load ML models (auto-detect CUDA GPU vs CPU, cached in memory across runs)
            if model_key in self.cached_models:
                nlp, coref_model, chunk_chars = self.cached_models[model_key]
            else:
                device, dev_label, chunk_chars = detect_best_device()
                self._emit("status", text=f"Loading spaCy + {model_key} on {dev_label}...")
                self._emit("log", text=f"Loading spaCy (en_core_web_sm) and {model_key} on {dev_label}...")
                t0 = time.time()
                import spacy
                from fastcoref import FCoref, LingMessCoref

                nlp = spacy.load("en_core_web_sm")
                nlp.max_length = 2_000_000
                try:
                    coref_model = LingMessCoref(device=device) if model_key == "lingmess" else FCoref(device=device)
                except RuntimeError as gpu_err:
                    if "cuda" in device and "out of memory" in str(gpu_err).lower():
                        self._emit("log", text="CUDA out of memory while loading model — falling back to CPU...")
                        coref_model = LingMessCoref(device="cpu") if model_key == "lingmess" else FCoref(device="cpu")
                        chunk_chars = 10_000
                    else:
                        raise
                self.cached_models[model_key] = (nlp, coref_model, chunk_chars)
                self._emit("log", text=f"Models loaded on {dev_label} in {time.time() - t0:.1f}s")

            if self.stop_event.is_set():
                self._emit("stopped")
                return

            # 4. Scan story chapters
            self._emit("status", text="Scanning chapters...")
            with zipfile.ZipFile(src_epub, "r") as zin:
                html_files = sorted(
                    n for n in zin.namelist() if n.endswith(".html") or n.endswith(".xhtml")
                )
                story_files: list[str] = []
                for h in html_files:
                    soup = BeautifulSoup(zin.read(h), "xml")
                    if is_story_chapter(soup):
                        story_files.append(h)

                total_chapters = len(story_files)
                self._emit("log", text=f"Found {total_chapters} story chapters.")
                self._emit("progress", done=0, total=total_chapters, edits=0, eta="—", pov="—")

                summary: dict[str, dict] = {}
                if resume and summary_path.exists():
                    try:
                        summary = json.loads(summary_path.read_text(encoding="utf-8"))
                    except Exception:
                        summary = {}

                total_edits = 0
                converted_now = 0
                t_loop = time.time()

                for idx, h in enumerate(story_files, 1):
                    if self.stop_event.is_set():
                        self._emit("stopped")
                        return

                    out_file = parts_dir / h
                    if resume and out_file.is_file() and h in summary:
                        prev_edits = summary[h].get("edits", 0)
                        total_edits += prev_edits
                        self._emit(
                            "progress",
                            done=idx,
                            total=total_chapters,
                            edits=total_edits,
                            eta="resuming...",
                            pov=", ".join(summary[h].get("povs", [])) or "—",
                        )
                        continue

                    tc = time.time()
                    raw_bytes = zin.read(h)
                    soup = BeautifulSoup(raw_bytes, "xml")

                    # Grab chapter title & original preview sample
                    h1 = soup.body.find(["h1", "h2"]) if soup.body else None
                    ch_title = " ".join(h1.get_text(" ", strip=True).split())[:55] if h1 else h

                    p_elements = get_story_paragraphs(soup)
                    orig_sample = "\n\n".join(
                        " ".join(p.get_text(" ", strip=True).split()) for p in p_elements[:3]
                    )

                    scenes = split_into_scenes(p_elements)
                    chapter_povs: list[str] = []
                    chapter_edits = 0
                    last_header_pov: str | None = None

                    for s_idx, (scene_ps, is_explicit) in enumerate(scenes, 1):
                        if self.stop_event.is_set():
                            self._emit("stopped")
                            return
                        self._emit(
                            "status",
                            text=f"Chapter {idx}/{total_chapters} ({ch_title}) — Scene {s_idx}/{len(scenes)}...",
                        )
                        pov_name, edits = convert_scene_elements(
                            coref_model, nlp, scene_ps, max_chunk_chars=chunk_chars
                        )
                        chapter_edits += edits
                        chapter_povs.append(pov_name)

                        if add_headers and scene_ps:
                            if is_explicit or pov_name != last_header_pov:
                                insert_pov_header(soup, scene_ps[0], pov_name)
                                last_header_pov = pov_name

                    conv_sample = "\n\n".join(
                        " ".join(p.get_text(" ", strip=True).split()) for p in p_elements[:3]
                    )

                    out_file.parent.mkdir(parents=True, exist_ok=True)
                    out_file.write_bytes(soup.encode("utf-8"))

                    ch_sec = time.time() - tc
                    summary[h] = {
                        "title": ch_title,
                        "scenes": len(scenes),
                        "povs": chapter_povs,
                        "edits": chapter_edits,
                        "seconds": round(ch_sec, 2),
                    }
                    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

                    total_edits += chapter_edits
                    converted_now += 1
                    avg = (time.time() - t_loop) / converted_now
                    eta_str = self._fmt_time(avg * (total_chapters - idx))
                    pov_display = ", ".join(dict.fromkeys(p for p in chapter_povs if p != "Unknown")) or "—"

                    self._emit(
                        "progress",
                        done=idx,
                        total=total_chapters,
                        edits=total_edits,
                        eta=eta_str,
                        pov=pov_display[:22],
                    )
                    self._emit(
                        "log",
                        text=f"[{idx:3d}/{total_chapters}] {ch_title} | POV: {pov_display} | {chapter_edits} edits | {ch_sec:.1f}s",
                    )
                    self._emit("preview", orig=orig_sample, conv=conv_sample)

            # 5. Repack EPUB (+ optional custom cover & AZW3)
            file_stem = self._safe_filename(custom_title)
            out_epub = out_dir / f"{file_stem}.epub"
            self._emit("status", text="Repacking EPUB...")
            self._emit("log", text=f"Repacking EPUB -> {out_epub.name} ...")

            if cover_path and shutil.which("ebook-convert"):
                raw_epub = work_root / "repacked_nocover.epub"
                repack_epub(src_epub, parts_dir, raw_epub, custom_title=custom_title)
                self._emit("status", text="Applying custom cover & metadata to EPUB...")
                self._emit("log", text=f"Applying cover '{cover_path.name}' and title '{custom_title}'...")
                subprocess.run(
                    [
                        "ebook-convert",
                        str(raw_epub),
                        str(out_epub),
                        "--cover",
                        str(cover_path),
                        "--title",
                        custom_title,
                    ],
                    check=True,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.STDOUT,
                )
            else:
                repack_epub(src_epub, parts_dir, out_epub, custom_title=custom_title)

            self._emit("log", text=f"Saved EPUB: {out_epub} ({out_epub.stat().st_size / 1e6:.2f} MB)")

            out_azw3: Path | None = None
            if export_azw3 and shutil.which("ebook-convert"):
                out_azw3 = out_dir / f"{file_stem}.azw3"
                self._emit("status", text="Converting to AZW3 via Calibre...")
                self._emit("log", text=f"Converting to AZW3 -> {out_azw3.name} ...")
                cmd = ["ebook-convert", str(out_epub), str(out_azw3), "--title", custom_title]
                if cover_path:
                    cmd += ["--cover", str(cover_path)]
                subprocess.run(
                    cmd,
                    check=True,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.STDOUT,
                )
                self._emit("log", text=f"Saved AZW3: {out_azw3} ({out_azw3.stat().st_size / 1e6:.2f} MB)")

            self._emit(
                "done",
                epub=str(out_epub),
                azw3=str(out_azw3) if out_azw3 else "",
                edits=total_edits,
            )

        except Exception as exc:
            self._emit("error", message=str(exc))

    def _poll_events(self) -> None:
        if self.start_time and self.worker_thread and self.worker_thread.is_alive():
            self.stat_elapsed.configure(text=self._fmt_time(time.time() - self.start_time))

        try:
            while True:
                kind, data = self.event_queue.get_nowait()
                if kind == "status":
                    self.status_lbl.configure(text=data["text"], fg=MUTED)
                elif kind == "log":
                    self._append_log(data["text"])
                elif kind == "preview":
                    self._set_preview(data["orig"], data["conv"])
                elif kind == "progress":
                    done, total = data["done"], max(data["total"], 1)
                    pct = (done / total) * 100.0
                    self.progress_var.set(pct)
                    self.stat_chapters.configure(text=f"{done} / {data['total']}")
                    self.stat_pct.configure(text=f"{pct:.1f}%")
                    self.stat_edits.configure(text=f"{data['edits']:,}")
                    self.stat_eta.configure(text=data["eta"])
                    self.stat_pov.configure(text=data["pov"])
                elif kind == "done":
                    self.progress_var.set(100.0)
                    self.stat_pct.configure(text="100.0%")
                    self.stat_eta.configure(text="00:00")
                    self.status_lbl.configure(text="Conversion complete!", fg=SUCCESS)
                    self.start_btn.configure(state=tk.NORMAL)
                    self.stop_btn.configure(state=tk.DISABLED)
                    self._append_log(f"\nALL DONE! Total surgical edits: {data['edits']:,}")
                    messagebox.showinfo(
                        "Conversion Complete",
                        f"Finished with {data['edits']:,} surgical edits!\n\n"
                        f"EPUB: {data['epub']}" + (f"\nAZW3: {data['azw3']}" if data["azw3"] else ""),
                    )
                elif kind == "stopped":
                    self.status_lbl.configure(text="Paused (checkpoint saved — click Start to resume).", fg=MUTED)
                    self.start_btn.configure(state=tk.NORMAL)
                    self.stop_btn.configure(state=tk.DISABLED)
                elif kind == "error":
                    self.status_lbl.configure(text="Error occurred.", fg=DANGER)
                    self.start_btn.configure(state=tk.NORMAL)
                    self.stop_btn.configure(state=tk.DISABLED)
                    self._append_log(f"[ERROR] {data['message']}")
                    messagebox.showerror("Conversion Error", data["message"])
        except queue.Empty:
            pass

        self.root.after(120, self._poll_events)


def main() -> None:
    root = tk.Tk()
    BookPOVApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
