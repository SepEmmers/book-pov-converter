# Book POV Converter (3rd-Person → 1st-Person)

A local Python desktop GUI & CLI tool that programmatically converts third-person-limited novels (`.epub`, `.azw3`, `.mobi`, etc.) into **first-person perspective** using small coreference classification models (**LingMessCoref 590M** or **FCoref 90M**) + **spaCy**—with **zero generative LLM** and **zero prose rewriting**.

## Features
- **Zero prose rewriting**: Only swaps pronouns, POV character names, and epithets referring to the scene's POV character—keeping the author's exact prose, italics, dropcaps, page anchors, and spoken dialogue (`“...”`, `"..."`, and UK `‘...’`) intact.
- **Automatic CUDA GPU acceleration**: Detects NVIDIA GPUs (including 4 GB cards like GTX 1650 with VRAM-safe chunking) and automatically falls back to CPU if unavailable.
- **Multi-POV support**: Detects each scene's POV character and optionally inserts subtle `— Character —` headers at scene breaks.
- **Real-time desktop GUI**: Progress bar, ETA, live chapter log, Before/After preview, pause/resume checkpointing, custom **Book Title**, and custom **Cover Image** support.

## Quick Setup (Windows)
1. Install Python 3.11+ (and optionally [Calibre](https://calibre-ebook.com/) for `.azw3`/`.mobi` and cover embedding: `winget install calibre.calibre`).
2. Double-click **`setup.bat`** — it creates `.venv`, auto-detects NVIDIA CUDA vs CPU for PyTorch, installs all dependencies, and launches the GUI.
3. Afterwards, double-click **`Launch_Book_POV_Converter.bat`** anytime to open the app.

> **Note**: Place your own ebook file (`.azw3` / `.epub`) in the folder or browse for it inside the GUI. A lightweight B&W placeholder cover (`liveship_cover.jpg`) is included.
