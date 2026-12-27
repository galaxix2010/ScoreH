"""``python -m scoreh`` — the GUI-free CLI entry (the "pure" version).

Runs the OpenAI-compatible API server; all flags come from ``scoreh.serve``
(``--gguf`` is required). The desktop window is a separate entry
(``desktop/launcher.py`` / the packaged ScoreH.exe) so this module has no GUI
dependencies — it works with only the runtime requirements installed.

    python -m scoreh --gguf <model.gguf> --port 8765 --backend gpu --fast --mmvq
"""
from __future__ import annotations

from .serve.server import main as _serve_main

if __name__ == "__main__":
    raise SystemExit(_serve_main())
