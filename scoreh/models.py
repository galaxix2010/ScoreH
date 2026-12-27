r"""Where the model lives: discover it beside the app, so nothing is hardcoded.

The desktop package ships as `SHdesktop\app\...` with a `models\` folder next to `app\`, and a user is
expected to drop further models in as one folder each. A model folder is recognised by its trunk file
(shard 1, `...-00001-of-....gguf`, or a name containing `trunk`); its PLE / n-gram table is shard 2
(`...-00002-of-....gguf`, or a name containing `ple`, excluding the all-zero `ple-zero` capture file).

Files a model folder may also contain that ScoreH does not use are skipped: the vision projection
(`mmproj-*`), the reference engine's prepared trunk (`trunk40-*`), the zero-PLE capture
(`ple-zero-*`), `.done` markers and the MTP runtime folder.

Resolution order:
  1. SCOREH_MODEL_DIR (a model folder, or a folder containing model folders);
  2. the first model folder under `<app root>/models` that has a trunk, preferring one that also has
     a PLE file;
  3. the legacy absolute paths, so an existing install keeps working.
"""
from __future__ import annotations

import os

LEGACY_TRUNK = (r"E:\Strata\Models\models\qwen4-35b-a3b"
                r"\Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf")
LEGACY_PLE = (r"E:\Strata\Models\models\qwen4-35b-a3b"
              r"\Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf")

SKIP_MARKERS = ("mmproj", "trunk40", "ple-zero", "ple_zero")


class Model:
    """One model folder: its trunk (shard 1) and, when present, its PLE table (shard 2)."""

    def __init__(self, folder: str, trunk: str, ple: str | None) -> None:
        self.folder = folder
        self.trunk = trunk
        self.ple = ple

    @property
    def name(self) -> str:
        return os.path.basename(self.folder) or os.path.basename(self.trunk)

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"Model({self.name!r}, trunk={os.path.basename(self.trunk)}, ple={bool(self.ple)})"


def _ggufs(folder: str) -> list[str]:
    try:
        names = os.listdir(folder)
    except OSError:
        return []
    out = []
    for name in names:
        low = name.lower()
        if not low.endswith(".gguf"):
            continue
        if any(marker in low for marker in SKIP_MARKERS):
            continue
        out.append(os.path.join(folder, name))
    return sorted(out)


def _classify(folder: str) -> Model | None:
    files = _ggufs(folder)
    if not files:
        return None
    trunk = next((f for f in files if "-00001-of-" in os.path.basename(f).lower()), None)
    if trunk is None:
        trunk = next((f for f in files if "trunk" in os.path.basename(f).lower()), None)
    if trunk is None:
        # a single-file model (no shard suffix): the largest gguf is the trunk
        trunk = max(files, key=os.path.getsize)
    ple = next((f for f in files if "-00002-of-" in os.path.basename(f).lower()), None)
    if ple is None:
        ple = next((f for f in files
                    if "ple" in os.path.basename(f).lower() and f != trunk), None)
    return Model(folder, trunk, ple)


def model_roots(desktop_dir: str) -> list[str]:
    r"""Candidate `models` folders, for both layouts the app runs in.

    checkout:  <repo>\desktop            -> <repo>\models, <repo>\SHdesktop\models
    package:   <pkg>\app\desktop         -> <pkg>\app\models, <pkg>\models
    """
    parent = os.path.dirname(os.path.abspath(desktop_dir))
    grand = os.path.dirname(parent)
    roots = [os.path.join(parent, "models"),
             os.path.join(grand, "models"),
             os.path.join(parent, "SHdesktop", "models")]
    return [r for r in roots if os.path.isdir(r)]


def discover(desktop_dir: str, environ: dict[str, str] | None = None) -> Model | None:
    """Find the model to run, relative to `desktop_dir` (the folder holding launcher.py)."""
    env_map = os.environ if environ is None else environ
    # SCOREH_MODEL_DIR is authoritative: when it names a model (or a folder of models) that resolves
    # to a runnable model, that is the one -- a different model with a PLE table elsewhere must not
    # take over.
    env_candidates: list[str] = []
    env = env_map.get("SCOREH_MODEL_DIR")
    if env:
        env = os.path.abspath(env)
        if os.path.isdir(env):
            env_candidates.append(env)
            try:
                env_candidates.extend(os.path.join(env, d) for d in sorted(os.listdir(env))
                                      if os.path.isdir(os.path.join(env, d)))
            except OSError:
                pass
    candidates: list[str] = []
    for models_dir in model_roots(desktop_dir):
        candidates.append(models_dir)
        try:
            candidates.extend(os.path.join(models_dir, d) for d in sorted(os.listdir(models_dir))
                              if os.path.isdir(os.path.join(models_dir, d)))
        except OSError:
            pass
    # also the desktop folder itself (a checkout with models beside desktop\)
    candidates.append(desktop_dir)

    for group in (env_candidates, candidates):
        found = [m for m in (_classify(c) for c in group) if m]
        if found:
            with_ple = [m for m in found if m.ple]
            return (with_ple or found)[0]
    if os.path.isfile(LEGACY_TRUNK):
        return Model(os.path.dirname(LEGACY_TRUNK), LEGACY_TRUNK,
                     LEGACY_PLE if os.path.isfile(LEGACY_PLE) else None)
    return None


def serve_args(desktop_dir: str, environ: dict[str, str] | None = None) -> list[str] | None:
    r"""`--gguf ... [--ple-gguf ...]` for the discovered model, or None when there is none."""
    model = discover(desktop_dir, environ)
    if model is None:
        return None
    args = ["--gguf", model.trunk]
    if model.ple:
        args += ["--ple-gguf", model.ple]
    return args
