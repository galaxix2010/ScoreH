r"""pywebview GUI for ScoreH.

A single native window (WebView2) shows a frosted-glass control page
(`control.html`); 「打开聊天界面」starts the inference server and switches the
SAME window to the chat UI (served at `/`). Replaces the old tkinter launcher
GUI. The `--serve` / `--engine` modes (frozen exe re-exec) are unchanged — this
only replaces `_gui_main`.

Bridge (JS -> Python via window.pywebview.api): start_server / stop_server /
get_status / go_back / best_defaults / save_profile / load_profile. Server logs
are read in a background thread; readiness is signalled by the server's
"ScoreH serve" line.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import urllib.parse
import webbrowser
from datetime import datetime

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)
try:
    import launch_support as _guard
except Exception:  # noqa: BLE001
    _guard = None

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if os.path.isdir(os.path.join(_ROOT, "scoreh")):
    sys.path.insert(0, _ROOT)

_proc: subprocess.Popen | None = None
_ready = False
_error = ""
_note = ""
_port = 8765
_window = None
_control_html = ""
# GX account / batch queue are desktop-only services: the page calls these
# through pywebview, so the Cor Key never enters localStorage or the HTTP
# server.  Both objects are created lazily (importing the GUI must stay cheap
# and must not require CUDA).
_account = None
_batch = None
_batch_lock = threading.Lock()
# fast (dedicated) mode's resident working set: expert slabs ~17.2GB + trunk
# (mmvq raw ~1.1GB / bf16 ~2.5GB) + int8 head + KV + PLE/HC/misc ~= 19.7-21.1GB
# peak (measured 2026-12-11); measured 2026-12-27: loaded 21,808 MiB total with
# 1,380 MiB already used, i.e. ~20.4 GiB net for fast. A 24GB card idles at
# ~22.2 GiB free, so the old 22 GiB gate tripped on a single browser/other app
# and silently ran at lowvram speed (~9 tok/s vs ~104 tok/s measured). Use a
# 20.5 GiB floor, and if fast still fails to load, automatically retry lowvram.
_FAST_MIN_FREE = 20.5 * 1024 ** 3

# The tuned engine defaults (rc244/245: prompt GEMM + chunk 512 + W 32768, 1M
# window, f16 KV with host tiering).  This is the single source for the GUI's
# 「恢复最佳设置」 button; control.html carries the same values as its offline
# fallback.  Tests assert both agree with the engine/server defaults.
_BEST_DEFAULTS = {
    "backend": "fast",
    "port": 8765,
    "ctx": 1048576,
    "mmvq": True,
    "mmvq_shared": False,      # 极速档：shared expert Q8_1 GEMV（更快；agent 工具质量可能下降，默认关）
    "kv_fmt": "f16",
    "dsh_compat": True,
    "prefill_chunk": 1024,
    "kv_offload": True,
    "kv_resident": 32768,
}
_BACKENDS = ("fast", "lowvram", "coexist", "cpu")
_KV_FMTS = ("f32", "f16", "q8_0")
_PROFILE_ENV = "SCOREH_GUI_PROFILE"
_PROFILE_VERSION = 1


def _profile_path() -> str:
    """User-saved GUI profile.  LocalAppData by default; a test can override."""
    override = os.environ.get(_PROFILE_ENV)
    if override:
        return override
    base = os.environ.get("LOCALAPPDATA") or os.path.join(
        os.path.expanduser("~"), ".cache")
    return os.path.join(base, "ScoreH", "gui_profile.json")


def _as_int(value, default: int, lo: int, hi: int) -> int:
    try:
        n = int(value)
    except (TypeError, ValueError):
        return default
    # Out-of-range = suspicious/broken profile, not "clamp to the weird edge":
    # fall back to the tuned default so a corrupt value cannot silently become
    # port 1 / chunk 65536 / W 2048.
    return n if lo <= n <= hi else default


def _as_bool(value, default: bool) -> bool:
    if isinstance(value, bool):
        return value
    if value in (0, 1):
        return bool(value)
    return default


def _normalize_settings(cfg) -> dict:
    """Clamp/validate a GUI config dict; unknown keys are dropped.

    Bad or missing values fall back to the tuned defaults instead of leaking
    nonsense into the server command line.  This is also the safety net for a
    profile file edited by hand or written by an older version.
    """
    src = cfg if isinstance(cfg, dict) else {}
    backend = str(src.get("backend", _BEST_DEFAULTS["backend"]))
    kv_fmt = str(src.get("kv_fmt", _BEST_DEFAULTS["kv_fmt"]))
    return {
        "backend": backend if backend in _BACKENDS else _BEST_DEFAULTS["backend"],
        "port": _as_int(src.get("port", _BEST_DEFAULTS["port"]),
                        _BEST_DEFAULTS["port"], 1, 65535),
        "ctx": _as_int(src.get("ctx", _BEST_DEFAULTS["ctx"]),
                       _BEST_DEFAULTS["ctx"], 0, 1 << 24),
        "mmvq": _as_bool(src.get("mmvq", _BEST_DEFAULTS["mmvq"]),
                         _BEST_DEFAULTS["mmvq"]),
        "mmvq_shared": _as_bool(src.get("mmvq_shared",
                                         _BEST_DEFAULTS["mmvq_shared"]),
                                _BEST_DEFAULTS["mmvq_shared"]),
        "kv_fmt": kv_fmt if kv_fmt in _KV_FMTS else _BEST_DEFAULTS["kv_fmt"],
        "dsh_compat": _as_bool(src.get("dsh_compat", _BEST_DEFAULTS["dsh_compat"]),
                               _BEST_DEFAULTS["dsh_compat"]),
        "prefill_chunk": _as_int(src.get("prefill_chunk",
                                         _BEST_DEFAULTS["prefill_chunk"]),
                                 _BEST_DEFAULTS["prefill_chunk"], 0, 65536),
        "kv_offload": _as_bool(src.get("kv_offload",
                                       _BEST_DEFAULTS["kv_offload"]),
                               _BEST_DEFAULTS["kv_offload"]),
        "kv_resident": _as_int(src.get("kv_resident",
                                       _BEST_DEFAULTS["kv_resident"]),
                               _BEST_DEFAULTS["kv_resident"], 2048, 1 << 20),
    }


def best_defaults() -> dict:
    """Tuned defaults for the GUI's 「恢复最佳设置」 button."""
    return dict(_BEST_DEFAULTS)


def save_profile(cfg) -> dict:
    """Atomically save the current GUI settings to a UTF-8 JSON profile."""
    tmp = None
    try:
        settings = _normalize_settings(cfg)
        path = _profile_path()
        parent = os.path.dirname(os.path.abspath(path))
        os.makedirs(parent, exist_ok=True)
        now = datetime.now().astimezone().isoformat(timespec="seconds")
        payload = {"version": _PROFILE_VERSION, "saved_at": now,
                   "settings": settings}
        tmp = f"{path}.tmp{os.getpid()}"
        with open(tmp, "w", encoding="utf-8", newline="\n") as fh:
            json.dump(payload, fh, ensure_ascii=False, indent=2)
            fh.write("\n")
        os.replace(tmp, path)
        tmp = None
        return {"ok": True, "saved_at": now, "path": path, "settings": settings}
    except Exception as exc:  # noqa: BLE001 — bridge returns a readable error
        if tmp:
            try:
                os.remove(tmp)
            except OSError:
                pass
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}


def load_profile() -> dict:
    """Read the saved GUI profile.  Missing/corrupt files are reported, never raised."""
    path = _profile_path()
    try:
        if not os.path.isfile(path):
            return {"ok": False, "found": False}
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)
        if not isinstance(data, dict):
            raise ValueError("profile root is not an object")
        raw = data.get("settings", data)
        settings = _normalize_settings(raw)
        return {"ok": True, "found": True, "settings": settings,
                "saved_at": str(data.get("saved_at") or ""), "path": path}
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "found": True,
                "error": f"{type(exc).__name__}: {exc}", "path": path}


def _control_html_path() -> str:
    here = os.path.dirname(os.path.abspath(__file__))
    base = getattr(sys, "_MEIPASS", here)   # frozen: control.html bundled via datas
    for p in (os.path.join(base, "control.html"), os.path.join(here, "control.html")):
        if os.path.isfile(p):
            return p
    raise FileNotFoundError("control.html not found")


def _server_cmd(backend: str, port: int, ctx: int, mmvq: bool = False,
                prefill_chunk: int = 1024, kv_fmt: str = "f16",
                dsh_compat: bool = False, kv_offload: bool = False,
                kv_resident: int = 32768, mmvq_shared: bool = False) -> list:
    if getattr(sys, "frozen", False):
        cmd = [sys.executable, "--serve"]
    else:
        cmd = [sys.executable, "-m", "scoreh.serve"]
    be, lowvram, fast = {
        "lowvram": ("gpu", True, False), "coexist": ("gpu", False, False),
        "fast": ("gpu", False, True), "cpu": ("cpu", False, False),
    }.get(backend, ("gpu", False, True))     # unknown/missing -> the fast default
    # The model comes from <app root>/models (one folder per model), so a user can drop another
    # model in there and nothing has to be edited. Falls back to the historical absolute paths.
    guard = globals().get("_guard")
    if guard is not None:
        guard.prefer_default_model_dir()
        guard.apply_registry_model_dir()
    from scoreh.models import discover

    model = discover(os.path.dirname(os.path.abspath(__file__)))
    if model is None:
        raw = os.environ.get("SCOREH_MODEL_DIR") or os.path.join(os.path.dirname(_ROOT), "models")
        expected = (raw if os.path.basename(raw.rstrip("\\/")).lower() == "qwen4-35b-a3b"
                    else os.path.join(raw, "qwen4-35b-a3b"))
        raise RuntimeError(
            "找不到模型文件。\n\n请把 Qwen4-35B-A3B 的两个 GGUF 分片（约 30 GB）放到：\n"
            f"{expected}\n\n"
            "  Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf\n"
            "  Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf\n\n"
            "放好后重新点「启动服务」。如果模型在其它目录，请在安装时选择（或重装并选择）该目录。")
    cmd += ["--gguf", model.trunk, "--port", str(port), "--init-mode", "all",
            "--backend", be]
    if model.ple:
        cmd += ["--ple-gguf", model.ple]
    if lowvram:
        cmd.append("--lowvram")
    if fast:
        cmd.append("--fast")
    if mmvq:
        cmd.append("--mmvq")
    if mmvq_shared:
        cmd.append("--mmvq-shared")
    if prefill_chunk != 1024:
        cmd += ["--prefill-chunk", str(int(prefill_chunk))]
    if ctx > 0:
        cmd += ["--max-ctx", str(ctx)]
    if kv_fmt and kv_fmt != "f16":
        cmd += ["--kv-fmt", str(kv_fmt)]
    if dsh_compat:
        cmd.append("--dsh-compat")
    if kv_offload:
        cmd += ["--kv-offload", "--kv-resident", str(int(kv_resident))]
    return cmd


def _read_logs(pipe) -> None:
    global _ready, _error
    for line in iter(pipe.readline, ""):
        if line.startswith("ScoreH serve"):
            _ready = True
    if _proc is not None and _proc.poll() is not None and not _ready:
        _error = "服务进程意外退出（端口占用 / 显存不足 / 模型路径）"


def _watch_fast_failure(proc, retry_cfg) -> None:
    """If gpu-fast dies before READY (VRAM OOM etc.), automatically retry with lowvram."""
    global _note, _error
    import time

    deadline = time.time() + 180
    while time.time() < deadline:
        if _ready and _proc is proc:
            return
        if proc.poll() is not None:
            if _proc is proc and not _ready:
                _note = "gpu-fast 启动失败（可能显存不足），正在自动改用 lowvram 重试…"
                _error = ""
                try:
                    start_server(retry_cfg)
                except Exception as exc:  # noqa: BLE001
                    _error = f"gpu-fast 失败后 lowvram 重试也失败：{type(exc).__name__}: {exc}"
            return
        time.sleep(0.5)


# The server child prints Chinese warnings (VRAM-tight) and the engine child
# prints ERROR lines that can contain non-ASCII (em dash). A child's piped
# stdout defaults to the LOCALE encoding (cp936 here), which this UTF-8 reader
# would choke on — one bad byte used to kill the readiness watcher and leave
# the GUI stuck on 启动中…. Force UTF-8 stdio in every child we spawn.
_CHILD_ENV = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1"}

# Windows: every child process (nvidia-smi, the server, taskkill) must not flash
# a console window. The dashboard polls nvidia-smi once per second, so a missing
# CREATE_NO_WINDOW used to flash a black box on every poll; starting/stopping the
# server flashed one each time too.
_CREATE_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def _quiet() -> dict:
    """subprocess kwargs that suppress the child's console window (Windows)."""
    return {"creationflags": _CREATE_NO_WINDOW} if _CREATE_NO_WINDOW else {}


def start_server(cfg) -> dict:
    global _proc, _ready, _error, _note, _port
    # Idempotent: never spawn a second server over a live one. The old
    # unconditional Popen allowed a double start (e.g. re-clicking 启动服务
    # after returning to the control page); the loser would orphan its engine
    # child — two backends holding VRAM.
    if _proc is not None and _proc.poll() is None:
        return {"started": True, "port": _port, "already_running": True, "note": _note}
    _ready = False
    _error = ""
    _note = ""
    _port = int(cfg.get("port", 8765) or 8765)
    # If a healthy ScoreH server is already listening on this port (started
    # manually, by a previous shell, or by another GUI instance), adopt it
    # instead of spawning a second backend that would fail with "端口占用".
    if _proc is None or _proc.poll() is not None:
        _existing = _server_health(_port)
        if _existing.get("ok"):
            _ready = True
            _error = ""
            _note = f"检测到端口 {_port} 已有运行中的 ScoreH 服务，已直接接入"
            return {"started": True, "port": _port, "already_running": True,
                    "note": _note}
    ctx = int(cfg.get("ctx", 0) or 0)
    # 1M is the supported ceiling: a larger admission window makes the
    # first-token budget/KV planning misleading and has caused long-prompt
    # failures. Clamp stale GUI configs back to 1M.
    if ctx <= 0 or ctx > 1048576:
        ctx = 1048576
    backend = str(cfg.get("backend", "fast") or "fast")
    mmvq = bool(cfg.get("mmvq", True))
    mmvq_shared = bool(cfg.get("mmvq_shared", False))
    prefill_chunk = int(cfg.get("prefill_chunk", 1024) or 1024)
    kv_fmt = str(cfg.get("kv_fmt", "f16") or "f16")
    dsh_compat = bool(cfg.get("dsh_compat", True))
    kv_offload = bool(cfg.get("kv_offload", True))
    kv_resident = int(cfg.get("kv_resident", 32768) or 32768)
    # Default = the fastest config (GPU-dedicated fast + quantized trunk). If
    # fast cannot fit (another engine or app holds the VRAM), fall back to
    # lowvram instead of crashing the engine with a VRAM MemoryError — the
    # note surfaces the substitution in the GUI status line. nvidia-smi (not
    # cudaMemGetInfo): the latter OVER-reports free VRAM under WDDM when another
    # process holds memory (same reason the server's _vram_warning uses it).
    if backend == "fast":
        free = -1.0
        try:
            out = subprocess.run(
                ["nvidia-smi", "--query-gpu=memory.free",
                 "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=10, **_quiet())
            free = float(out.stdout.strip().splitlines()[0]) / 1024.0   # GB
        except Exception:
            pass
        if 0 <= free < _FAST_MIN_FREE / 2**30:
            backend = "lowvram"
            _note = (f"显存空闲不足（{free:.1f}GB < {_FAST_MIN_FREE / 2**30:.0f}GB，"
                     f"fast 需独占），已自动改用 lowvram 与其它引擎共存；"
                     f"要全速请关闭其它推理引擎后重启服务")
        elif free < 0:
            _note = "无法读取显存空闲（nvidia-smi），按所选后端启动"
    cmd = _server_cmd(backend, _port, ctx, mmvq, prefill_chunk, kv_fmt, dsh_compat,
                      kv_offload, kv_resident, mmvq_shared)
    retry_cfg = {"backend": "lowvram", "port": _port, "ctx": ctx, "mmvq": mmvq,
                 "mmvq_shared": mmvq_shared, "prefill_chunk": prefill_chunk,
                 "kv_fmt": kv_fmt, "dsh_compat": dsh_compat,
                 "kv_offload": kv_offload, "kv_resident": kv_resident}
    _proc = subprocess.Popen(cmd, cwd=_ROOT, stdout=subprocess.PIPE,
                             stderr=subprocess.STDOUT, text=True,
                             encoding="utf-8", errors="replace", bufsize=1,
                             env=_CHILD_ENV, **_quiet())
    if _guard is not None:
        # The GUI owns a kill-on-close Job Object; children normally inherit it, but a harness
        # parent may have placed us inside another job. Explicit assignment is best-effort.
        _guard.assign_child_to_job(_proc.pid)
    threading.Thread(target=_read_logs, args=(_proc.stdout,), daemon=True).start()
    if backend == "fast":
        threading.Thread(target=_watch_fast_failure, args=(_proc, retry_cfg), daemon=True).start()
    return {"started": True, "port": _port, "note": _note}


def stop_server(owned_only: bool = False) -> dict:
    """Gracefully stop the server: ask it to unload the engine (frees VRAM) and
    exit, so the engine subprocess is never orphaned. Falls back to a tree-kill
    (server + engine children) if the server is unresponsive.

    ``owned_only`` is used when the GUI window closes: a server this GUI adopted (e.g. one the
    user started manually) must NOT be shut down just because our window closed. The explicit
    「停止」 button still calls this with the default False and stops an adopted server.
    """
    global _proc, _ready
    if _proc is not None and _proc.poll() is None:
        pid = _proc.pid
        asked = False
        try:
            import urllib.request
            urllib.request.urlopen(f"http://127.0.0.1:{_port}/shutdown", timeout=4)
            asked = True
        except Exception:
            pass
        try:
            # If /shutdown was accepted, wait for the graceful engine unload. If the port was not
            # accepting yet (engine still loading), don't make the user wait 8s: kill the tree.
            _proc.wait(timeout=8 if asked else 1.5)
        except subprocess.TimeoutExpired:
            subprocess.run(["taskkill", "/F", "/T", "/PID", str(pid)],
                           capture_output=True, **_quiet())
    else:
        if owned_only:
            _proc = None
            _ready = False
            return {"stopped": True, "owned": False}
        # Adopted/external server: ask it to unload and exit cleanly.
        try:
            import urllib.request
            urllib.request.urlopen(f"http://127.0.0.1:{_port}/shutdown", timeout=8)
        except Exception:
            pass
    _proc = None
    _ready = False
    return {"stopped": True}


def get_status() -> dict:
    owned = _proc is not None and _proc.poll() is None
    health = _server_health(_port)
    adopted = bool(health.get("ok")) and not owned
    running = owned or adopted
    ready = bool((owned and _ready) or (adopted and health.get("ok")))
    caps = health.get("caps") or {}
    note = _note
    error = _error
    if adopted:
        note = _note or f"已接入端口 {_port} 上运行中的 ScoreH 服务"
        error = ""
    return {"running": running, "ready": ready, "port": _port,
            "url": f"http://127.0.0.1:{_port}/", "error": error, "note": note,
            "version": _version(), "gpu": _gpu_info(),
            "model": caps.get("model", "qwen4-35b-a3b"),
            "backend": caps.get("backend", ""),
            "gen": health.get("gen") or {},
            "uptime_s": health.get("uptime_s") or 0,
            "context_length": health.get("context_length") or 0}


def _version() -> str:
    try:
        from scoreh import __version__
        return __version__
    except Exception:  # noqa: BLE001
        return "0.1.0"


def _gpu_info() -> dict:
    """GPU name + VRAM. nvidia-smi (cudaMemGetInfo over-reports free VRAM under
    WDDM when another process holds memory)."""
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.used,memory.total",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=8, **_quiet())
        name, used, total = [p.strip() for p in
                             out.stdout.strip().splitlines()[0].split(",")]
        used_gb, total_gb = float(used) / 1024.0, float(total) / 1024.0
        return {"name": name, "used_gb": round(used_gb, 1),
                "total_gb": round(total_gb, 1),
                "pct": round(100.0 * used_gb / total_gb, 1) if total_gb else 0.0}
    except Exception:  # noqa: BLE001
        return {"name": "", "used_gb": 0.0, "total_gb": 0.0, "pct": 0.0}


def _server_health(port: int) -> dict:
    """GET /health from the running server (gen metrics / uptime); {} if down."""
    try:
        import urllib.request
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as r:
            return json.loads(r.read())
    except Exception:  # noqa: BLE001
        return {}


def go_back() -> dict:
    """Reload the control page (called from the chat page's 返回 button)."""
    if _window is not None:
        _window.load_html(_control_html)
    return {"ok": True}


# ---------------------------------------------------------------------------
# External links
# ---------------------------------------------------------------------------

def _valid_external_url(value) -> str:
    """Return a normalised http(s) URL or raise ValueError.

    pywebview/WebView2 does nothing with target=_blank anchors.  The pages
    therefore hand links to this bridge and the system browser opens them.
    Restricting the scheme is important: an anchor must never be able to make
    the desktop process launch arbitrary protocols (file:, javascript:, ...).
    """
    raw = str(value or "").strip()
    if not raw:
        raise ValueError("链接为空")
    if len(raw) > 2048:
        raise ValueError("链接过长")
    if any(ch in raw for ch in "\r\n\t"):
        raise ValueError("链接包含控制字符")
    parts = urllib.parse.urlsplit(raw)
    if parts.scheme.lower() not in ("http", "https") or not parts.netloc:
        raise ValueError("只支持打开 http/https 网页链接")
    return raw


def open_external(url) -> dict:
    """Open an http(s) link in the user's default browser.

    This is an explicit user action (a click), not telemetry.  The WebView
    itself never navigates to the target; only the system browser does.
    """
    try:
        target = _valid_external_url(url)
    except ValueError as exc:
        return {"ok": False, "error": str(exc)}
    try:
        opened = webbrowser.open(target, new=2)
    except Exception:  # noqa: BLE001 — bridge returns a readable error
        opened = False
    if opened is not False:
        return {"ok": True}
    # webbrowser may report False on Windows even though the shell can open the URL
    # (or vice versa).  Fall back to os.startfile (default browser) before giving up;
    # a click must always either open the browser or produce a visible error with URL.
    if os.name == "nt" and hasattr(os, "startfile"):
        try:
            os.startfile(target)  # type: ignore[attr-defined]  # explicit user click
            return {"ok": True}
        except Exception as exc:  # noqa: BLE001
            return {"ok": False, "error": f"打开浏览器失败：{type(exc).__name__}: {exc}；请手动访问 {target}"}
    return {"ok": False, "error": "系统没有可用的默认浏览器；请手动访问 " + target}


# ---------------------------------------------------------------------------
# GX account bridge (GX星云 / Cor Key, desktop-only)
# ---------------------------------------------------------------------------

def _account_manager():
    global _account
    if _account is None:
        from scoreh.gx_account import AccountManager
        _account = AccountManager()
    return _account


# A login must never leave the UI stuck at “登录中…”: the bridge bounds the
# whole call (including lock wait + DNS/connect/read), then returns a truthful
# timeout error instead of waiting forever.  The worker is a daemon so a stuck
# network syscall cannot keep the app alive after the user closes it.
ACCOUNT_LOGIN_TIMEOUT = 20.0
ACCOUNT_STATUS_TIMEOUT = 15.0


def _run_bounded_account(fn, timeout_s: float, timeout_message: str):
    """Run fn() in a daemon thread; return (value, timeout_payload)."""
    box = {}

    def _run():
        try:
            box["value"] = fn()
        except BaseException as exc:  # noqa: BLE001 — re-raised in caller thread
            box["error"] = exc

    worker = threading.Thread(target=_run, name="scoreh-account-call", daemon=True)
    worker.start()
    worker.join(float(timeout_s))
    if worker.is_alive():
        return None, {"ok": False, "connected": False, "error": timeout_message,
                      "kind": "timeout", "retryable": True, "status": 0,
                      "need_2fa": False, "user": None, "cor": None}
    if "error" in box:
        raise box["error"]
    return box.get("value"), None


def _error_payload(exc: Exception) -> dict:
    """User-readable bridge error; never includes credentials or tracebacks."""
    message = str(exc).strip() or type(exc).__name__
    out = {"ok": False, "error": message}
    kind = getattr(exc, "kind", "")
    if kind:
        out["kind"] = str(kind)
        out["retryable"] = bool(getattr(exc, "retryable", False))
        out["status"] = int(getattr(exc, "status", 0) or 0)
    return out


def account_status(refresh: bool = True) -> dict:
    try:
        value, timed_out = _run_bounded_account(
            lambda: _account_manager().status(refresh=bool(refresh)),
            ACCOUNT_STATUS_TIMEOUT,
            "刷新账号状态超时（%d 秒），请检查网络后点「刷新状态」重试。" % int(ACCOUNT_STATUS_TIMEOUT))
        return timed_out if timed_out is not None else value
    except Exception as exc:  # noqa: BLE001 — bridge boundary
        return _error_payload(exc)


def account_login(payload) -> dict:
    if not isinstance(payload, dict):
        return {"ok": False, "error": "参数格式错误"}
    data = payload
    try:
        value, timed_out = _run_bounded_account(
            lambda: _account_manager().login(
                str(data.get("login") or ""), str(data.get("password") or ""),
                str(data.get("code") or "")),
            ACCOUNT_LOGIN_TIMEOUT,
            "登录请求超时（%d 秒）：请检查网络连接后重试；已保留你输入的内容。" % int(ACCOUNT_LOGIN_TIMEOUT))
        if timed_out is not None:
            return timed_out
        return value
    except Exception as exc:  # noqa: BLE001 — bridge boundary
        out = _error_payload(exc)
        out["need_2fa"] = bool(getattr(exc, "need_2fa", False))
        return out


def account_link(payload) -> dict:
    """用凌美核心生成的关联码登录（账号共享、本机独立 Key）。"""
    if not isinstance(payload, dict):
        return {"ok": False, "error": "参数格式错误"}
    try:
        return _account_manager().link_device(str(payload.get("code") or ""))
    except Exception as exc:  # noqa: BLE001 — bridge boundary
        return _error_payload(exc)


def _flag(value) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    return str(value or "").strip().lower() in ("1", "true", "yes", "on")


def account_register(payload) -> dict:
    if not isinstance(payload, dict):
        return {"ok": False, "error": "参数格式错误"}
    data = payload
    try:
        return _account_manager().register(
            username=str(data.get("username") or ""),
            email=str(data.get("email") or ""),
            password=str(data.get("password") or ""),
            password_confirm=str(data.get("password_confirm") or ""),
            agree_terms=_flag(data.get("agree_terms")),
            agree_privacy=_flag(data.get("agree_privacy")),
            agree_content=_flag(data.get("agree_content")),
            invite=str(data.get("invite") or ""),
        )
    except Exception as exc:  # noqa: BLE001 — bridge boundary
        return _error_payload(exc)


def account_logout() -> dict:
    try:
        return _account_manager().logout()
    except Exception as exc:  # noqa: BLE001 — bridge boundary
        return _error_payload(exc)


# ---------------------------------------------------------------------------
# Account-gated batch queue bridge
# ---------------------------------------------------------------------------

def _batch_queue():
    global _batch
    with _batch_lock:
        if _batch is None:
            from scoreh.batch_queue import BatchQueue
            _batch = BatchQueue(_account_manager())
        return _batch


def batch_status() -> dict:
    try:
        return _batch_queue().status()
    except Exception as exc:  # noqa: BLE001 — bridge boundary
        out = _error_payload(exc)
        out.setdefault("jobs", [])
        return out


def batch_start(payload) -> dict:
    data = payload if isinstance(payload, dict) else {}
    items = data.get("items")
    options = data.get("options")
    try:
        port = int(data.get("port", 8765) or 8765)
    except (TypeError, ValueError):
        return {"ok": False, "error": "端口格式不正确"}
    try:
        return _batch_queue().start(items, options if isinstance(options, dict) else {},
                                    port=port)
    except Exception as exc:  # noqa: BLE001 — bridge boundary
        out = _error_payload(exc)
        out["requires_account"] = getattr(exc, "code", "") == "account_required"
        return out


def batch_cancel() -> dict:
    try:
        return _batch_queue().cancel()
    except Exception as exc:  # noqa: BLE001 — bridge boundary
        return _error_payload(exc)


def _open_folder(path: str) -> None:
    if os.name == "nt":
        os.startfile(path)  # type: ignore[attr-defined]  # noqa: S606 — explicit user action
    else:
        subprocess.Popen(["xdg-open", path])


def batch_open_folder() -> dict:
    """Open the logged-in account's batch output directory in Explorer."""
    try:
        st = _batch_queue().status()
        if st.get("requires_account"):
            return {"ok": False, "requires_account": True,
                    "error": st.get("error") or "请先登录 GX 账号"}
        path = str(st.get("output_dir") or "")
        if not path:
            return {"ok": False, "error": "还没有批量任务结果目录"}
        os.makedirs(path, exist_ok=True)
        _open_folder(path)
        return {"ok": True, "path": path}
    except Exception as exc:  # noqa: BLE001 — bridge boundary
        return {"ok": False, "error": f"打开结果文件夹失败：{type(exc).__name__}: {exc}"}


def _icon_path() -> str | None:
    """Our .ico (title-bar / taskbar icon); bundled under icon/ when frozen."""
    here = os.path.dirname(os.path.abspath(__file__))
    base = getattr(sys, "_MEIPASS", here)
    for p in (os.path.join(base, "icon", "scoreh.ico"),
              os.path.join(here, "icon", "scoreh.ico")):
        if os.path.isfile(p):
            return p
    return None


def run_gui() -> int:
    global _window, _control_html
    # Clean package leftovers before importing pythonnet/webview: a downloaded ZIP gives EVERY
    # file (including Python.Runtime.dll) a Zone.Identifier, and .NET then refuses to load it.
    # launcher.py already did this; repeat idempotently for direct/test callers of run_gui().
    if _guard is not None:
        try:
            cleared = _guard.strip_package_motw()
            if cleared:
                _guard.log_startup(f"cleared Mark-of-the-Web on {cleared} package files")
        except Exception:  # noqa: BLE001
            pass
    # Without WebView2, pywebview silently selects the legacy MSHTML engine and the modern
    # control.html renders broken. Prefer the working tkinter panel and say why in the log.
    if _guard is not None and not _guard.webview2_available():
        _guard.log_startup("WebView2 Runtime not detected; using tkinter control panel")
        from gui_tk import run_tk
        return run_tk()
    try:
        import webview
    except Exception:  # noqa: BLE001 — e.g. no WebView2 runtime on this machine
        if _guard is not None:
            _guard.log_startup("pywebview import failed; using tkinter control panel")
        from gui_tk import run_tk
        return run_tk()
    with open(_control_html_path(), encoding="utf-8") as f:
        _control_html = f.read()
    _window = webview.create_window(
        "ScoreH", html=_control_html, width=1100, height=760,
        min_size=(760, 560),
        # pywebview defaults text_select to False, which disables drag-selection in the whole
        # window. The chat page is shown in THIS window (control.html navigates to "/" and can
        # come back), so without this the conversation cannot be selected or copied at all.
        text_select=True,
    )
    _window.expose(start_server, stop_server, get_status, go_back,
                   best_defaults, save_profile, load_profile, open_external,
                   account_status, account_login, account_link, account_register, account_logout,
                   batch_status, batch_start, batch_cancel, batch_open_folder)
    # pywebview's winforms backend sets Form.Icon from this (the title-bar +
    # taskbar icon); the EXE icon in ScoreH.spec covers the packaged entry. A
    # WM_SETICON on the HWND is overridden by the Form, so this is the right hook.
    icon = _icon_path()
    if _guard is not None:
        _guard.mark_launch_ready()
    import time as _time
    t0 = _time.monotonic()
    try:
        webview.start(icon=icon) if icon else webview.start()
    except Exception as exc:  # noqa: BLE001
        # Frozen build: the WebView2/CLR host can fail to resolve the .NET runtime
        # ("Failed to resolve Python.Runtime.Loader.Initialize") even though the dev run works.
        # Record WHY before falling back -- a silent UI downgrade is its own bug and it hides the
        # packaging defect -- then open the stdlib window so the desktop build still works.
        try:
            import os as _os
            import tempfile as _tmp
            import traceback as _tb

            with open(_os.path.join(_tmp.gettempdir(), "ScoreH-startup.log"), "a",
                      encoding="utf-8") as _fh:
                _fh.write("\n=== webview unavailable, using the tkinter panel ===\n")
                _fh.write(f"frozen={getattr(sys, 'frozen', False)}\n")
                _fh.write(f"{type(exc).__name__}: {exc}\n")
                _tb.print_exc(file=_fh)
        except Exception:  # noqa: BLE001
            pass
        if _guard is not None:
            _guard.log_startup(
                f"webview.start failed ({type(exc).__name__}: {exc}); using tkinter control panel")
        stop_server(owned_only=True)
        from gui_tk import run_tk
        return run_tk()
    elapsed = _time.monotonic() - t0
    stop_server(owned_only=True)   # clean up OUR server subprocess when the window closes
    if elapsed < 1.0:
        # A pywebview window that closes within a second without an exception is a failed
        # initialisation (observed with broken WebView2/CLR hosts). Do not leave the user with a
        # flash: open the functional tkinter panel and record it.
        if _guard is not None:
            _guard.log_startup(
                f"WebView window returned after {elapsed:.2f}s; using tkinter control panel")
        from gui_tk import run_tk
        return run_tk()
    return 0
