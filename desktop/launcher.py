"""ScoreH desktop launcher — a small GUI to run the API server like an app.

Two modes:
  (default)      tkinter window: model path / port / backend, Start-Stop,
                 status, live log, and "open web UI" (the chat page at `/`).
  --serve [args] headless server (what Start spawns; also what a frozen exe
                 re-executes itself with). Kept separate so the GUI never runs
                 generation code on the main thread.

Freezing: PyInstaller bundles this entry. When frozen, Start re-executes the
same exe with --serve; in dev it runs `python -m scoreh.serve`.
"""
from __future__ import annotations

import os
import sys

# A windowed (console=False) build starts with None streams, and a failure there ends the process
# with no message at all. Redirect them to a log file at import time -- before anything else can
# write or fail -- so a startup problem is diagnosable instead of invisible. The engine subprocess
# passes its own pipes, so this only affects the GUI/server entry.
if getattr(sys, "frozen", False):
    # Hide the console window the frozen exe gets from the console subsystem. Done before any
    # other import so the flash is as short as possible; the log streams below still work, they
    # simply have nowhere visible to go.
    try:
        import ctypes as _ctypes

        _hwnd = _ctypes.windll.kernel32.GetConsoleWindow()
        if _hwnd:
            _ctypes.windll.user32.ShowWindow(_hwnd, 0)      # SW_HIDE
    except Exception:  # noqa: BLE001
        pass
    import tempfile as _tempfile

    _STARTUP_LOG = os.path.join(_tempfile.gettempdir(), "ScoreH-startup.log")
    try:
        if sys.stdout is None:
            sys.stdout = open(_STARTUP_LOG, "a", encoding="utf-8", errors="replace")
        if sys.stderr is None:
            sys.stderr = open(_STARTUP_LOG, "a", encoding="utf-8", errors="replace")
    except Exception:  # noqa: BLE001
        pass

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if os.path.isdir(os.path.join(_ROOT, "scoreh")):
    sys.path.insert(0, _ROOT)
_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)
try:
    import launch_support
except Exception:  # noqa: BLE001  (a missing helper must still leave a readable error)
    launch_support = None


def _frozen_streams() -> None:  # noqa: D401 - kept for callers, now a no-op safety net
    r"""Give a windowed (console-less) build somewhere to write.

    With `console=False` the three standard streams are None. A `print` or a library writing to
    stderr then raises AttributeError at an arbitrary point during startup, and the packaged exe
    dies with no window and no message -- measured exactly once, this build. Redirecting them to
    the null device keeps every such write harmless.
    """
    import os
    import sys

    if not getattr(sys, "frozen", False):
        return
    try:
        if sys.stdout is None:
            sys.stdout = open(os.devnull, "w", encoding="utf-8", errors="replace")
        if sys.stderr is None:
            sys.stderr = open(os.devnull, "w", encoding="utf-8", errors="replace")
        if sys.stdin is None:
            sys.stdin = open(os.devnull, "r", encoding="utf-8", errors="replace")
    except Exception:  # noqa: BLE001  (a stream is never worth failing startup over)
        pass


def _is_headless(argv: list[str] | None = None) -> bool:
    args = sys.argv[1:] if argv is None else argv
    return "--serve" in args or "--engine" in args


def _report_fatal(exc_type, exc, tb, where: str = "launcher") -> None:
    """Persist an unhandled startup/GUI exception and show a readable dialog.

    A windowed ``pythonw`` has no console: printing a traceback there is invisible. Before this,
    the launcher's bottom ``except BaseException`` swallowed the trace and exited 1, so an
    incompatible system Python / broken WebView / missing file looked like a flash and nothing
    else. We now write LocalAppData + %TEMP% logs, mark the UI as handled (so ScoreH.exe does not
    show a duplicate box), and show one clear MessageBox for interactive launches.
    """
    import datetime
    import traceback

    body = "".join(traceback.format_exception(exc_type, exc, tb))
    header = (f"\n=== {datetime.datetime.now().isoformat()} ===\n"
              f"where={where} frozen={getattr(sys, 'frozen', False)} args={sys.argv!r}\n")
    paths = []
    if launch_support is not None:
        paths = launch_support.log_paths("ScoreH-crash.log")
        for path in paths:
            try:
                os.makedirs(os.path.dirname(path), exist_ok=True)
                with open(path, "a", encoding="utf-8", errors="replace") as fh:
                    fh.write(header)
                    fh.write(body)
            except Exception:  # noqa: BLE001
                pass
        launch_support.mark_launch_ready()
    else:
        paths = [os.path.join(os.environ.get("TEMP", "."), "ScoreH-crash.log")]
        try:
            with open(paths[0], "a", encoding="utf-8", errors="replace") as fh:
                fh.write(header + body)
        except Exception:  # noqa: BLE001
            pass
    if not _is_headless():
        try:
            import ctypes

            log_text = "\n".join(paths[:2])
            text = (f"ScoreH 启动失败：{exc_type.__name__}: {exc}\n\n"
                    f"完整错误已写入：\n{log_text}\n\n"
                    "请确认整个 ScoreH 文件夹已完整解压/拷贝（不能只拷 ScoreH.exe）；"
                    "若反复出现，请把上述日志发给支持。")
            ctypes.windll.user32.MessageBoxW(None, text, "ScoreH 启动失败", 0x10)
        except Exception:  # noqa: BLE001
            pass


def _install_crash_report() -> None:
    """Route otherwise-unhandled exceptions through the same log + dialog reporter."""

    def _hook(exc_type, exc, tb) -> None:
        _report_fatal(exc_type, exc, tb, where="excepthook")

    sys.excepthook = _hook


def _set_app_user_model_id(app_id: str = "GX_LINK.ScoreH") -> None:
    r"""Give the process its own taskbar identity.

    Without this, a GUI started as `pythonw desktop\launcher.py` is grouped by the shell under
    pythonw and the .py association, so the taskbar button draws the Python script icon even though
    the window itself has ScoreH's icon (measured with WM_GETICON). The call is cheap, needs no
    elevation, and is ignored when it fails.
    """
    if not sys.platform.startswith("win"):
        return
    try:
        import ctypes

        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(app_id)
    except Exception:  # noqa: BLE001  (a missing shell32 must never stop the app)
        pass


def _serve_main(argv: list[str]) -> int:
    import argparse

    from scoreh.serve.server import serve
    # EngineHandle spawns `<python> -m scoreh.engine` inheriting this process's
    # cwd/environment.  The installed launcher runs from the install root while
    # the package lives in `app/`; without PYTHONPATH the child cannot import
    # `scoreh` (the GUI avoids this because it spawns its server with
    # cwd=_ROOT).  Export the app root so `ScoreH.bat --serve` works from any cwd.
    _pp = os.environ.get("PYTHONPATH", "")
    if _ROOT not in _pp.split(os.pathsep):
        os.environ["PYTHONPATH"] = _ROOT + (os.pathsep + _pp if _pp else "")
    ap = argparse.ArgumentParser(prog="scoreh --serve")
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--init-mode", default="all", choices=("all", "s0"))
    ap.add_argument("--backend", default="cpu", choices=("cpu", "gpu"))
    ap.add_argument("--fast", action="store_true")
    ap.add_argument("--lowvram", action="store_true")
    ap.add_argument("--max-ctx", type=int, default=0)
    ap.add_argument("--ple-gguf", default="")
    ap.add_argument("--spec", type=int, default=0)
    ap.add_argument("--mmvq", action="store_true")
    args = ap.parse_args(argv)
    serve(args.gguf, args.port, args.init_mode, args.backend, args.fast, args.lowvram,
          args.max_ctx, args.ple_gguf, args.spec, mmvq=args.mmvq)
    return 0


def main(argv: list[str] | None = None) -> int:
    _frozen_streams()
    _install_crash_report()
    argv = list(sys.argv[1:] if argv is None else argv)
    _set_app_user_model_id()
    if launch_support is not None:
        # The engine/launcher may be invoked directly (not via the installed bat): use the
        # default <install>\models when it has models; else the installer-recorded directory.
        launch_support.prefer_default_model_dir()
        launch_support.apply_registry_model_dir()
    if "--serve" in argv:
        rest = [a for a in argv if a != "--serve"]
        if "--gguf" not in rest:
            # same discovery as the panel: models\ next to the app, one folder per model
            import scoreh.models as _models

            found = _models.serve_args(os.path.dirname(os.path.abspath(__file__)))
            if found:
                rest += found
        return _serve_main(rest)
    if "--engine" in argv:
        # headless engine subprocess (spawned by a frozen server): line protocol
        from scoreh.engine import engine
        return engine.main([a for a in argv if a != "--engine"])

    # --- GUI single instance + process-tree guard + MOTW cleanup -------------
    # Headless --serve/--engine return above and are never blocked by the GUI mutex.
    if launch_support is not None:
        if not launch_support.acquire_gui_mutex():
            launch_support.activate_existing_window("ScoreH")
            launch_support.log_startup(
                "second GUI launch detected; activated existing window and exited")
            return 0
        launch_support.setup_kill_on_close_job()
        try:
            cleared = launch_support.strip_package_motw()
        except Exception as exc:  # noqa: BLE001
            cleared = 0
            launch_support.log_startup(f"MOTW cleanup failed: {type(exc).__name__}: {exc}")
        if cleared:
            launch_support.log_startup(f"cleared Mark-of-the-Web on {cleared} package files")
        launch_support.log_startup(
            f"runtime={sys.executable} app={_ROOT} webview2_available={launch_support.webview2_available()}")

    _set_app_user_model_id()
    # Frozen + WebView2: the CLR host dies before Python can catch it (six msedgewebview2 helpers
    # left behind, no window, no exception), so the packaged app opens the tkinter panel -- same
    # controls, same engine, standard library only. Source runs keep the webview panel, and
    # SCOREH_WEBVIEW=1 asks a frozen build to try it anyway.
    if getattr(sys, "frozen", False) and not os.environ.get("SCOREH_WEBVIEW"):
        from gui_tk import run_tk
        return run_tk()
    from gui_webview import run_gui
    return run_gui()


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except SystemExit:
        raise
    except BaseException:                      # noqa: BLE001 - report, never vanish
        if _is_headless():
            import traceback

            traceback.print_exc()
            raise SystemExit(1)
        _report_fatal(*sys.exc_info(), where="launcher-entry")
        raise SystemExit(1)
