"""Windows-only launch hardening shared by launcher/gui_webview/gui_tk.

The portable package can be copied to arbitrary Windows 10/11 machines, so the GUI must not rely
on the developer's system Python, must survive a downloaded/zip Mark-of-the-Web, must never vanish
silently, and must keep exactly one GUI + one owned backend alive.

This module is stdlib-only (ctypes on Windows); every function degrades safely on other platforms.
"""
from __future__ import annotations

import ctypes
import os
import sys
import tempfile
from ctypes import wintypes

_IS_WIN = sys.platform.startswith("win")
_WEBVIEW2_GUID = "{F3017226-FE2A-4295-8BDF-00C3A9A7E4C5}"
_GUI_MUTEX_NAME = r"Local\GX_LINK.ScoreH.GUI.SingleInstance"
_ERROR_ALREADY_EXISTS = 183
_JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x2000
_JOB_OBJECT_EXTENDED_LIMIT_INFORMATION_CLASS = 9

_gui_mutex = None
_job = None
_self_in_job = False


# ---------------------------------------------------------------------------
# Logging helpers
# ---------------------------------------------------------------------------
def _local_data_dir() -> str:
    base = os.environ.get("LOCALAPPDATA") or os.path.join(
        os.path.expanduser("~"), ".local", "share")
    return os.path.join(base, "ScoreH")


def log_paths(filename: str) -> list[str]:
    """Where launch diagnostics go: persistent LocalAppData + %TEMP% (easy to find)."""
    out = []
    try:
        out.append(os.path.join(_local_data_dir(), "logs", filename))
    except Exception:  # noqa: BLE001
        pass
    try:
        out.append(os.path.join(tempfile.gettempdir(), filename))
    except Exception:  # noqa: BLE001
        pass
    return out


def append_log(filename: str, text: str) -> None:
    """Append UTF-8 text to the persistent and TEMP logs; logging never raises."""
    import datetime

    stamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{stamp}] {text.rstrip()}\n"
    for path in log_paths(filename):
        try:
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, "a", encoding="utf-8", errors="replace") as fh:
                fh.write(line)
        except Exception:  # noqa: BLE001
            pass


def log_startup(text: str) -> None:
    append_log("ScoreH-startup.log", text)
    append_log("startup.log", text)


def mark_launch_ready() -> None:
    """Tell the launcher bat that Python got far enough to show/handle the UI.

    ``ScoreH.bat`` uses the flag to distinguish "pythonw died before any UI existed" (show the
    C# error dialog) from "the user closed/killed the GUI after it had been visible".
    """
    flag = os.environ.get("SCOREH_LAUNCH_FLAG")
    if not flag:
        return
    try:
        os.makedirs(os.path.dirname(flag), exist_ok=True)
        with open(flag, "w", encoding="utf-8") as fh:
            fh.write("ready\n")
    except Exception:  # noqa: BLE001
        pass


# ---------------------------------------------------------------------------
# Mark-of-the-Web cleanup (before importing pythonnet/webview)
# ---------------------------------------------------------------------------
def _motw_roots() -> list[str]:
    """Package/app/runtime files only; never models or user data."""
    app_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    roots = [app_root]
    runtime_root = os.path.dirname(os.path.abspath(sys.executable))
    if runtime_root and runtime_root != app_root and os.path.isdir(runtime_root):
        roots.append(runtime_root)
    package_root = os.path.dirname(app_root)
    try:
        for name in os.listdir(package_root):
            path = os.path.join(package_root, name)
            if os.path.isfile(path):
                roots.append(path)
    except OSError:
        pass
    return roots


def strip_motw(paths: list[str]) -> int:
    """Delete ``:Zone.Identifier`` ADS from the given files/directories; returns files cleared."""
    if not _IS_WIN:
        return 0
    removed = 0
    for root in paths:
        if os.path.isfile(root):
            try:
                os.remove(root + ":Zone.Identifier")
                removed += 1
            except OSError:
                pass
            continue
        if not os.path.isdir(root):
            continue
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = [d for d in dirnames
                           if d not in ("models", "EBWebView", "__pycache__", ".git")
                           and not d.startswith("tmp")]
            for name in filenames:
                try:
                    os.remove(os.path.join(dirpath, name) + ":Zone.Identifier")
                    removed += 1
                except OSError:
                    pass
    return removed


def strip_package_motw() -> int:
    """Idempotent: clear MOTW from app/python/runtime files so pythonnet can load its DLLs."""
    return strip_motw(_motw_roots())


# ---------------------------------------------------------------------------
# WebView2 runtime detection
# ---------------------------------------------------------------------------
def webview2_available() -> bool:
    """True when the Evergreen WebView2 Runtime is installed.

    Mirrors the installer check. Test hooks: SCOREH_FORCE_NO_WEBVIEW2=1 / SCOREH_FORCE_WEBVIEW2=1.
    If WebView2 is missing, pywebview silently falls back to the legacy MSHTML engine and renders
    a broken page; we instead use the working tkinter control panel.
    """
    if os.environ.get("SCOREH_FORCE_NO_WEBVIEW2") == "1":
        return False
    if os.environ.get("SCOREH_FORCE_WEBVIEW2") == "1":
        return True
    if not _IS_WIN:
        return False
    try:
        import winreg
    except Exception:  # noqa: BLE001
        return False
    keys = (
        (winreg.HKEY_LOCAL_MACHINE, rf"SOFTWARE\WOW6432Node\Microsoft\EdgeUpdate\Clients\{_WEBVIEW2_GUID}"),
        (winreg.HKEY_LOCAL_MACHINE, rf"SOFTWARE\Microsoft\EdgeUpdate\Clients\{_WEBVIEW2_GUID}"),
        (winreg.HKEY_CURRENT_USER, rf"Software\Microsoft\EdgeUpdate\Clients\{_WEBVIEW2_GUID}"),
    )
    for root, sub in keys:
        try:
            with winreg.OpenKey(root, sub) as key:
                pv, _ = winreg.QueryValueEx(key, "pv")
                if str(pv).strip() and str(pv).strip() != "0":
                    return True
        except OSError:
            continue
    return False


def apply_registry_model_dir() -> str:
    """Apply HKCU\\Software\\GX_LINK\\ScoreH\\ModelDir when SCOREH_MODEL_DIR is not set.

    The installed bat exports the registry value, but direct launcher --serve runs and tests can
    miss it. Making the same choice here guarantees the engine software sees the directory the
    installer recorded. Explicit SCOREH_MODEL_DIR always wins (portable/advanced users).
    """
    current = os.environ.get("SCOREH_MODEL_DIR", "")
    if current:
        return current
    if not _IS_WIN:
        return ""
    try:
        import winreg

        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, r"Software\GX_LINK\ScoreH") as key:
            value, _ = winreg.QueryValueEx(key, "ModelDir")
        value = str(value).strip().strip('"')
        if value and os.path.isdir(value):
            os.environ["SCOREH_MODEL_DIR"] = value
            log_startup(f"model dir from registry: {value}")
            return value
    except OSError:
        pass
    return ""


def _has_model_files(root: str) -> bool:
    """True when root (or a direct subfolder) contains a runnable trunk GGUF."""
    if not os.path.isdir(root):
        return False
    for dirpath, dirnames, filenames in os.walk(root):
        rel = os.path.relpath(dirpath, root)
        depth = 0 if rel == "." else rel.count(os.sep) + 1
        if depth > 1:
            dirnames[:] = []
            continue
        dirnames[:] = [d for d in dirnames if d not in ("__pycache__",)]
        for name in filenames:
            low = name.lower()
            if not low.endswith(".gguf"):
                continue
            if any(m in low for m in ("mmproj", "trunk40", "ple-zero", "ple_zero")):
                continue
            if "-00001-of-" in low or "trunk" in low:
                return True
    return False


def prefer_default_model_dir() -> str:
    """If <install dir>/models already has models, it wins over a designated directory.

    User requirement (0.0.14): when the default models folder (created in the installation
    location) contains model files, prefer them. Returns the chosen default path or ''.
    """
    app_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    default_root = os.path.join(os.path.dirname(app_root), "models")
    if _has_model_files(default_root):
        os.environ["SCOREH_MODEL_DIR"] = default_root
        log_startup(f"model dir default (models present): {default_root}")
        return default_root
    return ""


# ---------------------------------------------------------------------------
# Single instance (named mutex + bring existing window to front)
# ---------------------------------------------------------------------------
def acquire_gui_mutex() -> bool:
    """Return True if this process owns the GUI single-instance mutex.

    False means another ScoreH GUI is already running (or starting). Headless --serve/--engine
    never calls this, so a server can run beside the GUI.
    """
    global _gui_mutex
    if not _IS_WIN:
        return True
    try:
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.CreateMutexW.argtypes = [wintypes.LPVOID, wintypes.BOOL, wintypes.LPCWSTR]
        k32.CreateMutexW.restype = wintypes.HANDLE
        k32.CloseHandle.argtypes = [wintypes.HANDLE]
        ctypes.set_last_error(0)
        handle = k32.CreateMutexW(None, False, _GUI_MUTEX_NAME)
        err = ctypes.get_last_error()
        if not handle:
            return True  # cannot create: failing open is safer than refusing to launch
        if err == _ERROR_ALREADY_EXISTS:
            k32.CloseHandle(handle)
            return False
        _gui_mutex = handle
        return True
    except Exception:  # noqa: BLE001
        return True


def release_gui_mutex() -> None:
    global _gui_mutex
    if _gui_mutex and _IS_WIN:
        try:
            ctypes.WinDLL("kernel32").CloseHandle(_gui_mutex)
        except Exception:  # noqa: BLE001
            pass
    _gui_mutex = None


def activate_existing_window(title: str = "ScoreH") -> bool:
    """Bring an existing ScoreH window (WebView or Tk) to the foreground."""
    if not _IS_WIN:
        return False
    try:
        u = ctypes.windll.user32
        found: list[int] = []

        @ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
        def _cb(hwnd, _lparam):
            if not u.IsWindowVisible(hwnd):
                return True
            n = u.GetWindowTextLengthW(hwnd)
            if n <= 0:
                return True
            buf = ctypes.create_unicode_buffer(n + 1)
            u.GetWindowTextW(hwnd, buf, n + 1)
            if buf.value.strip() == title:
                found.append(hwnd)
                return False
            return True

        u.EnumWindows(_cb, 0)
        if not found:
            return False
        hwnd = found[0]
        u.ShowWindow(hwnd, 9)          # SW_RESTORE
        u.SetForegroundWindow(hwnd)
        return True
    except Exception:  # noqa: BLE001
        return False


# ---------------------------------------------------------------------------
# Kill-on-close Job Object: GUI crash/kill must not orphan server/engine children
# ---------------------------------------------------------------------------
if _IS_WIN:
    class _IO_COUNTERS(ctypes.Structure):
        _fields_ = [(n, ctypes.c_ulonglong) for n in (
            "ReadOperationCount", "WriteOperationCount", "OtherOperationCount",
            "ReadTransferCount", "WriteTransferCount", "OtherTransferCount")]

    class _JOBOBJECT_BASIC_LIMIT_INFORMATION(ctypes.Structure):
        _fields_ = [
            ("PerProcessUserTimeLimit", ctypes.c_longlong),
            ("PerJobUserTimeLimit", ctypes.c_longlong),
            ("LimitFlags", wintypes.DWORD),
            ("MinimumWorkingSetSize", ctypes.c_size_t),
            ("MaximumWorkingSetSize", ctypes.c_size_t),
            ("ActiveProcessLimit", wintypes.DWORD),
            ("Affinity", ctypes.c_size_t),
            ("PriorityClass", wintypes.DWORD),
            ("SchedulingClass", wintypes.DWORD),
        ]

    class _JOBOBJECT_EXTENDED_LIMIT_INFORMATION(ctypes.Structure):
        _fields_ = [
            ("BasicLimitInformation", _JOBOBJECT_BASIC_LIMIT_INFORMATION),
            ("IoInfo", _IO_COUNTERS),
            ("ProcessMemoryLimit", ctypes.c_size_t),
            ("JobMemoryLimit", ctypes.c_size_t),
            ("PeakProcessMemoryUsed", ctypes.c_size_t),
            ("PeakJobMemoryUsed", ctypes.c_size_t),
        ]


def setup_kill_on_close_job() -> bool:
    """Create a Job Object with KILL_ON_JOB_CLOSE and assign this GUI process to it.

    Children spawned afterwards (server, engine, WebView helpers) inherit the job. If the GUI
    exits normally, crashes, or is killed, Windows closes the job and terminates every remaining
    process in it. Returns False (and logs) if the OS/parent job forbids the assignment.
    """
    global _job, _self_in_job
    if not _IS_WIN:
        return False
    if _job:
        return True
    try:
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.CreateJobObjectW.argtypes = [wintypes.LPVOID, wintypes.LPCWSTR]
        k32.CreateJobObjectW.restype = wintypes.HANDLE
        k32.SetInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, wintypes.LPVOID, wintypes.DWORD]
        k32.SetInformationJobObject.restype = wintypes.BOOL
        k32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
        k32.AssignProcessToJobObject.restype = wintypes.BOOL
        k32.GetCurrentProcess.restype = wintypes.HANDLE
        k32.CloseHandle.argtypes = [wintypes.HANDLE]
        handle = k32.CreateJobObjectW(None, None)
        if not handle:
            log_startup("job: CreateJobObjectW failed; close cleanup relies on stop_server/taskkill")
            return False
        info = _JOBOBJECT_EXTENDED_LIMIT_INFORMATION()
        info.BasicLimitInformation.LimitFlags = _JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        if not k32.SetInformationJobObject(handle, _JOB_OBJECT_EXTENDED_LIMIT_INFORMATION_CLASS,
                                           ctypes.byref(info), ctypes.sizeof(info)):
            k32.CloseHandle(handle)
            log_startup("job: SetInformationJobObject failed; close cleanup relies on stop_server/taskkill")
            return False
        _job = handle
        if k32.AssignProcessToJobObject(handle, k32.GetCurrentProcess()):
            _self_in_job = True
        else:
            # The harness/parent may already own a job; children still inherit that outer job.
            # We keep the handle and try assigning each spawned server explicitly below.
            log_startup("job: AssignProcessToJobObject(self) failed; will assign server children explicitly")
        return True
    except Exception as exc:  # noqa: BLE001
        log_startup(f"job: setup failed: {type(exc).__name__}: {exc}")
        return False


def assign_child_to_job(pid: int) -> bool:
    """Explicitly add a spawned child to the kill-on-close job (for parents inside another job)."""
    if not _IS_WIN or not _job or _self_in_job:
        return False
    try:
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        k32.OpenProcess.restype = wintypes.HANDLE
        k32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
        k32.AssignProcessToJobObject.restype = wintypes.BOOL
        k32.CloseHandle.argtypes = [wintypes.HANDLE]
        # PROCESS_SET_QUOTA (0x0100) | PROCESS_TERMINATE (0x0001) | PROCESS_QUERY_LIMITED_INFORMATION (0x1000)
        proc = k32.OpenProcess(0x1101, False, int(pid))
        if not proc:
            return False
        try:
            ok = bool(k32.AssignProcessToJobObject(_job, proc))
        finally:
            k32.CloseHandle(proc)
        if not ok:
            log_startup(f"job: AssignProcessToJobObject(child {pid}) failed")
        return ok
    except Exception:  # noqa: BLE001
        return False


def job_active() -> bool:
    return bool(_job)
