"""Tkinter fallback GUI for the ScoreH desktop entry.

The primary GUI is ``gui_webview.py`` (pywebview / WebView2). In a frozen build
the WebView2 host goes through pythonnet + the .NET Framework, and the frozen
exe can fail to resolve the CLR entry point
("Failed to resolve Python.Runtime.Loader.Initialize") — the dev run works but
the packaged one cannot open a window. ``gui_webview.run_gui`` falls back to this
standard-library-only window so the desktop build always has a working UI.

Same controls as the web page: port / backend, start, stop, open chat, and a log
pane. It reuses gui_webview's command builder, child env and no-console spawn so
the server invocation and the hidden console windows stay identical.
"""
from __future__ import annotations

import subprocess
import threading
import tkinter as tk
import urllib.request
import webbrowser
from tkinter import ttk

import gui_webview as _g


class TkApp:
    def __init__(self) -> None:
        self.root = tk.Tk()
        self.root.title("ScoreH")
        # Same icon as the packaged exe and the webview window. iconbitmap needs a real .ico
        # (Windows-only); iconphoto is the fallback for builds without one, and a missing icon
        # must never stop the window from opening.
        try:
            import os as _os

            _ico = _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "icon",
                                 "scoreh.ico")
            if _os.path.isfile(_ico):
                self.root.iconbitmap(default=_ico)
            _png = _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "icon",
                                 "scoreh_64.png")
            if _os.path.isfile(_png):
                self._icon_img = tk.PhotoImage(file=_png)   # keep a reference
                self.root.iconphoto(True, self._icon_img)
        except Exception:  # noqa: BLE001
            pass
        self.root.geometry("860x620")
        self.root.minsize(680, 460)
        self.proc: subprocess.Popen | None = None
        self.port = 8765
        self._build()

    def _build(self) -> None:
        bar = ttk.Frame(self.root, padding=(12, 10))
        bar.pack(fill="x")
        ttk.Label(bar, text="ScoreH 推理引擎",
                  font=("Segoe UI", 14, "bold")).pack(side="left")
        self.status = ttk.Label(bar, text="未启动", foreground="#888888")
        self.status.pack(side="right")

        ctl = ttk.Frame(self.root, padding=(12, 0))
        ctl.pack(fill="x")
        ttk.Label(ctl, text="端口").pack(side="left")
        self.port_var = tk.StringVar(value="8765")
        ttk.Entry(ctl, textvariable=self.port_var, width=8).pack(side="left", padx=(4, 14))
        ttk.Label(ctl, text="后端").pack(side="left")
        self.backend = tk.StringVar(value="fast")
        ttk.Combobox(ctl, textvariable=self.backend, width=10, state="readonly",
                     values=("fast", "coexist", "lowvram", "cpu")).pack(side="left", padx=(4, 14))
        self.btn_start = ttk.Button(ctl, text="启动服务", command=self.start)
        self.btn_start.pack(side="left", padx=4)
        self.btn_stop = ttk.Button(ctl, text="停止", command=self.stop, state="disabled")
        self.btn_stop.pack(side="left", padx=4)
        ttk.Button(ctl, text="打开聊天", command=self.open_chat).pack(side="left", padx=4)

        self.log = tk.Text(self.root, height=24, wrap="none", state="disabled",
                           font=("Consolas", 9), bg="#11161f", fg="#c9d4e3",
                           insertbackground="#c9d4e3", relief="flat")
        self.log.pack(fill="both", expand=True, padx=12, pady=10)
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

    def _append(self, s: str) -> None:
        self.log.configure(state="normal")
        self.log.insert("end", s)
        self.log.see("end")
        self.log.configure(state="disabled")

    def start(self) -> None:
        if self.proc is not None and self.proc.poll() is None:
            return
        try:
            self.port = int(self.port_var.get() or 8765)
        except ValueError:
            self.port = 8765
        try:
            cmd = _g._server_cmd(self.backend.get(), self.port, 0, True, 32)
            self._append("$ " + " ".join(cmd) + "\n")
            self.proc = subprocess.Popen(
                cmd, cwd=_g._ROOT, stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT, text=True, encoding="utf-8",
                errors="replace", bufsize=1, env=_g._CHILD_ENV, **_g._quiet())
            if _g._guard is not None:
                _g._guard.assign_child_to_job(self.proc.pid)
        except Exception as exc:  # noqa: BLE001
            self._append(f"启动失败: {exc}\n")
            return
        threading.Thread(target=self._read, args=(self.proc.stdout,), daemon=True).start()
        self.btn_start.configure(state="disabled")
        self.btn_stop.configure(state="normal")
        self.status.configure(text="启动中…", foreground="#3b82f6")

    def _read(self, pipe) -> None:
        for line in iter(pipe.readline, ""):
            self._append(line)
            if line.startswith("ScoreH serve on"):
                self.status.configure(text=f"已就绪 · 端口 {self.port}",
                                      foreground="#22c55e")
        if self.proc is not None and self.proc.poll() is not None:
            self.btn_start.configure(state="normal")
            self.btn_stop.configure(state="disabled")
            self.status.configure(text="已停止", foreground="#888888")

    def stop(self) -> None:
        if self.proc is not None and self.proc.poll() is None:
            asked = False
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{self.port}/shutdown", timeout=4)
                asked = True
            except Exception:  # noqa: BLE001
                pass
            try:
                self.proc.wait(timeout=8 if asked else 1.5)
            except subprocess.TimeoutExpired:
                subprocess.run(["taskkill", "/F", "/T", "/PID", str(self.proc.pid)],
                               capture_output=True, **_g._quiet())
        self.proc = None
        self.btn_start.configure(state="normal")
        self.btn_stop.configure(state="disabled")
        self.status.configure(text="已停止", foreground="#888888")

    def open_chat(self) -> None:
        webbrowser.open(f"http://127.0.0.1:{self.port}/")

    def _on_close(self) -> None:
        self.stop()
        self.root.destroy()

    def run(self) -> None:
        self.root.mainloop()


def run_tk() -> int:
    app = TkApp()
    if _g._guard is not None:
        _g._guard.mark_launch_ready()
        _g._guard.log_startup("tkinter control panel opened")
    app.run()
    return 0
