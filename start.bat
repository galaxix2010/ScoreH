@echo off
rem ============================================================================
rem  ScoreH desktop launcher  --  keep this file ASCII-ONLY!
rem
rem  Double-click = start the ScoreH GUI windowed via pythonw (Python WITHOUT a
rem  console), then return immediately -- so NO cmd window is left open. Server
rem  command-line/log output still shows INSIDE the GUI window's log panel.
rem  No frozen .exe is involved, so SmartScreen shows no "dangerous program"
rem  prompt either.
rem
rem  (Want zero-cmd AND a standalone file? Use ScoreH.exe -- it is windowed too
rem  with the log inside the window; but unsigned exes can trip SmartScreen.)
rem
rem  Why ASCII-only: cmd.exe parses .bat with the OEM code page, NOT UTF-8.
rem  Chinese bytes can be mis-decoded into | & > and make cmd RUN the comment.
rem ============================================================================
setlocal
chcp 65001 >nul
cd /d "%~dp0"

where pythonw >nul 2>nul
if errorlevel 1 (
    echo [ScoreH] Python not found on PATH.
    echo          Install Python 3.12 ^(checked "Add to PATH"^), then retry.
    pause
    exit /b 1
)

rem Launch windowed (pythonw = no console) and return at once -> no lingering
rem cmd window. Any startup error is invisible under pythonw; to debug, run
rem   python desktop\launcher.py
rem from a terminal instead.
start "" pythonw desktop\launcher.py %*
endlocal