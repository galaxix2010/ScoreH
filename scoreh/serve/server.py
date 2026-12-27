"""HTTP server: /health + /v1/models + /v1/completions-ids + /v1/chat/completions.

The text interface (/v1/chat/completions) runs the Qwen4 chat encoder + BPE
tokenizer in the server process; generation goes to the engine subprocess over
the line protocol (CPU-numpy or native CUDA backend). SSE streaming and
client-disconnect cancellation included.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Callable

from ..chat_encoder import parse_assistant_response_ids
from ..engine import protocol
from ..engine.engine import (KV_OFFLOAD_RESIDENT, host_available_bytes,
                             kv_streaming_policy)
from ..tokenizer import StreamDecoder

ENGINE_MOD = "scoreh.engine"

# rc280: streaming a tool call buffers its XML until generation ends, so the
# client sees no SSE events while the model writes a (possibly large) tool
# call.  DSH/pi-ai's stream idle watchdog is 300 s (no event = TIMEOUT), and the
# server used to keep generating after the client gave up while _gen_lock
# blocked the retry.  Mitigations:
#   * HEARTBEAT: while a named tool-call block is being buffered, send an
#     empty tool_calls arguments delta every few seconds (a valid SSE chunk;
#     pi-ai emits toolcall_delta, which resets its idle timer, without changing
#     the text/tool arguments);
#   * GRACE: after a complete </tool_call>, allow a short run of tokens for a
#     possible next tool call, then stop the engine (trailing prose after a
#     tool call is not used by the streaming client anyway);
#   * CAP: an unclosed/multi tool-call stream is stopped after this many tokens
#     instead of running to max_tokens=65536 (~12 min at 90 tok/s).
# 20 s: well inside DSH's 300 s idle window, and only ~6 zero-width content
# deltas over a 2-minute tool call (each heartbeat is fed back as DSH content,
# so keep it sparse).
TOOL_CALL_HEARTBEAT_S = 20.0
TOOL_CALL_GRACE_TOKENS = 64
TOOL_CALL_MAX_TOKENS = 8192
# rc285: if a DSH tool call still hits the cap / is malformed (e.g. the model
# tries to write a >16K-token game in one go), do not just return the short
# "incomplete" notice and leave the task undone.  Reset to system+user and
# retry once with an explicit minimal-first-version instruction; streaming
# has only emitted zero-width heartbeats so far, so nothing is duplicated.
COMPACT_RETRY_MAX_NEW = 8192
COMPACT_RETRY_NOTE = (
    "\n\n[ScoreH 重试·立即执行] 上一次工具调用超长或未完成，已被丢弃。"
    "本回合只提供 write 工具，必须调用一次 write（不要调用 pwsh/glob/read/apply_patch）；"
    "只做最小可运行版本：创建/覆盖目标文件，全部内容控制在约 "
    "150–250 行（约 3000–5000 token），必须完整闭合、可直接运行；"
    "不要写扩展功能、BOSS 或复杂特效（后续再迭代），不要先读文件。"
)

# rc281: DSH + ScoreH infinite tool-call loops.
# Evidence (2026-12-20, session-7b05be9c): with prior assistant
# `reasoning_content` replayed into the prompt, the model repeated the same
# reasoning and alternated `apply_patch Delete File` / `Add File +<!DOCTYPE
# html>` for 262 steps (26+ minutes) after the user typed "继续"; the input grew
# from ~62K to 139K tokens. Replaying the same request with prior reasoning
# stripped changed the next call from Delete to `read`; a clean task+user-only
# context made it inspect the workspace (`glob`) in 1.5s. rc281 therefore:
#   * strips historical reasoning_content for tool-rich dsh-compat requests
#     (the current turn's reasoning is still generated and returned normally);
#   * detects a repeated tool-call cycle (period 1..4, >=3 cycles) in the
#     incoming messages and resets the model context to system + user messages
#     (keeping the original task and the latest "继续"), with a note to split
#     the work; a loop that persists beyond LOOP_HARD_STOP_CALLS gets a short
#     text reply instead of another tool call;
#   * never flushes a huge malformed <tool_call> as raw content back to DSH:
#     that is what poisoned this session's history (40KB raw XML from steps 2-5).
DSH_AGENT_MIN_TOOLS = 10
LOOP_MIN_CYCLES = 3
LOOP_MAX_PERIOD = 4
LOOP_HARD_STOP_CALLS = 48
# rc283: a full-file `write` spiral was not caught by exact 3-cycle detection:
# steps 6-7 wrote the same 10,230-byte args (period 1, only 2 repeats), step 8
# wrote 10,230 bytes with a tiny diff, and step 9 repeated the text without a
# tool call.  An identical call twice is already a loop (period 1 -> 2 cycles);
# three consecutive full-file writes to the same path are also treated as a
# rewrite spiral even when the content differs slightly.
# rc284: session-6c680625 wrote the same file four times with a Delete in
# between (W, D, W, W); the consecutive-3 rule missed it and step 9 hit a CUDA
# illegal-memory-access.  Count writes in the last 5 tool calls instead.
LOOP_WRITE_REWRITE_MIN = 3
LOOP_REWRITE_WINDOW = 5
LOOP_RESET_NOTE = (
    "\n\n[ScoreH 循环保护] 检测到工具调用在连续重复（同一操作反复出现），"
    "已忽略此前的助手/工具历史。不要再反复列目录、检查空文件夹；"
    "如果已有写入的文件，直接读取/运行验证，不要重复整文件重写，必要时只做小补丁；"
    "如果还没有文件，立即用一次 write 写出最小可运行完整版（约 150–250 行，必须完整闭合），"
    "再迭代加功能。"
)
LOOP_STOP_TEXT = (
    "ScoreH 已中止本轮：工具调用连续重复，继续执行只会空转。"
    "工作区文件已保留。请新开一个会话（或停止后重新发送任务），"
    "并把任务拆成更小的步骤，例如先做基础可玩版，确认后再迭代加功能。"
)
DSH_TOOL_TRUNC_TEXT = (
    "[ScoreH] 工具调用生成不完整（已截断或格式错误），本次未执行。"
    "请重试，或把任务拆成更小的步骤（例如先写基础版，再迭代）；"
    "不要反复删除、重建同一个文件。"
)
# rc282: DSH + ScoreH tool-call budget hint.
# A fresh session with the ambitious "弹幕/特效拉满" prompt generated 16,469
# tokens (162.8 s) and hit the 16,384 tool-call cap; a diagnostic run with the
# cap raised to 65,536 still did not finish after 26,000 tokens / 304.6 s.
# Raising the cap is not the fix: the model needs to write a complete compact
# version.  Adding this budget hint to the last user message for DSH agent
# requests made the same prompt finish a complete game: generic-core hint ->
# apply_patch 7,239 chars (ends </html>), task-specific hint -> write 6,717
# chars; fresh compact prompt -> write 9,374 chars.  The hint is server-only
# (not stored in DSH history) and is skipped if it is already present.
DSH_BUDGET_NOTE = (
    "\n\n[ScoreH 工具调用预算] 单次 write/apply_patch 不要写超长内容：单文件请控制在约 "
    "250–350 行（约 6000 token 内），但要把用户这次要求里的核心可玩内容/功能一次写完整，"
    "保证文件闭合、可直接运行；任务较大时先完成完整可玩的基础版，再分 2–3 次迭代补更多"
    "特效/细节，不要一次生成超长文件。写完后先检查/运行验证，不要重复整文件重写；"
    "新建或整体重写文件用 write；apply_patch 只用于局部小改，且补丁必须合法"
    "（Add File 的每行以 + 开头、以 *** End Patch 结尾）。"
)


def _content_text(content) -> str:
    """Plain text of an OpenAI message content (string or content parts)."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            str(b.get("text") or "") for b in content
            if isinstance(b, dict) and b.get("type") in ("text", "input_text", "output_text")
        )
    return "" if content is None else str(content)


def _strip_zero_width(content):
    """Remove the zero-width heartbeat characters from a content value."""
    if isinstance(content, str):
        return content.replace("\u200b", "")
    if isinstance(content, list):
        out = []
        for b in content:
            if isinstance(b, dict):
                b2 = dict(b)
                if isinstance(b2.get("text"), str):
                    b2["text"] = b2["text"].replace("\u200b", "")
                out.append(b2)
            else:
                out.append(b)
        return out
    return content


def _tool_call_pairs(messages) -> list[tuple[str, str]]:
    calls: list[tuple[str, str]] = []
    for m in messages:
        if not isinstance(m, dict) or m.get("role") != "assistant":
            continue
        for tc in m.get("tool_calls") or []:
            if not isinstance(tc, dict):
                continue
            fn = tc.get("function") or {}
            args = fn.get("arguments")
            if not isinstance(args, str):
                try:
                    args = json.dumps(args, ensure_ascii=False, sort_keys=True)
                except (TypeError, ValueError):
                    args = str(args)
            calls.append((str(fn.get("name") or ""), args))
    return calls


def _tool_call_signatures(messages) -> list[str]:
    return [name + "|" + args.strip() for name, args in _tool_call_pairs(messages)]


def _write_target(name: str, args: str) -> str:
    """Path of a full-file `write` call; other tools return ''."""
    if name != "write":
        return ""
    try:
        a = json.loads(args)
    except (TypeError, ValueError):
        return ""
    if not isinstance(a, dict):
        return ""
    return str(a.get("file_path") or a.get("path") or "").strip()


def _append_note_to_user(messages, note: str, *, first: bool = False) -> None:
    """Append a server-side note to the first/last user message (idempotent).

    Static budget guidance must stay on the *first* user message: an agent
    harness may add later user nudges (verification / gate) after tool rounds.
    Attaching the same static note to the last user would move it from one
    message to another between rounds, so the previous prompt is no longer a
    prefix of the next one and the engine's prompt-prefix cache misses on
    every gate/follow-up. Dynamic reset notes still belong to the last user.
    """
    marker = note.strip()
    ordered = messages if first else reversed(messages)
    for m in ordered:
        if m.get("role") != "user":
            continue
        c = m.get("content")
        if marker and marker in _content_text(c):
            return
        if isinstance(c, list):
            m["content"] = c + [{"type": "text", "text": note}]
        elif isinstance(c, str):
            m["content"] = c + note
        else:
            m["content"] = (str(c) if c is not None else "") + note
        return
    messages.append({"role": "user", "content": marker})


def _append_note_to_last_user(messages, note: str) -> None:
    """Append a server-side note to the last user message (idempotent)."""
    _append_note_to_user(messages, note, first=False)


def _append_note_to_first_user(messages, note: str) -> None:
    """Append a server-side note to the first user message (idempotent)."""
    _append_note_to_user(messages, note, first=True)


def detect_tool_call_loop(messages, min_cycles: int = LOOP_MIN_CYCLES,
                          max_period: int = LOOP_MAX_PERIOD) -> tuple[bool, int, int]:
    """Return (is_loop, total_tool_calls, cycle_period).

    period 1 (identical call repeated) triggers at 2 cycles; periods 2-4 need
    ``min_cycles``.  A period of 0 means three consecutive full-file writes to
    the same path (content may differ slightly) = rewrite spiral.
    """
    pairs = _tool_call_pairs(messages)
    calls = [name + "|" + args.strip() for name, args in pairs]
    n = len(calls)
    for period in range(1, max_period + 1):
        cycles = 2 if period == 1 else min_cycles
        span = cycles * period
        if n >= span:
            tail = calls[-span:]
            if all(tail[i] == tail[i + period] for i in range(span - period)):
                return True, n, period
    if n >= LOOP_WRITE_REWRITE_MIN:
        counts: dict[str, int] = {}
        for name, args in pairs[-LOOP_REWRITE_WINDOW:]:
            target = _write_target(name, args)
            if target:
                counts[target] = counts.get(target, 0) + 1
        if any(c >= LOOP_WRITE_REWRITE_MIN for c in counts.values()):
            return True, n, 0
    return False, n, 0


_FATAL_ENGINE_MARKERS = (
    "illegal memory access", "device-side assert", "unspecified launch failure",
    "cuda error", "cudaerror", "vram_read failed", "vram_write failed",
    "vram_read: an", "vram_write: an",
)


def _is_fatal_engine_error(text: str) -> bool:
    """CUDA faults are sticky: the engine process stays alive but is poisoned."""
    low = str(text).lower()
    return any(m in low for m in _FATAL_ENGINE_MARKERS)


def prepare_dsh_agent_messages(messages, *, reset: bool = False) -> list:
    """Strip replayed reasoning/heartbeat noise; on a loop keep task+user only."""
    out: list = []
    for m in messages:
        if not isinstance(m, dict):
            continue
        role = m.get("role")
        if role in ("assistant", "tool"):
            if reset:
                continue
            m2 = dict(m)
            for key in ("reasoning_content", "reasoning", "reasoning_text"):
                m2.pop(key, None)
            if "content" in m2:
                m2["content"] = _strip_zero_width(m2["content"])
            out.append(m2)
            continue
        m2 = dict(m)
        if "content" in m2:
            m2["content"] = _strip_zero_width(m2["content"])
        out.append(m2)
    if reset:
        _append_note_to_last_user(out, LOOP_RESET_NOTE)
    _append_note_to_first_user(out, DSH_BUDGET_NOTE)
    return out


class EngineCrashed(RuntimeError):
    pass


class EngineHandle:
    """One engine subprocess: spawn, READY handshake, GEN streaming, STOP, restart."""

    def __init__(self, gguf: str, init_mode: str = "all",
                 backend: str = "cpu", fast: bool = False, lowvram: bool = False,
                 max_ctx: int = 0, ple_gguf: str = "", spec_k: int = 0,
                 mmvq: bool = False, mmvq_shared: bool = False,
                 expert_mmvq: bool = False,
                 prefill_chunk: int = 1024, kv_fmt: str = "f16",   # see engine.py
                 idx_top_k: int = 0, kv_offload: bool = False,
                 kv_resident: int = KV_OFFLOAD_RESIDENT):
        self.gguf = gguf
        self.init_mode = init_mode
        self.backend = backend
        self.fast = fast
        self.lowvram = lowvram
        self.max_ctx = max_ctx
        self.ple_gguf = ple_gguf
        self.spec_k = spec_k
        self.mmvq = mmvq
        self.mmvq_shared = bool(mmvq_shared)
        self.expert_mmvq = expert_mmvq
        self.prefill_chunk = prefill_chunk
        self.kv_fmt = kv_fmt
        self.idx_top_k = idx_top_k
        self.kv_offload = bool(kv_offload)
        self.kv_resident = int(kv_resident)
        self.proc: subprocess.Popen | None = None
        self.caps: dict = {}
        self.deaths: list[float] = []
        self._lock = threading.Lock()
        self._gen_lock = threading.Lock()  # serializes GEN streams (one engine subprocess)

    def _spawn(self) -> None:
        if getattr(sys, "frozen", False):
            # frozen exe: re-execute ourselves in headless engine mode
            cmd = [sys.executable, "--engine", "--gguf", self.gguf,
                   "--init-mode", self.init_mode, "--backend", self.backend]
        else:
            cmd = [sys.executable, "-m", ENGINE_MOD, "--gguf", self.gguf,
                   "--init-mode", self.init_mode, "--backend", self.backend]
        if self.fast:
            cmd.append("--fast")
        if self.lowvram:
            cmd.append("--lowvram")
        if self.max_ctx > 0:
            cmd += ["--max-ctx", str(self.max_ctx)]
        if self.ple_gguf:
            cmd += ["--ple-gguf", self.ple_gguf]
        if self.spec_k > 0:
            cmd += ["--spec", str(self.spec_k)]
        if self.mmvq:
            cmd.append("--mmvq")
        if self.mmvq_shared:
            cmd.append("--mmvq-shared")
        if self.expert_mmvq:
            cmd.append("--expert-mmvq")
        if self.kv_fmt != "f32":
            cmd += ["--kv-fmt", self.kv_fmt]
        if self.idx_top_k > 0:
            cmd += ["--idx-top-k", str(self.idx_top_k)]
        if self.prefill_chunk != 1024:
            cmd += ["--prefill-chunk", str(int(self.prefill_chunk))]
        if self.kv_offload:
            cmd += ["--kv-offload", "--kv-resident", str(self.kv_resident)]
        # Force UTF-8 stdio in the engine child: its piped stdout defaults to the
        # LOCALE encoding (cp936 on Chinese Windows), and an ERROR line carrying a
        # non-ASCII character (e.g. the em dash in "…free — stop the other…") would
        # then fail this process's UTF-8 readline with a confusing UnicodeDecodeError
        # instead of surfacing the real engine error.
        env = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1"}
        self.proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            text=True, encoding="utf-8", bufsize=1, env=env,
        )
        line = self.proc.stdout.readline()
        kind, payload = protocol.parse(line)
        if kind != "READY":
            raise EngineCrashed(f"engine did not send READY (got {kind!r})")
        self.caps = payload if isinstance(payload, dict) else {}

    def ensure_alive(self) -> None:
        with self._lock:
            now = time.time()
            self.deaths = [t for t in self.deaths if now - t < 600.0]
            if self.proc is not None and self.proc.poll() is None:
                return
            if self.proc is not None:
                self.deaths.append(now)
            if len(self.deaths) >= 3:
                raise EngineCrashed("engine crash-loop: 3 deaths in 10 minutes")
            self._spawn()

    def recover(self) -> None:
        """Kill a CUDA-faulted engine so the next ensure_alive() respawns it.

        Illegal-memory-access is sticky: the process stays alive, so
        ensure_alive() would keep reusing it and every later request fails at
        vram_write (observed in DSH session-6c680625 turns 2-3).  Killing it
        makes ensure_alive() count the death and spawn a fresh engine on the
        next attempt (still limited to 3 deaths / 10 min).
        """
        with self._lock:
            proc = self.proc
            if proc is None or proc.poll() is not None:
                return
            try:
                proc.kill()
                proc.wait(timeout=5)
            except (OSError, subprocess.TimeoutExpired):
                pass

    def generate_stream(self, ids: list[int], max_new: int, on_token: Callable[[int], None],
                        temperature: float = 0.0, top_k: int = 20, top_p: float = 0.95,
                        seed: int | None = None, min_p: float = 0.0,
                        repetition_penalty: float | None = None,
                        frequency_penalty: float = 0.0,
                        presence_penalty: float = 0.0,
                        session: str | None = None) -> dict:
        """GEN -> T* -> DONE. Returns stats; raises EngineCrashed on death/ERROR.

        Serialized by _gen_lock: the engine subprocess has one command stream and
        one stdout, so two concurrent requests would interleave GEN lines and
        fight over the same token lines — the lock makes prewarm and user
        requests queue safely instead of corrupting each other.
        """
        retried = False
        while True:
            self.ensure_alive()
            fatal = False
            tokens = 0
            try:
                with self._gen_lock:
                    req = {"ids": ids, "max_new": max_new, "temperature": temperature,
                           "top_k": top_k, "top_p": top_p, "min_p": min_p,
                           "frequency_penalty": frequency_penalty,
                           "presence_penalty": presence_penalty}
                    if seed is not None:
                        req["seed"] = seed
                    if repetition_penalty is not None:
                        req["repetition_penalty"] = repetition_penalty
                    if session:
                        req["session"] = str(session)
                    self.proc.stdin.write("GEN " + json.dumps(req, separators=(",", ":")) + "\n")
                    self.proc.stdin.flush()
                    while True:
                        line = self.proc.stdout.readline()
                        if not line:
                            raise EngineCrashed("engine died mid-generation")
                        kind, payload = protocol.parse(line)
                        if kind == "T":
                            on_token(int(payload))
                            tokens += 1
                        elif kind == "DONE":
                            return payload if isinstance(payload, dict) else {"tokens": tokens}
                        elif kind == "ERROR":
                            msg = f"engine error: {payload}"
                            fatal = _is_fatal_engine_error(msg)
                            if fatal:
                                self.recover()
                            raise RuntimeError(msg)
                        # ignore stray PONG/other lines
            except RuntimeError as exc:
                # A CUDA fault before any token was emitted: respawn and retry
                # once, so the user's "继续" does not fail on a poisoned
                # engine.  With tokens already streamed, do not duplicate them;
                # the next request will respawn the engine.
                if fatal and not retried and tokens == 0:
                    retried = True
                    continue
                raise exc

    def cancel(self) -> None:
        with self._lock:
            if self.proc is not None and self.proc.poll() is None:
                try:
                    self.proc.stdin.write("STOP\n")
                    self.proc.stdin.flush()
                except OSError:
                    pass

    def shutdown(self) -> None:
        with self._lock:
            if self.proc is not None and self.proc.poll() is None:
                try:
                    self.proc.stdin.write("SHUTDOWN\n")
                    self.proc.stdin.flush()
                    self.proc.wait(timeout=5)
                except (OSError, subprocess.TimeoutExpired):
                    self.proc.kill()

def _thinking_controls(req: dict, dsh_compat: bool) -> tuple:
    """(enable_thinking, reasoning_effort) for render_tokens.

    DSH compatibility mode (rc217, --dsh-compat): DSH's scoreh requests carry NO
    thinking fields, so chat_encoder maps (None, None) -> "off" (46-question greedy
    bench: 39/46). With this mode such requests default to reasoning_effort="low"
    (45/46, stable 46/46, no truncation; rc215). Explicit thinking fields and the
    Web UI (which always sends enable_thinking) are untouched. This lives on the
    ScoreH side so the DSH profile stays stock.
    """
    et = req.get("enable_thinking")
    eff = req.get("reasoning_effort")
    if dsh_compat and et is None and eff is None:
        eff = "low"
    return et, eff


class ServeHandler(BaseHTTPRequestHandler):
    engine: EngineHandle = None  # set by serve()
    tokenizer = None             # Qwen4Tokenizer (set by serve())
    encoder = None               # Qwen4ChatEncoder (set by serve())
    dsh_compat = False           # --dsh-compat (rc217): no thinking fields -> low
    httpd = None                 # ThreadingHTTPServer (set by serve(); /shutdown uses it)
    vram_warn = ""               # startup VRAM-tightness warning (surfaced via /health)
    model_created = 0            # /v1/models "created" timestamp (set by serve())
    started_at = 0.0             # serve() start (surfaced as uptime_s)
    last_gen: dict = {}          # last generation metrics {tok_s, tokens, at}

    def log_message(self, fmt, *args):  # quiet
        pass

    def _send(self, code: int, body: str, ctype: str = "application/json") -> None:
        data = body.encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _err(self, code: int, etype: str, msg: str) -> None:
        """OpenAI-shaped error body: {"error": {"message", "type"}}."""
        self._send(code, json.dumps({"error": {"message": msg, "type": etype}}))

    def _engine_error(self, exc: Exception) -> None:
        """Map an engine-subprocess failure to an HTTP error. The engine's
        CONTEXT_BUDGET guard (oversized cold prompt would outlast the client's
        stream-idle timeout) and a VRAM MemoryError (the context grew past what
        the GPU holds) are request problems, not server faults: report 400 so
        OpenAI-shaped clients stop instead of retrying."""
        text = str(exc)
        if _is_fatal_engine_error(text):
            self.engine.recover()
        if "CONTEXT_BUDGET" in text:
            self._err(400, "invalid_request_error", text)
        elif "VRAM budget" in text or "context limit reached" in text \
                or "context length" in text:
            # The conversation outgrew what this GPU can hold. The engine's text
            # already says what to do (new chat / compact / --max-ctx); pass it
            # through as a request error so clients stop instead of retrying.
            self._err(400, "invalid_request_error", text)
        else:
            self._err(500, "server_error", text)

    def do_GET(self):
        if self.path == "/" or self.path == "/index.html":
            from . import webui
            self._send(200, webui.HTML, "text/html; charset=utf-8")
        elif self.path == "/health":
            from .. import __version__
            alive = self.engine.proc is not None and self.engine.proc.poll() is None
            self._send(200, json.dumps({"ok": alive, "caps": self.engine.caps,
                                        "deaths_10min": len(self.engine.deaths),
                                        "warn": self.vram_warn,
                                        "version": __version__,
                                        "gen": ServeHandler.last_gen,
                                        "uptime_s": (time.time() - ServeHandler.started_at
                                                     if ServeHandler.started_at else 0),
                                        "context_length": getattr(self.engine, "max_ctx", 0) or 1048576}))
        elif self.path == "/v1/models":
            ctx = getattr(self.engine, "max_ctx", 0) or 1048576
            alive = self.engine.proc is not None and self.engine.proc.poll() is None
            self._send(200, json.dumps({
                "object": "list",
                "data": [{"id": "qwen4-35b-a3b", "object": "model",
                          "created": self.model_created, "owned_by": "scoreh",
                          "context_length": ctx,
                          "status": {"value": "loaded" if alive else "unloaded"},
                          "limit": {"context": ctx, "output": ctx - 8},
                          "caps": self.engine.caps}],
            }))
        elif self.path == "/v1/status":
            self._send(200, json.dumps({
                "object": "server.status", "model": "qwen4-35b-a3b",
                "dialects": ["/v1/chat/completions"],
                "context_length": getattr(self.engine, "max_ctx", 0) or 1048576,
                "caps": self.engine.caps, "warn": self.vram_warn}))
        else:
            self._err(404, "invalid_request_error", "not found")

    def do_POST(self):
        if self.path == "/v1/chat/completions":
            self._chat_completions()
        elif self.path == "/v1/completions-ids":
            self._completions_ids()
        elif self.path == "/stop":
            self.engine.cancel()   # STOP between engine tokens (idempotent when idle)
            self._send(200, json.dumps({"ok": True, "stopped": True}))
        elif self.path == "/shutdown":
            self._shutdown()
        else:
            self._err(404, "invalid_request_error", "not found")

    def _shutdown(self):
        """Graceful unload: tear down the engine (frees model/VRAM) then stop.

        The desktop GUI calls this on 「卸载模型」 and on window-close, so the
        engine subprocess is shut down cleanly instead of being orphaned by a
        hard terminate (which skips serve()'s finally and leaks VRAM).
        """
        self.engine.shutdown()
        self._send(200, json.dumps({"ok": True, "unloaded": True}))
        if self.httpd is not None:
            threading.Thread(target=self.httpd.shutdown, daemon=True).start()

    def _read_req(self) -> dict | None:
        try:
            length = int(self.headers.get("Content-Length", "0"))
            return json.loads(self.rfile.read(length) or b"{}")
        except (ValueError, json.JSONDecodeError) as exc:
            self._err(400, "invalid_request_error", f"bad request: {exc}")
            return None

    def _completions_ids(self) -> None:
        req = self._read_req()
        if req is None:
            return
        ids = [int(x) for x in req.get("ids", [])]
        if not ids:
            self._err(400, "invalid_request_error", "empty ids")
            return
        max_new = int(req.get("max_new", req.get("max_tokens", 64)))
        temperature = float(req.get("temperature", 0.0))
        top_k = int(req.get("top_k", 20))
        top_p = float(req.get("top_p", 0.95))
        seed = req.get("seed")
        stream = bool(req.get("stream", False))

        if stream:
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            produced = 0
            try:
                def emit(t: int) -> None:
                    nonlocal produced
                    produced += 1
                    self.wfile.write(f"data: {json.dumps({'token': t})}\n\n".encode())
                    self.wfile.flush()

                stats = self.engine.generate_stream(ids, max_new, emit, temperature,
                                                    top_k, top_p, seed)
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
                if produced == 0 and not stats.get("stopped"):
                    self._sse_error("generated zero tokens")  # P0.3
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                self.engine.cancel()  # client gone -> cancel engine work
            except (EngineCrashed, RuntimeError) as exc:
                self._sse_error(str(exc))
        else:
            try:
                out: list[int] = []
                stats = self.engine.generate_stream(ids, max_new, out.append, temperature,
                                                    top_k, top_p, seed)
                if not out and not stats.get("stopped"):
                    self._err(500, "server_error", "generated zero tokens")
                    return
                self._send(200, json.dumps({"tokens": out, "stats": stats}))
            except (EngineCrashed, RuntimeError, ValueError) as exc:
                self._engine_error(exc)

    def _loop_guard_reply(self, stream: bool, text: str) -> None:
        """End a repeating tool loop with one plain assistant message."""
        created = int(time.time())
        model = "qwen4-35b-a3b"
        usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0,
                 "prompt_tokens_details": {"cached_tokens": 0},
                 "completion_tokens_details": {"reasoning_tokens": 0}}
        if stream:
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            chunk = {"id": f"cmpl-{created}", "object": "chat.completion.chunk",
                     "created": created, "model": model,
                     "choices": [{"index": 0, "delta": {"content": text},
                                  "finish_reason": None}]}
            final = {"id": f"cmpl-{created}", "object": "chat.completion.chunk",
                     "created": created, "model": model,
                     "choices": [{"index": 0, "delta": {},
                                  "finish_reason": "stop"}],
                     "usage": usage}
            self.wfile.write(
                f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n".encode("utf-8"))
            self.wfile.write(
                f"data: {json.dumps(final, ensure_ascii=False)}\n\n".encode("utf-8"))
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()
        else:
            resp = {"id": f"cmpl-{created}", "object": "chat.completion",
                    "created": created, "model": model,
                    "choices": [{"index": 0,
                                 "message": {"role": "assistant", "content": text},
                                 "finish_reason": "stop"}],
                    "usage": usage}
            self._send(200, json.dumps(resp, ensure_ascii=False))

    def _chat_completions(self) -> None:
        req = self._read_req()
        if req is None:
            return
        messages = req.get("messages", [])
        if not messages or not isinstance(messages, list):
            self._err(400, "invalid_request_error", "messages required")
            return
        max_new = int(req.get("max_tokens", req.get("max_completion_tokens",
                                                    req.get("max_new_tokens", 8192))))
        temperature = float(req.get("temperature", 0.0))
        top_k = int(req.get("top_k", 20))
        top_p = float(req.get("top_p", 0.95))
        seed = req.get("seed")
        stream = bool(req.get("stream", False))
        session = str(req.get("session_id") or "").strip()[:256] or None
        _session_kw = {"session": session} if session else {}
        min_p = float(req.get("min_p") or 0.0)
        rp = req.get("repetition_penalty")
        repetition_penalty = float(rp) if rp is not None else None
        # rc280: DSH agent requests carry the full tool set (35 tools) and no
        # explicit repetition_penalty, so greedy decoding was plain rp=1.0.
        # On the 2026-12-20 game task the model wrote a huge `write` tool call
        # and degenerated into repeated JS lines (ctx.beginPath x168, ...).
        # The Web UI has long used rp=1.05 for exactly this; apply the same
        # default to tool-rich dsh-compat requests when the client did not ask
        # for a specific penalty.  scoped by tools>=10 so small-tool benchmark
        # requests (T1/T2) and no-tool requests (T3/T4/T5) keep their rp=1.0
        # baseline.  Explicit client rp always wins.
        if (rp is None and self.dsh_compat and temperature <= 0.0
                and len(req.get("tools") or []) >= 10):
            repetition_penalty = 1.05
        frequency_penalty = float(req.get("frequency_penalty") or 0.0)
        presence_penalty = float(req.get("presence_penalty") or 0.0)
        stop = req.get("stop")
        stops = [s for s in (stop if isinstance(stop, list) else [stop] if stop else [])
                 if isinstance(s, str) and s]
        raw_tools = req.get("tools") or []
        dsh_agent = bool(self.dsh_compat and isinstance(raw_tools, list)
                         and len(raw_tools) >= DSH_AGENT_MIN_TOOLS)
        if dsh_agent:
            looped, call_count, _period = detect_tool_call_loop(messages)
            if looped and call_count >= LOOP_HARD_STOP_CALLS:
                self._loop_guard_reply(stream, LOOP_STOP_TEXT)
                return
            # Historical reasoning replay was the loop trigger; malformed
            # tool-call output used to poison the history with raw XML. Both
            # are handled here, before encoding, for DSH agent requests only.
            messages = prepare_dsh_agent_messages(messages, reset=looped)
        enable_thinking, reasoning_effort = _thinking_controls(req, self.dsh_compat)
        try:
            ids = self.encoder.render_tokens(
                messages, req.get("tools"), add_generation_prompt=True,
                enable_thinking=enable_thinking,
                reasoning_effort=reasoning_effort,
            )
        except Exception as exc:  # noqa: BLE001 — never silent (P0.3)
            self._err(400, "invalid_request_error", f"chat encode failed: {exc}")
            return
        if not ids:
            self._err(400, "invalid_request_error", "empty prompt ids")
            return
        created = int(time.time())
        model = "qwen4-35b-a3b"
        # think markers shared by both paths (stream: state walk; non-stream:
        # reasoning-token counting for usage.completion_tokens_details)
        think_o = self.tokenizer.tokenize_segment("<think>", allow_special=True)[0]
        think_c = self.tokenizer.tokenize_segment("</think>", allow_special=True)[0]
        # <tool_call> control token: the stream path switches from content deltas to
        # tool_calls once this token appears (rc208). The template's tools example
        # tokenizes it with allow_special=True, so the model emits the control token.
        tool_o = self.tokenizer.tokenize_segment("<tool_call>", allow_special=True)[0]
        tool_c = self.tokenizer.tokenize_segment("</tool_call>", allow_special=True)[0]

        # Reasoning budget with forced close ("budget forcing", the mechanism the
        # reasoning-budget samplers of llama.cpp / vLLM use and Claude's thinking
        # budget describes): thinking gets its own cap within max_new; when it is
        # reached the engine is stopped cleanly and generation continues after an
        # injected </think> token, so the remaining budget is the final answer in
        # 正文 instead of the whole turn being eaten by thinking. Only when the
        # generation prompt ends with <think> (thinking on). Per-request
        # `thinking_budget` overrides: 0 = no limit (old behaviour), N = N tokens.
        thinking_on = bool(ids) and ids[-1] == think_o
        tb_req = req.get("thinking_budget")
        if not thinking_on:
            think_budget = 0
        elif tb_req is None:
            think_budget = min(1024, max(32, max_new * 2 // 3))
        else:
            think_budget = max(0, int(tb_req))

        if stream:
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            produced = 0
            tok = self.tokenizer
            sdec = StreamDecoder(tok)   # incremental UTF-8: no U+FFFD at token splits
            # the generation prompt prefills "<think>" (thinking on) or "<think>
            # </think>" (off) — seed the state from the last prompt token
            in_think = [bool(ids) and ids[-1] == think_o]
            stop_hit = [None]
            acc_text: list[str] = []
            gen_ids: list[int] = []   # raw emitted tokens (for the budget-resume)
            # Tool calls (rc208): from the <tool_call> control token on, text is
            # buffered instead of streamed as content; after generation the block
            # is parsed by the same parser as the non-stream path and sent as
            # OpenAI streaming `delta.tool_calls` (finish_reason "tool_calls").
            # A block that is not a valid tool call (truncated / malformed) is
            # flushed as plain content exactly like the old behaviour.
            tc_on = [False]
            tc_deltas: list[str] = []
            tc_index = [0]
            tc_name = [""]
            tc_text = [""]
            tc_closed = [False]
            tc_after = [0]
            tc_tokens = [0]
            tc_cut = [None]
            last_emit = [time.monotonic()]

            def send_tool_heartbeat() -> None:
                """Reset the client's stream-idle watchdog without forming a tool call.

                A zero-width content delta is a real pi-ai text_delta (empty
                strings are ignored, so an empty delta would NOT reset the
                watchdog).  It must not be a tool_calls delta: if the stream is
                then cut by the loop/cap guard and the XML fails to parse, a
                heartbeat-created tool call would otherwise reach the client as
                an empty-arguments call (seen on the 2026-12-20 DSH game task:
                write {} + 40 KB raw XML).  With a content heartbeat a failed
                parse degrades to plain content, exactly like rc208.
                """
                hb = {"id": f"cmpl-{created}", "object": "chat.completion.chunk",
                      "created": created, "model": model,
                      "choices": [{"index": 0, "delta": {"content": "\u200b"},
                                   "finish_reason": None}]}
                self.wfile.write(
                    f"data: {json.dumps(hb, ensure_ascii=False)}\n\n".encode("utf-8"))
                self.wfile.flush()
                last_emit[0] = time.monotonic()

            try:
                def emit(t: int) -> None:
                    nonlocal produced
                    if tc_cut[0] is not None:
                        return
                    produced += 1
                    gen_ids.append(t)
                    if t == think_o:
                        in_think[0] = True
                        return
                    if t == think_c:
                        in_think[0] = False
                        return
                    if t == tool_o:
                        # A tool call starts here: stop content streaming. Its
                        # own text is buffered too, so a parse failure falls back
                        # to exactly the old plain-content stream.
                        if not tc_on[0]:
                            tc_on[0] = True
                            tc_index[0] = 0
                            tc_closed[0] = False
                        else:
                            # back-to-back tool calls: next index/id/name
                            tc_index[0] += 1
                            tc_closed[0] = False
                            tc_after[0] = 0
                            tc_name[0] = ""
                            tc_text[0] = ""
                        last_emit[0] = time.monotonic()
                    if tc_on[0]:
                        tc_tokens[0] += 1
                        if t == tool_c:
                            tc_closed[0] = True
                            tc_after[0] = 0
                        delta = sdec.add(t)
                        if delta:
                            tc_deltas.append(delta)
                            tc_text[0] += delta
                            if not tc_name[0]:
                                s = tc_text[0]
                                i = s.find("<function=")
                                if i >= 0:
                                    j = s.find(">", i + 10)
                                    if j > i:
                                        tc_name[0] = s[i + 10:j].strip()
                        if tc_closed[0] and t != tool_c and t != tool_o:
                            tc_after[0] += 1
                        if tc_name[0]:
                            now = time.monotonic()
                            if now - last_emit[0] >= TOOL_CALL_HEARTBEAT_S:
                                send_tool_heartbeat()
                            if (tc_closed[0]
                                    and tc_after[0] > TOOL_CALL_GRACE_TOKENS):
                                tc_cut[0] = "grace"
                                self.engine.cancel()   # stop trailing output
                                return
                            if tc_tokens[0] > TOOL_CALL_MAX_TOKENS:
                                tc_cut[0] = "cap"
                                self.engine.cancel()   # bound runaway tool call
                                return
                        return
                    delta = sdec.add(t)
                    if not delta:
                        return          # incomplete UTF-8 tail held for the next token
                    if stops and stop_hit[0] is None:
                        acc_text.append(delta)
                        joined = "".join(acc_text)
                        for s in stops:
                            if s in joined:
                                stop_hit[0] = s
                                self.engine.cancel()  # STOP between engine tokens
                                return
                    field = "reasoning_content" if in_think[0] else "content"
                    chunk = {"id": f"cmpl-{created}", "object": "chat.completion.chunk",
                             "created": created, "model": model,
                             "choices": [{"index": 0, "delta": {field: delta},
                                          "finish_reason": None}]}
                    self.wfile.write(
                        f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n".encode("utf-8"))
                    self.wfile.flush()
                    last_emit[0] = time.monotonic()

                # Phase 1 is capped at the thinking budget. The engine stops there
                # deterministically (max_new reached: state == ids + gen_ids[:-1]).
                # If thinking is still open at that point, inject </think> and resume
                # for the rest of max_new (forced close); if thinking ended earlier the
                # resume simply continues the answer. No cross-process cancel race:
                # exactly think_budget tokens are reasoned every time.
                think_cap = min(max_new, think_budget) if think_budget > 0 else max_new
                stats = self.engine.generate_stream(ids, think_cap, emit, temperature,
                                                    top_k, top_p, seed, min_p,
                                                    repetition_penalty,
                                                    frequency_penalty,
                                                    presence_penalty,
                                                    **_session_kw)
                if (think_budget > 0 and stop_hit[0] is None
                        and not stats.get("stopped")
                        and stats.get("tokens", 0) >= think_budget):
                    first_stats = stats
                    if in_think[0]:          # thinking did not close by itself
                        gen_ids.append(think_c)
                        in_think[0] = False
                    try:
                        stats = self.engine.generate_stream(
                            ids + gen_ids, max_new - produced, emit, temperature,
                            top_k, top_p, seed, min_p, repetition_penalty,
                            frequency_penalty, presence_penalty,
                            **_session_kw)
                    except RuntimeError as exc:   # next token was EOS: nothing left
                        if "generated zero tokens" not in str(exc):
                            raise
                        stats = {"tokens": 0, "decode_s": 0.0, "tok_s": None}
                    _dec = ((first_stats.get("decode_s") or 0.0)
                            + (stats.get("decode_s") or 0.0))
                    stats = dict(stats)
                    stats["tokens"] = produced
                    stats["tok_s"] = round(produced / _dec, 2) if _dec > 0 else None
                fin = "stop" if (stop_hit[0] is not None
                                 or stats.get("tokens", produced) < max_new) else "length"
                tool_calls: list[dict] = []
                if tc_on[0]:
                    parse_ids = ([think_o] + gen_ids if (ids and ids[-1] == think_o)
                                 else list(gen_ids))
                    try:
                        parsed = parse_assistant_response_ids(parse_ids, self.tokenizer)
                    except ValueError:
                        parsed = None       # truncated / malformed -> plain text
                    if parsed and parsed["tool_calls"]:
                        tool_calls = parsed["tool_calls"]
                    elif dsh_agent:
                        # rc285: compact retry once before giving up.  The first
                        # attempt may have been a >8K-token write; the stream has
                        # only carried zero-width heartbeats so far, so resetting
                        # to system+user and generating a minimal complete
                        # version loses no visible text.  Never flush raw XML
                        # back to DSH (that poisoned the 262-step loop).
                        tc_deltas.clear()
                        retry_text = None
                        try:
                            retry_msgs = prepare_dsh_agent_messages(messages, reset=True)
                            _append_note_to_last_user(retry_msgs, COMPACT_RETRY_NOTE)
                            retry_tools = [
                                t for t in (req.get("tools") or [])
                                if isinstance(t, dict)
                                and isinstance(t.get("function"), dict)
                                and t["function"].get("name") == "write"
                            ]
                            retry_ids = self.encoder.render_tokens(
                                retry_msgs, retry_tools or req.get("tools"),
                                add_generation_prompt=True,
                                enable_thinking=enable_thinking,
                                reasoning_effort=reasoning_effort)
                            retry_out: list[int] = []
                            retry_stats = self.engine.generate_stream(
                                retry_ids, min(max_new, COMPACT_RETRY_MAX_NEW),
                                retry_out.append, temperature, top_k, top_p, seed,
                                min_p, repetition_penalty, frequency_penalty,
                                presence_penalty, **_session_kw)
                            retry_parse_ids = ([think_o] + retry_out
                                               if (retry_ids and retry_ids[-1] == think_o)
                                               else retry_out)
                            try:
                                retry_parsed = parse_assistant_response_ids(
                                    retry_parse_ids, self.tokenizer)
                            except ValueError:
                                retry_parsed = None
                            if retry_parsed and retry_parsed["tool_calls"]:
                                tool_calls = retry_parsed["tool_calls"]
                                stats = retry_stats
                            elif retry_parsed and retry_parsed["content"]:
                                retry_text = retry_parsed["content"]
                            else:
                                retry_text = DSH_TOOL_TRUNC_TEXT
                        except (EngineCrashed, RuntimeError, ValueError):
                            retry_text = DSH_TOOL_TRUNC_TEXT
                        if not tool_calls:
                            chunk = {"id": f"cmpl-{created}",
                                     "object": "chat.completion.chunk",
                                     "created": created, "model": model,
                                     "choices": [{"index": 0,
                                                  "delta": {"content": retry_text or DSH_TOOL_TRUNC_TEXT},
                                                  "finish_reason": None}]}
                            self.wfile.write(
                                f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n".encode("utf-8"))
                            self.wfile.flush()
                            fin = "stop"
                    else:
                        # degrade to the pre-rc208 behaviour: buffered text as content
                        field = "reasoning_content" if in_think[0] else "content"
                        for delta in tc_deltas:
                            chunk = {"id": f"cmpl-{created}",
                                     "object": "chat.completion.chunk",
                                     "created": created, "model": model,
                                     "choices": [{"index": 0, "delta": {field: delta},
                                                  "finish_reason": None}]}
                            self.wfile.write(
                                f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n".encode("utf-8"))
                        self.wfile.flush()
                        tc_deltas.clear()
                if tool_calls:
                    # OpenAI streaming shape: one delta carries index/id/type/name
                    # (+ an empty arguments string), the next the JSON arguments.
                    for i, tc in enumerate(tool_calls):
                        args = json.dumps(tc.get("arguments") or {}, ensure_ascii=False)
                        head = {"id": f"cmpl-{created}",
                                "object": "chat.completion.chunk",
                                "created": created, "model": model,
                                "choices": [{"index": 0, "delta": {"tool_calls": [
                                    {"index": i, "id": f"call_{i}", "type": "function",
                                     "function": {"name": tc["name"], "arguments": ""}}]},
                                    "finish_reason": None}]}
                        body = {"id": f"cmpl-{created}",
                                "object": "chat.completion.chunk",
                                "created": created, "model": model,
                                "choices": [{"index": 0, "delta": {"tool_calls": [
                                    {"index": i, "function": {"arguments": args}}]},
                                    "finish_reason": None}]}
                        self.wfile.write(
                            f"data: {json.dumps(head, ensure_ascii=False)}\n\n".encode("utf-8"))
                        self.wfile.write(
                            f"data: {json.dumps(body, ensure_ascii=False)}\n\n".encode("utf-8"))
                    self.wfile.flush()
                    fin = "tool_calls"
                final = {"id": f"cmpl-{created}", "object": "chat.completion.chunk",
                         "created": created, "model": model,
                         "choices": [{"index": 0, "delta": {}, "finish_reason": fin}]}
                if stats:   # additive: token usage + decode throughput for the UI
                    final["usage"] = {"prompt_tokens": len(ids),
                                      "completion_tokens": stats.get("tokens", produced)}
                    if stats.get("tok_s") is not None:
                        final["tok_s"] = stats["tok_s"]
                    ServeHandler.last_gen = {"tok_s": stats.get("tok_s"),
                                             "tokens": stats.get("tokens", 0),
                                             "at": time.time()}
                self.wfile.write(
                    f"data: {json.dumps(final, ensure_ascii=False)}\n\n".encode("utf-8"))
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
                if produced == 0 and not stats.get("stopped"):
                    self._sse_error("generated zero tokens")  # P0.3
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                self.engine.cancel()  # client gone -> cancel engine work
            except (EngineCrashed, RuntimeError) as exc:
                self._sse_error(str(exc))
        else:
            try:
                out: list[int] = []
                stop_hit = [None]
                acc_text: list[str] = []
                in_think2 = [bool(ids) and ids[-1] == think_o]
                sdec2 = StreamDecoder(self.tokenizer)  # for stop-string matching

                def emit_id(t: int) -> None:
                    out.append(t)
                    if t == think_o:
                        in_think2[0] = True
                    elif t == think_c:
                        in_think2[0] = False
                    if stops and stop_hit[0] is None:
                        acc_text.append(sdec2.add(t))
                        joined = "".join(acc_text)
                        if any(s in joined for s in stops):
                            stop_hit[0] = True
                            self.engine.cancel()  # STOP between engine tokens

                # Phase 1 capped at the thinking budget (deterministic: the engine
                # stops exactly at max_new with state == ids + out[:-1]). If thinking
                # is still open, inject </think> and resume for the rest of max_new
                # (forced close); if thinking ended earlier the resume just continues.
                think_cap = min(max_new, think_budget) if think_budget > 0 else max_new
                stats = self.engine.generate_stream(ids, think_cap, emit_id, temperature,
                                                    top_k, top_p, seed, min_p,
                                                    repetition_penalty,
                                                    frequency_penalty,
                                                    presence_penalty,
                                                    **_session_kw)
                injected = 0                 # synthetic </think> tokens in out
                if (think_budget > 0 and stop_hit[0] is None
                        and not stats.get("stopped")
                        and stats.get("tokens", 0) >= think_budget):
                    n1 = len(out)
                    if in_think2[0]:       # thinking did not close by itself
                        out.append(think_c)
                        in_think2[0] = False
                        injected = 1
                    first_stats = stats
                    try:
                        stats = self.engine.generate_stream(
                            ids + out, max_new - n1, emit_id, temperature,
                            top_k, top_p, seed, min_p, repetition_penalty,
                            frequency_penalty, presence_penalty,
                            **_session_kw)
                    except RuntimeError as exc:   # next token was EOS
                        if "generated zero tokens" not in str(exc):
                            raise
                        stats = {"tokens": 0, "decode_s": 0.0, "tok_s": None}
                    _dec = ((first_stats.get("decode_s") or 0.0)
                            + (stats.get("decode_s") or 0.0))
                    stats = dict(stats)
                    stats["tokens"] = len(out) - injected
                    # whole-turn throughput; phase-2-only tok_s used to be reported
                    # here (a ~100 tok/s turn showed 64 tok/s when the budget split)
                    stats["tok_s"] = round(stats["tokens"] / _dec, 2) if _dec > 0 else None
                if not out and not stats.get("stopped"):
                    self._err(500, "server_error", "generated zero tokens")
                    return
                if not out:   # user stopped before the first token — graceful empty answer
                    resp = {"id": f"cmpl-{created}", "object": "chat.completion",
                            "created": created, "model": model,
                            "choices": [{"index": 0,
                                         "message": {"role": "assistant", "content": ""},
                                         "finish_reason": "stop"}],
                            "usage": {"prompt_tokens": len(ids), "completion_tokens": 0,
                                      "total_tokens": len(ids),
                                      "prompt_tokens_details": {"cached_tokens": 0},
                                      "completion_tokens_details": {"reasoning_tokens": 0}}}
                    self._send(200, json.dumps(resp, ensure_ascii=False))
                    return
                # parse the assistant response (think / content / tool_calls);
                # the <think> prefill lives in the prompt, not in out — prepend
                # it so the parser sees the full body; an incomplete block
                # (truncated generation) falls back to raw text
                parse_ids = ([think_o] + out) if (ids and ids[-1] == think_o) else out
                has_tools = False
                try:
                    parsed = parse_assistant_response_ids(parse_ids, self.tokenizer)
                    has_tools = bool(parsed["tool_calls"])
                    message = {"role": "assistant",
                               "content": parsed["content"] if parsed["content"] else ""}
                    if parsed["reasoning_content"] is not None:
                        message["reasoning_content"] = parsed["reasoning_content"]
                    if parsed["tool_calls"]:
                        # OpenAI wire format (DSH and other harnesses parse this
                        # exact shape): id/type/function, arguments a JSON string.
                        message["tool_calls"] = [
                            {"id": f"call_{i}", "type": "function",
                             "function": {
                                 "name": tc.get("name", ""),
                                 "arguments": json.dumps(tc.get("arguments", {}),
                                                         ensure_ascii=False),
                             }}
                            for i, tc in enumerate(parsed["tool_calls"])]
                except ValueError:
                    raw = self.tokenizer.decode(out)
                    # budget died mid-block: classify by think state at cutoff —
                    # A reasoning model returns empty content + partial reasoning when the
                    # budget dies inside <think>, so mirror that
                    fb_think = bool(ids) and ids[-1] == think_o
                    for t in out:
                        if t == think_o:
                            fb_think = True
                        elif t == think_c:
                            fb_think = False
                    if dsh_agent:
                        message = {"role": "assistant", "content": DSH_TOOL_TRUNC_TEXT}
                    else:
                        message = ({"role": "assistant", "content": "",
                                    "reasoning_content": raw} if fb_think
                                   else {"role": "assistant", "content": raw})
                fin = "stop" if (stop_hit[0] is not None
                                 or stats.get("tokens", len(out)) < max_new) else "length"
                if has_tools:
                    fin = "tool_calls"   # OpenAI: finish_reason tool_calls when tools were called
                r_tokens = 0
                # the generation prompt prefills <think> (on) or <think></think>
                # (off); reasoning classification starts from that prompt state
                in_think = bool(ids) and ids[-1] == think_o
                for t in out:
                    if t == think_o:
                        in_think = True
                        continue
                    if t == think_c:
                        in_think = False
                        continue
                    if in_think:
                        r_tokens += 1
                resp = {"id": f"cmpl-{created}", "object": "chat.completion",
                        "created": created, "model": model,
                        "choices": [{"index": 0, "message": message,
                                     "finish_reason": fin}],
                        "usage": {"prompt_tokens": len(ids),
                                  "completion_tokens": len(out) - injected,
                                  "total_tokens": len(ids) + len(out) - injected,
                                  "prompt_tokens_details": {"cached_tokens": 0},
                                  "completion_tokens_details": {"reasoning_tokens": r_tokens}}}
                if stats.get("tok_s") is not None:
                    resp["tok_s"] = stats["tok_s"]
                ServeHandler.last_gen = {"tok_s": stats.get("tok_s"),
                                         "tokens": stats.get("tokens", 0),
                                         "at": time.time()}
                self._send(200, json.dumps(resp, ensure_ascii=False))
            except (EngineCrashed, RuntimeError, ValueError) as exc:
                self._engine_error(exc)

    def _sse_error(self, message: str) -> None:
        if _is_fatal_engine_error(message):
            self.engine.recover()
        try:
            body = {"error": {"message": message, "type": "server_error"}}
            self.wfile.write(f"data: {json.dumps(body)}\n\n".encode())
            self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            pass


def _prewarm(handle: EngineHandle) -> None:
    """Absorb the engine's one-time cold-start cost (lazy weight uploads /
    WDDM page-in — ~40s measured on lowvram) in the background at startup, so
    the first user request hits a warm engine instead of appearing to hang."""
    try:
        handle.generate_stream([1], 2, lambda _t: None)
    except Exception:  # noqa: BLE001 — best-effort; real requests surface errors
        pass


def _vram_warning(backend: str, fast: bool, lowvram: bool) -> str:
    """cudaMemGetInfo (scoreh_vram_info) over-reports free VRAM under WDDM when
    another process holds memory, so ask nvidia-smi once at
    startup and warn if the chosen mode cannot fit in dedicated VRAM."""
    need = 22.0 if fast else (5.5 if lowvram else (10.0 if backend == "gpu" else 0.0))
    if need <= 0:
        return ""
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10)
        free_gb = float(out.stdout.strip().splitlines()[0]) / 1024.0
    except Exception:  # noqa: BLE001 — warning is best-effort
        return ""
    if free_gb >= need:
        return ""
    return (f"显存紧张：仅 {free_gb:.1f}GB 空闲，本模式需 ~{need:.0f}GB——有其他进程"
            "（如另一个推理引擎）占用显存。ScoreH 将经 WDDM 换页运行：首请求很慢，且会挤占"
            "对方显存。要全速请停掉对方，或换模式。")


def _auto_ple(gguf: str) -> str:
    """Locate the PLE (Engram n-gram) shard next to the model.

    PLE is part of the model, not an optional extra: with it OFF (`--ple-gguf`
    omitted) the model degenerates into repetition loops on open-ended prompts
    (writing code, long answers) and mangles tool-call arguments. The shard is a
    sibling ``*-00002-of-00002.gguf`` file; when the caller does not pass
    ``--ple-gguf`` we use it so the plain CLI is usable for real work too."""
    if not gguf:
        return ""
    d = os.path.dirname(os.path.abspath(gguf))
    try:
        for name in sorted(os.listdir(d)):
            if name.endswith("-00002-of-00002.gguf"):
                return os.path.join(d, name)
    except OSError:
        pass
    return ""


def serve(gguf: str, port: int = 8765, init_mode: str = "all",
          backend: str = "cpu", fast: bool = False, lowvram: bool = False,
          max_ctx: int = 0, ple_gguf: str = "", spec_k: int = 0,
          mmvq: bool = False, mmvq_shared: bool = False,
          expert_mmvq: bool = False,
          prefill_chunk: int = 1024, kv_fmt: str = "f16",
          dsh_compat: bool = False, idx_top_k: int = 0,
          kv_offload: bool = False, kv_resident: int = KV_OFFLOAD_RESIDENT,
          kv_streaming: str | None = None) -> None:
    from ..chat_encoder import Qwen4ChatEncoder
    from ..tokenizer import Qwen4Tokenizer
    # P1b policy: --kv-offload remains the explicit alias for on; the new
    # --kv-streaming auto only enables the host mirror at >=64K with >=4 GiB
    # host RAM free.  Resolve once, before the engine child is spawned.
    mode = "on" if kv_offload else "off" if kv_streaming is None else str(kv_streaming)
    if mode not in ("off", "on", "auto"):
        raise ValueError("kv_streaming must be one of: off, on, auto")
    if kv_offload and kv_streaming not in (None, "on"):
        raise ValueError("--kv-offload is the alias for --kv-streaming on; "
                         "do not combine it with off/auto")
    kv_offload, stream_reason = kv_streaming_policy(
        mode, max_ctx=max_ctx, backend=backend, spec_k=spec_k,
        host_free_bytes=host_available_bytes())
    if mode == "auto":
        print(f"ScoreH kv-streaming: {stream_reason}", flush=True)
    if not ple_gguf:
        ple_gguf = _auto_ple(gguf)   # PLE is part of the model (see _auto_ple)
        if ple_gguf:
            print(f"ScoreH serve: PLE auto-enabled from {os.path.basename(ple_gguf)}",
                  flush=True)
    ServeHandler.tokenizer = Qwen4Tokenizer(gguf)
    ServeHandler.encoder = Qwen4ChatEncoder(ServeHandler.tokenizer)
    ServeHandler.dsh_compat = bool(dsh_compat)
    handle = EngineHandle(gguf, init_mode, backend, fast, lowvram, max_ctx, ple_gguf, spec_k,
                          mmvq=mmvq, mmvq_shared=mmvq_shared,
                          expert_mmvq=expert_mmvq,
                          prefill_chunk=prefill_chunk, kv_fmt=kv_fmt,
                          idx_top_k=idx_top_k, kv_offload=kv_offload,
                          kv_resident=kv_resident)
    handle.ensure_alive()
    ServeHandler.engine = handle
    ServeHandler.vram_warn = _vram_warning(backend, fast, lowvram)
    ServeHandler.model_created = int(time.time())
    ServeHandler.started_at = time.time()
    if ServeHandler.vram_warn:
        print("WARNING: " + ServeHandler.vram_warn, flush=True)
    mode = f"{backend}{'/fast' if fast else ('/lowvram' if lowvram else '')}"
    if spec_k > 0:
        mode += f"/spec{spec_k}"
    if mmvq:
        mode += "/mmvq"
    if kv_offload:
        mode += f"/kvhost{kv_resident}"
    try:
        # Bind INSIDE the try: if the port is taken (a second server instance),
        # the engine child must still be shut down — otherwise it is orphaned
        # and keeps holding VRAM ("two backends" bug).
        httpd = ThreadingHTTPServer(("127.0.0.1", port), ServeHandler)
        ServeHandler.httpd = httpd   # so POST /shutdown can stop the server gracefully
        print(f"ScoreH serve on http://127.0.0.1:{port} (backend={mode}, caps: {handle.caps})",
              flush=True)
        # rc253: absorb the one-time cold-start cost BEFORE serving requests.
        # It used to run in a daemon thread; /health answered immediately and a
        # benchmark/client could race the prewarm (T1 trial 1 waited 18.2s behind
        # it in the rc252 T1-T5 run, while steady-state T1 was 1.7s).  The
        # reference engine's readiness also waits for its load; doing the same
        # here makes the first served request hit a warm engine.  The socket is
        # already bound, so /health simply answers once this returns.
        _prewarm(handle)
        httpd.serve_forever()
    finally:
        handle.shutdown()


def main(argv=None) -> int:
    import argparse

    ap = argparse.ArgumentParser(prog="python -m scoreh.serve")
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--init-mode", default="all", choices=("all", "s0"))
    ap.add_argument("--backend", default="cpu", choices=("cpu", "gpu"))
    ap.add_argument("--fast", action="store_true",
                    help="gpu dedicated-GPU speed path (requires other GPU engines stopped)")
    ap.add_argument("--lowvram", action="store_true",
                    help="gpu low-VRAM path (~5.5GB, fits beside another engine)")
    ap.add_argument("--max-ctx", type=int, default=16384,
                    help="max total sequence length (prompt+generated). Default 8192: "
                         "measured wall on a 24GB card in --fast (19.1GB weights leave "
                         "room for an 8192-entry KV; the next doubling to 16384 does "
                         "not fit). 0 = unlimited (will MemoryError mid-chat)")
    ap.add_argument("--ple-gguf", default="",
                    help="PLE/Engram n-gram table shard2 (enables PLE; cpu + gpu backend)")
    ap.add_argument("--spec", type=int, default=0,
                    help="MTP speculative-decoding draft length k (cpu backend, greedy; 0 = off)")
    ap.add_argument("--mmvq", action="store_true",
                    help="gpu: 2c mmvq quantized trunk GEMV (Q8_1 activations x raw quant "
                         "blocks) instead of BF16; needs dedicated-window verification")
    ap.add_argument("--mmvq-shared", action="store_true",
                    help="fast arm (opt-in): Q8_1 GEMV for the shared expert too; "
                    "~12-19%% faster and 46q low 46/46, but 18K T2 0/2; default "
                         "is BF16 shared expert (quality arm: T2 2/2)")
    ap.add_argument("--expert-mmvq", action="store_true",
                    help="gpu: IQ4_XS MoE experts use the reference-faithful block-level "
                         "quantized dot instead of the dequant path")
    ap.add_argument("--idx-top-k", type=int, default=0,
                    help="QSA block budget override; 0 = the GGUF's trained value "
                         "(2048). Larger = more blocks attend = stronger long-context "
                         "retrieval, at more time and VRAM")
    ap.add_argument("--kv-fmt", default="f16", choices=("f32", "f16", "q8_0"),
                    help="KV cache storage: f16 (default; half the KV footprint, so a "
                         "long chat fits roughly twice the context at a small precision "
                         "cost); f32 (the original layout); q8_0 (smallest, lossy)")
    ap.add_argument("--dsh-compat", action="store_true",
                    help="DSH compatibility mode: chat requests that carry NO "
                         "enable_thinking / reasoning_effort default to "
                         "reasoning_effort=low (DSH sends no thinking fields; "
                         "46-question greedy: off 39/46 -> low 45/46). Web UI "
                         "and explicit thinking fields are unaffected")
    ap.add_argument("--kv-offload", action="store_true",
                    help="P1b host KV tiering: keep the most recent --kv-resident "
                         "tokens on GPU and mirror KV rows in pinned host RAM; "
                         "lifts the ~40K VRAM ceiling toward 150K+ (f16/q8_0). "
                         "Alias for --kv-streaming on")
    ap.add_argument("--kv-streaming", choices=("off", "on", "auto"), default=None,
                    help="P1b KV tiering policy: off (default), on, or auto "
                         "(enable at >=64K admission window when host RAM has "
                         ">=4 GiB free). --kv-offload is the alias for on")
    ap.add_argument("--kv-resident", type=int, default=KV_OFFLOAD_RESIDENT,
                    help=f"GPU KV ring size for --kv-offload (default {KV_OFFLOAD_RESIDENT})")
    ap.add_argument("--prefill-chunk", type=int, default=1024,
                    help="gpu eager prefill: process tokens in chunks of N with the "
                         "batched HC-read chain; default 1024 (prompt-GEMM prefill); "
                         "0 = per-token prefill")
    args = ap.parse_args(argv)
    if args.kv_offload and args.kv_streaming is not None:
        ap.error("--kv-offload and --kv-streaming are mutually exclusive "
                 "(--kv-offload is the alias for --kv-streaming on)")
    serve(args.gguf, args.port, args.init_mode, args.backend, args.fast, args.lowvram,
          args.max_ctx, args.ple_gguf, args.spec, mmvq=args.mmvq,
          mmvq_shared=args.mmvq_shared,
          expert_mmvq=args.expert_mmvq, prefill_chunk=args.prefill_chunk,
          kv_fmt=args.kv_fmt, dsh_compat=args.dsh_compat, idx_top_k=args.idx_top_k,
          kv_offload=args.kv_offload, kv_resident=args.kv_resident,
          kv_streaming=args.kv_streaming)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
