r"""账号归属的批量任务队列（内核，无 UI 依赖）。

公开契约
--------
``BatchQueueError(Exception)``
    用户可读的中文异常；``.code`` 取 ``account_required`` / ``invalid`` /
    ``busy`` / ``storage`` / ``internal``。

``BatchQueue(account, data_dir=None, endpoint=None, timeout=900.0)``
    ``account`` 是 duck-typed 对象：只调用 ``.status(refresh=False) -> dict``，
    读取 ``connected`` 与 ``user.id`` / ``user.username``，从不读取任何密钥字段。
    ``data_dir`` 默认取环境变量 ``SCOREH_BATCH_DIR``，否则
    ``%LOCALAPPDATA%\\ScoreH\\batch``（没有 ``LOCALAPPDATA`` 时 ``~/.scoreh/batch``）。
    ``endpoint`` 只接受本机回环地址（如 ``http://127.0.0.1:8765``），注入后优先于
    ``port``；未注入时由 ``start(..., port=...)`` 拼 ``http://127.0.0.1:{port}``，
    省略端口时默认 8765。``timeout`` 是单个 HTTP 请求的超时秒数。

    ``status()`` / ``start(items, options=None, port=None)`` / ``cancel()`` 见各方法。
    另有 ``wait_idle(timeout=30.0) -> bool`` 仅作测试/集成便利，不属于 bridge 契约。

数据布局
--------
``<data_dir>/<user_id>/history.json``
    最近任务（最多 50 条；活跃的 queued/running 始终保留），只含公开任务字段与
    ``prompt_preview``（前 80 个字符），不落完整 prompt、密钥或 Authorization。
    每次状态变化后 UTF-8 无 BOM 写临时文件再 ``os.replace`` 原子替换，临时文件
    无论成败都清理。
``<data_dir>/<user_id>/outputs/<timestamp>_<序号>_<安全文件名>.md``
    成功任务的 Markdown 回答；UTF-8 无 BOM，独占创建（``open(..., "x")``），
    撞名时追加 ``_2`` / ``_3``，绝不覆盖既有文件。

行为约定
--------
* 后台 worker 为单 daemon 线程，严格串行，一次只发一个 HTTP 请求。
* ``status()`` 永不抛异常、不泄露账号数据：未登录时返回固定的
  ``requires_account`` 形状；登录后只显示该 ``user.id`` 目录下的历史。
* 任务按提交先后排列（旧 → 新），与执行顺序一致；``current`` 是当前运行任务 id。
* 失败（HTTP 错误 / 非 JSON / 空正文 / 写文件失败）记为可读 ``error`` 并继续下一项。
* ``cancel()`` 只置取消标志：当前进行中的请求允许完成并按实际结果落 done/error；
    之后把当时仍在排队的任务标 ``cancelled``。取消期间/取消后可直接再次 ``start``，
    新追加的任务保留排队并在当前请求结束后继续执行。
* 账号切换或退出登录后，worker 在下一个任务前停止：当前请求照常完成，剩余 queued
  任务标 ``cancelled`` 并说明“账号已切换”或“登录状态已失效”。
* 进程遗留的 queued/running 任务在下次加载该账号历史时标为 ``error``
  （“上次退出时中断”），不会永远显示运行中。

显式 UTF-8 读写、无第三方依赖、无遥测、无打印/日志。
"""
from __future__ import annotations

import http.client
import ipaddress
import json
import math
import os
import re
import socket
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from datetime import datetime
from pathlib import Path

__all__ = ["BatchQueue", "BatchQueueError"]

_EFFORTS = ("off", "low", "high", "xhigh")
_ACTIVE_STATES = ("queued", "running")
_TERMINAL_STATES = ("done", "error", "cancelled")
_ALL_STATES = _ACTIVE_STATES + _TERMINAL_STATES
_JOB_FIELDS = (
    "id", "name", "state", "prompt_preview", "error", "created_at",
    "started_at", "finished_at", "duration_s", "tokens", "tok_s", "output_path",
)

_MAX_ITEMS = 20
_MAX_NAME_CHARS = 80
_MAX_PROMPT_CHARS = 200_000
_PREVIEW_CHARS = 80
_HISTORY_LIMIT = 50
_SLUG_MAX_CHARS = 60
_DEFAULT_PORT = 8765
_DEFAULT_EFFORT = "low"
_DEFAULT_MAX_TOKENS = 1024
_DEFAULT_TEMPERATURE = 0.0
_DEFAULT_REPETITION_PENALTY = 1.05

_BAD_FILENAME_RE = re.compile(r'[<>:"/\\|?*\x00-\x1f\x7f]')
_MULTI_UNDERSCORE_RE = re.compile(r"_+")
_INT_RE = re.compile(r"[+-]?\d+")
_NUMBER_RE = re.compile(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?")
# 错误文本脱敏：先吃掉 Authorization 行剩余部分，再处理 Bearer 与 key=value 形态。
_AUTH_RE = re.compile(r"(?i)(?:proxy-)?authorization\b[\"']?\s*[:=]\s*.*$")
_BEARER_RE = re.compile(r"(?i)\bbearer\s+[A-Za-z0-9._~+/=-]+")
_SECRET_RE = re.compile(
    r"(?i)\b(authorization|proxy-authorization|api[_-]?key|cor[\s_-]*key|password|"
    r"passwd|secret|(?:access|refresh)[_-]?token|token)\b[\"']?\s*[:=]\s*"
    r"(\"[^\"]*\"|'[^']*'|\S+)"
)


class BatchQueueError(Exception):
    """用户可读的批量队列错误；``.code`` 便于 bridge 区分账号门槛等类别。"""

    def __init__(self, message: str, code: str = "invalid"):
        super().__init__(message)
        self.code = code


# ---------------------------------------------------------------------------
# 纯函数辅助
# ---------------------------------------------------------------------------


def _now_iso() -> str:
    """本地时区的 ISO 时间（带偏移，秒精度），started_at/finished_at/created_at 统一。"""
    return datetime.now().astimezone().isoformat(timespec="seconds")


def _zero_counts() -> dict:
    return {"total": 0, "queued": 0, "running": 0, "done": 0, "error": 0, "cancelled": 0}


def _counts(jobs: list) -> dict:
    counts = _zero_counts()
    counts["total"] = len(jobs)
    for job in jobs:
        state = job.get("state")
        if state in counts and state != "total":
            counts[state] += 1
    return counts


def _utf8_safe(text: str) -> str:
    """把孤立的代理项替换为 ?，保证错误/账号备注等字符串总能以 UTF-8 落盘。"""
    return text.encode("utf-8", "replace").decode("utf-8")


def _clean_text(text: object, limit: int = 300) -> str:
    """压成单行、脱敏常见凭据形态、限长；仅用于错误/响应摘要。"""
    value = _utf8_safe(" ".join(str(text).split()))
    value = _AUTH_RE.sub("Authorization=***", value)
    value = _BEARER_RE.sub("Bearer ***", value)
    value = _SECRET_RE.sub(lambda match: match.group(1) + "=***", value)
    if len(value) > limit:
        value = value[:limit] + "…"
    return value


def _clean_error(exc: object, limit: int = 300) -> str:
    text = str(exc).strip() or type(exc).__name__
    return _clean_text(text, limit)


def _public_job(job: dict) -> dict:
    """只暴露契约字段的浅拷贝，避免调用方改到内部状态。"""
    return {key: job.get(key) for key in _JOB_FIELDS}


def _history_window(jobs: list) -> list:
    """保留最近 50 条；活跃的 queued/running 一律保留，绝不把待办任务裁掉。"""
    kept: list = []
    for job in reversed(jobs):
        if job.get("state") in _ACTIVE_STATES or len(kept) < _HISTORY_LIMIT:
            kept.append(job)
    kept.reverse()
    return kept


def _slug(name: str) -> str:
    """文件名安全片段：去 Windows 保留字符/控制字符、首尾点空格、限长、防路径穿越。"""
    value = _BAD_FILENAME_RE.sub("_", name)
    value = _MULTI_UNDERSCORE_RE.sub("_", value)
    value = value.strip(" ._")
    value = value[:_SLUG_MAX_CHARS].strip(" ._")
    return value or "task"


def _coerce_int(label: str, value: object, low: int, high: int) -> int:
    """接受整数、整值浮点与十进制数字字符串；拒绝 bool/小数/非数字。"""
    message = f"{label} 必须为 {low}..{high} 的整数"
    if isinstance(value, bool):
        raise BatchQueueError(message, "invalid")
    if isinstance(value, int):
        number = value
    elif isinstance(value, float):
        if not math.isfinite(value) or not value.is_integer():
            raise BatchQueueError(message, "invalid")
        number = int(value)
    elif isinstance(value, str) and _INT_RE.fullmatch(value.strip()):
        number = int(value.strip())
    else:
        raise BatchQueueError(message, "invalid")
    if not (low <= number <= high):
        raise BatchQueueError(message, "invalid")
    return number


def _coerce_float(label: str, value: object, low: float, high: float) -> float:
    message = f"{label} 必须为 {low:g}..{high:g} 的数字"
    if isinstance(value, bool):
        raise BatchQueueError(message, "invalid")
    if isinstance(value, (int, float)):
        number = float(value)
    elif isinstance(value, str) and _NUMBER_RE.fullmatch(value.strip()):
        number = float(value.strip())
    else:
        raise BatchQueueError(message, "invalid")
    if not math.isfinite(number) or number < low or number > high:
        raise BatchQueueError(message, "invalid")
    return number


def _coerce_timeout(value: object) -> float:
    message = "timeout 必须为大于 0 的数字（秒）"
    if isinstance(value, bool):
        raise BatchQueueError(message, "invalid")
    if isinstance(value, (int, float)):
        number = float(value)
    elif isinstance(value, str) and _NUMBER_RE.fullmatch(value.strip()):
        number = float(value.strip())
    else:
        raise BatchQueueError(message, "invalid")
    if not math.isfinite(number) or number <= 0:
        raise BatchQueueError(message, "invalid")
    return number


def _valid_user_id(value: object) -> int | None:
    """有效 user.id：正整数（允许整值数字或数字字符串）；bool/0/负数/乱码无效。"""
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        number = value
    elif isinstance(value, float) and math.isfinite(value) and value.is_integer():
        number = int(value)
    elif isinstance(value, str) and _INT_RE.fullmatch(value.strip()):
        number = int(value.strip())
    else:
        return None
    return number if number > 0 else None


def _resolve_data_dir(data_dir: object) -> Path:
    if data_dir is None:
        env_value = os.environ.get("SCOREH_BATCH_DIR", "").strip()
        if env_value:
            raw = env_value
        else:
            local = os.environ.get("LOCALAPPDATA", "").strip()
            if local:
                raw = os.path.join(local, "ScoreH", "batch")
            else:
                raw = os.path.join(os.path.expanduser("~"), ".scoreh", "batch")
    elif isinstance(data_dir, (str, os.PathLike)):
        raw = os.fspath(data_dir)
        if not isinstance(raw, str):
            raise BatchQueueError("data_dir 必须为文本路径", "invalid")
        if not raw.strip():
            raise BatchQueueError("data_dir 不能为空", "invalid")
    else:
        raise BatchQueueError("data_dir 必须为路径字符串", "invalid")
    try:
        return Path(raw).expanduser().resolve()
    except (OSError, RuntimeError) as exc:
        raise BatchQueueError(f"data_dir 无效：{_clean_error(exc)}", "invalid") from exc


def _validate_endpoint(endpoint: object) -> str:
    if not isinstance(endpoint, str):
        raise BatchQueueError("endpoint 必须为字符串，如 http://127.0.0.1:8765", "invalid")
    text = endpoint.strip()
    if not text or any(char.isspace() for char in text):
        raise BatchQueueError("endpoint 不能为空且不能包含空白字符", "invalid")
    try:
        parts = urllib.parse.urlsplit(text)
        port = parts.port
    except ValueError as exc:
        raise BatchQueueError(f"endpoint 无效：{_clean_error(exc)}", "invalid") from exc
    if parts.scheme.lower() not in ("http", "https") or not parts.hostname:
        raise BatchQueueError("endpoint 无效：需要 http(s)://主机[:端口] 形式", "invalid")
    if parts.username is not None or parts.password is not None:
        raise BatchQueueError("endpoint 不能包含账号或密码", "invalid")
    if parts.query or parts.fragment or "?" in text or "#" in text:
        raise BatchQueueError("endpoint 不能包含查询串或锚点", "invalid")
    if port is not None and not (1 <= port <= 65535):
        raise BatchQueueError("endpoint 的端口必须为 1..65535", "invalid")
    host = parts.hostname.lower()
    loopback = host == "localhost"
    if not loopback:
        try:
            loopback = ipaddress.ip_address(host).is_loopback
        except ValueError:
            loopback = False
    if not loopback:
        raise BatchQueueError("endpoint 只允许本机回环地址（如 http://127.0.0.1:8765）", "invalid")
    return text.rstrip("/")


def _validate_items(items: object) -> list:
    """校验全部 items（1..20）后才返回 [(name, prompt)]；非法项明确报错，不静默丢。"""
    if not isinstance(items, (list, tuple)):
        raise BatchQueueError("items 必须为任务列表（1..20 个 {name, prompt} 对象）", "invalid")
    if not 1 <= len(items) <= _MAX_ITEMS:
        raise BatchQueueError(
            f"任务数量必须为 1..{_MAX_ITEMS} 个（当前 {len(items)} 个）", "invalid"
        )
    cleaned: list = []
    for index, item in enumerate(items, 1):
        label = f"第 {index} 个任务"
        if not isinstance(item, dict):
            raise BatchQueueError(f"{label}必须是包含 name 与 prompt 的对象", "invalid")
        unknown = sorted(str(key) for key in item if key not in ("name", "prompt"))
        if unknown:
            raise BatchQueueError(f"{label}包含未知字段：{'、'.join(unknown)}", "invalid")
        if "name" not in item:
            raise BatchQueueError(f"{label}缺少 name", "invalid")
        if "prompt" not in item:
            raise BatchQueueError(f"{label}缺少 prompt", "invalid")
        name = item["name"]
        prompt = item["prompt"]
        if not isinstance(name, str):
            raise BatchQueueError(f"{label}的 name 必须为字符串", "invalid")
        if not name.strip():
            raise BatchQueueError(f"{label}的 name 不能为空", "invalid")
        if len(name) > _MAX_NAME_CHARS:
            raise BatchQueueError(
                f"{label}的 name 不能超过 {_MAX_NAME_CHARS} 个字符（当前 {len(name)} 个）", "invalid"
            )
        try:
            name.encode("utf-8")
        except UnicodeEncodeError as exc:
            raise BatchQueueError(f"{label}的 name 包含无法以 UTF-8 保存的字符", "invalid") from exc
        if not isinstance(prompt, str):
            raise BatchQueueError(f"{label}的 prompt 必须为字符串", "invalid")
        if not prompt.strip():
            raise BatchQueueError(f"{label}的 prompt 不能为空", "invalid")
        if len(prompt) > _MAX_PROMPT_CHARS:
            raise BatchQueueError(
                f"{label}的 prompt 不能超过 {_MAX_PROMPT_CHARS} 个字符（当前 {len(prompt)} 个）",
                "invalid",
            )
        try:
            prompt.encode("utf-8")
        except UnicodeEncodeError as exc:
            raise BatchQueueError(
                f"{label}的 prompt 包含无法以 UTF-8 编码的字符", "invalid"
            ) from exc
        cleaned.append((name, prompt))
    return cleaned


def _validate_options(options: object) -> dict:
    """校验队列选项；keys 严格限定四项，None 值按默认值处理，数字接受十进制字符串。"""
    defaults = {
        "effort": _DEFAULT_EFFORT,
        "max_tokens": _DEFAULT_MAX_TOKENS,
        "temperature": _DEFAULT_TEMPERATURE,
        "repetition_penalty": _DEFAULT_REPETITION_PENALTY,
    }
    if options is None:
        return defaults
    if not isinstance(options, dict):
        raise BatchQueueError("options 必须为对象", "invalid")
    unknown = sorted(str(key) for key in options if key not in defaults)
    if unknown:
        raise BatchQueueError(f"options 包含未知字段：{'、'.join(unknown)}", "invalid")

    effort = options.get("effort", defaults["effort"])
    if effort is None:
        effort = defaults["effort"]
    if not isinstance(effort, str):
        raise BatchQueueError("effort 必须为 off/low/high/xhigh 之一", "invalid")
    effort = effort.strip().lower()
    if effort not in _EFFORTS:
        raise BatchQueueError("effort 必须为 off/low/high/xhigh 之一", "invalid")

    max_tokens = options.get("max_tokens", defaults["max_tokens"])
    if max_tokens is None:
        max_tokens = defaults["max_tokens"]
    max_tokens = _coerce_int("max_tokens", max_tokens, 1, 8192)

    temperature = options.get("temperature", defaults["temperature"])
    if temperature is None:
        temperature = defaults["temperature"]
    temperature = _coerce_float("temperature", temperature, 0.0, 2.0)

    repetition_penalty = options.get(
        "repetition_penalty", defaults["repetition_penalty"]
    )
    if repetition_penalty is None:
        repetition_penalty = defaults["repetition_penalty"]
    repetition_penalty = _coerce_float(
        "repetition_penalty", repetition_penalty, 0.5, 2.0
    )
    return {
        "effort": effort,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "repetition_penalty": repetition_penalty,
    }


def _resolve_tok_s(result: dict, duration_s: float) -> float:
    """优先用响应顶层 tok_s；缺失时用 completion_tokens / 耗时的保守回退。"""
    tok_s = result.get("tok_s")
    if tok_s is not None:
        return float(tok_s)
    tokens = int(result.get("tokens") or 0)
    if tokens > 0 and duration_s > 0:
        return round(tokens / duration_s, 2)
    return 0.0


def _normalize_history(data: object) -> list:
    """把 history.json 解析为公开任务字典；形状不对抛 BatchQueueError（不静默丢数据）。"""
    if isinstance(data, dict):
        raw_jobs = data.get("jobs")
        if not isinstance(raw_jobs, list):
            raise BatchQueueError("历史记录格式无效：缺少 jobs 列表", "storage")
    elif isinstance(data, list):
        raw_jobs = data
    else:
        raise BatchQueueError("历史记录格式无效：顶层应为对象或列表", "storage")

    jobs: list = []
    for index, raw in enumerate(raw_jobs, 1):
        if not isinstance(raw, dict):
            raise BatchQueueError(f"历史记录格式无效：第 {index} 条不是对象", "storage")
        state = raw.get("state")
        if state not in _ALL_STATES:
            raise BatchQueueError(f"历史记录格式无效：第 {index} 条 state 无效", "storage")
        job_id = raw.get("id")
        if not isinstance(job_id, str) or not job_id:
            raise BatchQueueError(f"历史记录格式无效：第 {index} 条缺少 id", "storage")
        name = raw.get("name")
        if not isinstance(name, str):
            raise BatchQueueError(f"历史记录格式无效：第 {index} 条缺少 name", "storage")
        preview = raw.get("prompt_preview")
        preview = preview[:_PREVIEW_CHARS] if isinstance(preview, str) else ""
        error = raw.get("error") if isinstance(raw.get("error"), str) else ""
        created_at = raw.get("created_at") if isinstance(raw.get("created_at"), str) else ""
        started_at = raw.get("started_at") if isinstance(raw.get("started_at"), str) else None
        finished_at = raw.get("finished_at") if isinstance(raw.get("finished_at"), str) else None
        duration_raw = raw.get("duration_s")
        duration_s = None
        if (
            isinstance(duration_raw, (int, float))
            and not isinstance(duration_raw, bool)
            and math.isfinite(duration_raw)
            and duration_raw >= 0
        ):
            duration_s = float(duration_raw)
        tokens_raw = raw.get("tokens")
        tokens = (
            tokens_raw
            if isinstance(tokens_raw, int) and not isinstance(tokens_raw, bool) and tokens_raw >= 0
            else 0
        )
        tok_s_raw = raw.get("tok_s")
        tok_s = (
            float(tok_s_raw)
            if isinstance(tok_s_raw, (int, float))
            and not isinstance(tok_s_raw, bool)
            and math.isfinite(tok_s_raw)
            and tok_s_raw >= 0
            else 0.0
        )
        output_path = raw.get("output_path") if isinstance(raw.get("output_path"), str) else ""
        jobs.append(
            {
                "id": job_id,
                "name": name,
                "state": state,
                "prompt_preview": preview,
                "error": error,
                "created_at": created_at,
                "started_at": started_at,
                "finished_at": finished_at,
                "duration_s": duration_s,
                "tokens": tokens,
                "tok_s": tok_s,
                "output_path": output_path,
            }
        )
    return jobs


def _not_logged_in(error: str = "请先登录 GX 账号", ok: bool = True) -> dict:
    return {
        "ok": ok,
        "requires_account": True,
        "user_id": 0,
        "username": "",
        "running": False,
        "cancelling": False,
        "current": None,
        "jobs": [],
        "counts": _zero_counts(),
        "output_dir": "",
        "error": error,
    }


class _Run:
    """一次活跃队列（一个 worker 线程）的内部状态；全部在 BatchQueue._lock 下读写。"""

    __slots__ = (
        "owner_id", "owner_name", "endpoint", "jobs", "current",
        "cancel_requested", "cancel_generation", "next_gen", "next_seq",
    )

    def __init__(self, owner_id: int, owner_name: str, jobs: list, endpoint: str, next_seq: int):
        self.owner_id = owner_id
        self.owner_name = owner_name
        self.endpoint = endpoint
        self.jobs = jobs
        self.current = None
        self.cancel_requested = False
        self.cancel_generation = 0
        self.next_gen = 1
        self.next_seq = next_seq


class BatchQueue:
    """账号归属的批量任务队列；构造后即可调用 status/start/cancel。"""

    def __init__(self, account, data_dir=None, endpoint=None, timeout=900.0):
        if account is not None and not callable(getattr(account, "status", None)):
            raise BatchQueueError("account 必须提供 status(refresh=False) 方法", "invalid")
        self._account = account
        self._data_dir = _resolve_data_dir(data_dir)
        self._endpoint = _validate_endpoint(endpoint) if endpoint is not None else None
        self._timeout = _coerce_timeout(timeout)
        self._lock = threading.RLock()
        self._cond = threading.Condition(self._lock)
        self._run: _Run | None = None
        self._storage_errors: dict[int, str] = {}

    # -- 公开 API -----------------------------------------------------------

    def status(self) -> dict:
        """当前账号的队列/历史快照；永不抛异常，未登录不展示任何账号数据。"""
        try:
            return self._status_impl()
        except Exception as exc:  # noqa: BLE001 — 公开 status 永不抛
            return _not_logged_in(f"读取批量队列状态失败：{_clean_error(exc)}", ok=False)

    def start(self, items, options=None, port=None) -> dict:
        """校验并追加任务；无活跃队列时启动后台 worker。校验全部通过才入队。"""
        account = self._account_snapshot()
        if account is None:
            raise BatchQueueError("请先登录 GX 账号", "account_required")
        user_id, username = account
        cleaned_items = _validate_items(items)
        cleaned_options = _validate_options(options)
        port_number = (
            _coerce_int("port", port, 1, 65535) if port is not None else None
        )

        with self._lock:
            run = self._run
            if run is not None:
                if run.owner_id != user_id:
                    raise BatchQueueError(
                        "另一个账号的队列仍在运行，请等待其结束或先取消后再试", "busy"
                    )
                endpoint = self._endpoint_for(port_number, run)
                old_seq, old_gen = run.next_seq, run.next_gen
                new_jobs = self._build_jobs(run, cleaned_items, cleaned_options, endpoint)
                merged = _history_window(run.jobs + new_jobs)
                try:
                    self._persist_locked(user_id, merged)
                except Exception as exc:  # noqa: BLE001 — 落盘失败要可读，不半入队
                    run.next_seq, run.next_gen = old_seq, old_gen
                    raise BatchQueueError(
                        f"保存历史记录失败：{_clean_error(exc)}", "storage"
                    ) from exc
                run.jobs = merged
                self._storage_errors.pop(user_id, None)
                return {"ok": True, **self.status()}

            endpoint = self._endpoint_for(port_number, None)
            prior = self._load_history_locked(user_id)  # 遗留 queued/running 已标中断
            run = _Run(
                user_id, username, list(prior), endpoint, next_seq=len(prior) + 1
            )
            new_jobs = self._build_jobs(run, cleaned_items, cleaned_options, endpoint)
            run.jobs = _history_window(run.jobs + new_jobs)
            try:
                # 只保证用户目录（history.json）可写；outputs/ 在真正写文件时创建，
                # 这样输出目录异常会落到具体任务的 error（而不是让整个 start 失败）。
                self._persist_locked(user_id, run.jobs)
            except Exception as exc:  # noqa: BLE001 — 可读异常 + 不留下半入队状态
                raise BatchQueueError(
                    f"保存历史记录失败：{_clean_error(exc)}", "storage"
                ) from exc
            self._storage_errors.pop(user_id, None)
            self._run = run
            thread = threading.Thread(
                target=self._worker_loop,
                args=(run,),
                name="scoreh-batch-queue",
                daemon=True,
            )
            try:
                thread.start()
            except Exception as exc:  # noqa: BLE001
                self._run = None
                raise BatchQueueError(
                    f"启动后台队列线程失败：{_clean_error(exc)}", "internal"
                ) from exc
            return {"ok": True, **self.status()}

    def cancel(self) -> dict:
        """置取消标志：当前请求完成后停止并取消当时排队的任务；空闲时安全。"""
        with self._lock:
            run = self._run
            if run is not None:
                run.cancel_requested = True
                # 只取消“此刻已在排队”的任务；取消后新追加的任务（更大 _gen）保留。
                run.cancel_generation = run.next_gen - 1
            return {"ok": True, **self.status()}

    def wait_idle(self, timeout=30.0) -> bool:
        """等待队列完全停止（测试/集成便利，不属于 bridge 契约）；超时返回 False。"""
        with self._cond:
            deadline = None if timeout is None else time.monotonic() + float(timeout)
            while self._run is not None:
                if deadline is None:
                    self._cond.wait()
                    continue
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return False
                self._cond.wait(remaining)
            return True

    # -- 内部：账号与路径 ---------------------------------------------------

    def _account_snapshot(self) -> tuple[int, str] | None:
        """只读账号公开状态；未登录/状态形状无效/异常都视为未登录，绝不触碰密钥。"""
        account = self._account
        if account is None:
            return None
        try:
            data = account.status(refresh=False)
        except Exception:  # noqa: BLE001 — status 永不抛，按未登录处理
            return None
        if not isinstance(data, dict):
            return None
        connected = data.get("connected")
        if connected is not True and connected != 1:
            return None
        user = data.get("user")
        if not isinstance(user, dict):
            return None
        user_id = _valid_user_id(user.get("id"))
        if user_id is None:
            return None
        username = user.get("username")
        if username is None:
            username = ""
        elif not isinstance(username, str):
            username = str(username)
        return user_id, _utf8_safe(username)

    def _user_dir(self, user_id: int) -> Path:
        return self._data_dir / str(user_id)

    def _outputs_dir(self, user_id: int) -> Path:
        return self._user_dir(user_id) / "outputs"

    def _endpoint_for(self, port_number: int | None, run: _Run | None) -> str:
        if self._endpoint is not None:
            return self._endpoint
        if port_number is not None:
            return f"http://127.0.0.1:{port_number}"
        if run is not None:
            return run.endpoint
        return f"http://127.0.0.1:{_DEFAULT_PORT}"

    # -- 内部：历史持久化 ---------------------------------------------------

    def _load_history_locked(self, user_id: int) -> list:
        """读取该账号历史；遗留 queued/running 标 error 并落盘。失败抛 BatchQueueError。"""
        path = self._user_dir(user_id) / "history.json"
        try:
            raw = path.read_bytes()
        except FileNotFoundError:
            return []
        except OSError as exc:
            raise BatchQueueError(
                f"读取历史记录失败：{_clean_error(exc)}", "storage"
            ) from exc
        try:
            data = json.loads(raw.decode("utf-8-sig"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise BatchQueueError(
                f"读取历史记录失败：{_clean_error(exc)}", "storage"
            ) from exc
        jobs = _normalize_history(data)
        trimmed = _history_window(jobs)
        changed = len(trimmed) != len(jobs)
        jobs = trimmed
        now = _now_iso()
        # 本实例若写过盘失败，磁盘上的 queued/running 是旧状态：把真正原因留作任务 error，
        # 而不是笼统的“上次退出时中断”；下次成功 start 会清掉该账号的存储错误。
        interrupted_message = self._storage_errors.get(user_id) or "上次退出时中断"
        for job in jobs:
            if job["state"] not in _ACTIVE_STATES:
                continue
            if job["state"] == "running" and job["started_at"]:
                try:
                    started = datetime.fromisoformat(job["started_at"])
                    reference = (
                        datetime.now(started.tzinfo) if started.tzinfo else datetime.now()
                    )
                    job["duration_s"] = round(
                        max(0.0, (reference - started).total_seconds()), 3
                    )
                except (TypeError, ValueError):
                    job["duration_s"] = None
            job["state"] = "error"
            job["error"] = interrupted_message
            job["finished_at"] = now
            job["tokens"] = 0
            job["tok_s"] = 0.0
            job["output_path"] = ""
            changed = True

        windowed = _history_window(jobs)
        if len(windowed) != len(jobs):
            changed = True
            jobs = windowed
        if changed:
            try:
                self._persist_locked(user_id, jobs)
            except Exception as exc:  # noqa: BLE001 — 读到了但修不回去，也要可读
                raise BatchQueueError(
                    f"保存历史记录失败：{_clean_error(exc)}", "storage"
                ) from exc
        return jobs

    def _persist_locked(self, user_id: int, jobs: list) -> None:
        """原子写 history.json：UTF-8 无 BOM、同目录 tmp、fsync、os.replace、清理 tmp。"""
        window = _history_window(jobs)
        payload = {
            "version": 1,
            "user_id": user_id,
            "updated_at": _now_iso(),
            "jobs": [_public_job(job) for job in window],
        }
        text = json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
        user_dir = self._user_dir(user_id)
        user_dir.mkdir(parents=True, exist_ok=True)
        history_path = user_dir / "history.json"
        tmp_path = user_dir / f"history.json.{os.getpid()}.{threading.get_ident()}.tmp"
        try:
            with open(tmp_path, "w", encoding="utf-8", newline="\n") as stream:
                stream.write(text)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(tmp_path, history_path)
        finally:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass

    # -- 内部：建任务 / 写输出 / HTTP ---------------------------------------

    def _build_jobs(
        self,
        run: _Run,
        items: list,
        options: dict,
        endpoint: str,
    ) -> list:
        """为已校验 items 建内部任务字典（完整 prompt 只在这里进内存，绝不进历史）。"""
        jobs: list = []
        for name, prompt in items:
            seq = run.next_seq
            gen = run.next_gen
            run.next_seq += 1
            run.next_gen += 1
            job_id = (
                f"{datetime.now().strftime('%Y%m%d-%H%M%S')}-{seq:03d}-{uuid.uuid4().hex[:8]}"
            )
            jobs.append(
                {
                    "id": job_id,
                    "name": name,
                    "state": "queued",
                    "prompt_preview": prompt[:_PREVIEW_CHARS],
                    "error": "",
                    "created_at": _now_iso(),
                    "started_at": None,
                    "finished_at": None,
                    "duration_s": None,
                    "tokens": 0,
                    "tok_s": 0.0,
                    "output_path": "",
                    "_prompt": prompt,
                    "_effort": options["effort"],
                    "_max_tokens": options["max_tokens"],
                    "_temperature": options["temperature"],
                    "_repetition_penalty": options["repetition_penalty"],
                    "_endpoint": endpoint,
                    "_seq": seq,
                    "_gen": gen,
                }
            )
        return jobs

    def _write_output(
        self,
        run: _Run,
        job: dict,
        result: dict,
        finished_at: str,
        duration_s: float,
        tok_s: float,
    ) -> str:
        """独占创建 Markdown 输出文件；UTF-8 无 BOM；失败抛异常由 worker 记任务 error。"""
        name = job["name"]
        username = run.owner_name
        tokens = int(result["tokens"])
        lines = [
            f"# {name}",
            "",
            f"- 任务名：{name}",
            f"- 账号：{username}（ID {run.owner_id}）",
            f"- 开始时间：{job['started_at'] or ''}",
            f"- 完成时间：{finished_at}",
            f"- 档位：{job['_effort']}；max_tokens：{job['_max_tokens']}",
            f"- 耗时：{duration_s:.2f} 秒；tokens：{tokens}；tok/s：{tok_s:.2f}",
            "",
            "## 回答",
            "",
            result["content"],
        ]
        reasoning = result.get("reasoning") or ""
        if reasoning.strip():
            lines.extend(
                [
                    "",
                    "<details>",
                    "<summary>思考过程</summary>",
                    "",
                    "## 思考过程",
                    "",
                    reasoning,
                    "",
                    "</details>",
                ]
            )
        text = "\n".join(lines).rstrip("\n") + "\n"

        outputs_dir = self._outputs_dir(run.owner_id)
        outputs_dir.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        base = f"{timestamp}_{int(job.get('_seq') or 0):03d}_{_slug(name)}"
        for attempt in range(1, 1000):
            filename = base + ("" if attempt == 1 else f"_{attempt}") + ".md"
            path = outputs_dir / filename
            try:
                with open(path, "x", encoding="utf-8", newline="\n") as stream:
                    stream.write(text)
                    stream.flush()
                    os.fsync(stream.fileno())
                return str(path)
            except FileExistsError:
                continue
            except Exception:
                try:
                    path.unlink(missing_ok=True)
                except OSError:
                    pass
                raise
        raise OSError("输出文件名冲突过多，无法生成唯一文件名")

    def _request(self, job: dict) -> dict:
        """发一次非流式 /v1/chat/completions；所有失败都变成可读 error，不抛给 worker。"""
        endpoint = job["_endpoint"]
        payload = {
            "messages": [{"role": "user", "content": job["_prompt"]}],
            "max_tokens": job["_max_tokens"],
            "temperature": job["_temperature"],
            "repetition_penalty": job["_repetition_penalty"],
            "reasoning_effort": job["_effort"],
            "stream": False,
        }
        try:
            body = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        except (TypeError, ValueError, UnicodeEncodeError) as exc:
            return {"ok": False, "error": f"构造请求失败：{_clean_error(exc)}"}
        request = urllib.request.Request(
            endpoint + "/v1/chat/completions",
            data=body,
            method="POST",
            headers={
                "Content-Type": "application/json; charset=utf-8",
                "Accept": "application/json",
            },
        )
        try:
            with urllib.request.urlopen(request, timeout=self._timeout) as response:
                raw = response.read()
        except urllib.error.HTTPError as exc:
            detail = ""
            try:
                detail = exc.read().decode("utf-8", errors="replace")
            except Exception:  # noqa: BLE001 — 读错误正文失败不影响错误可读性
                detail = ""
            finally:
                try:
                    exc.close()
                except Exception:  # noqa: BLE001
                    pass
            message = f"本机服务返回 HTTP {exc.code}"
            snippet = _clean_text(detail, 200)
            if snippet:
                message += f"：{snippet}"
            return {"ok": False, "error": message}
        except (TimeoutError, socket.timeout):
            return {"ok": False, "error": f"请求本机服务超时（{self._timeout:g} 秒）"}
        except urllib.error.URLError as exc:
            reason = exc.reason
            if isinstance(reason, (TimeoutError, socket.timeout)):
                return {"ok": False, "error": f"请求本机服务超时（{self._timeout:g} 秒）"}
            return {
                "ok": False,
                "error": f"无法连接本机服务（{endpoint}）：{_clean_error(reason)}",
            }
        except (http.client.HTTPException, OSError) as exc:
            return {"ok": False, "error": f"请求本机服务失败：{_clean_error(exc)}"}

        try:
            text = raw.decode("utf-8-sig")
        except UnicodeDecodeError as exc:
            return {
                "ok": False,
                "error": f"本机服务响应不是有效的 UTF-8 文本：{_clean_error(exc)}",
            }
        try:
            data = json.loads(text)
        except json.JSONDecodeError as exc:
            message = f"本机服务响应不是有效的 JSON：{_clean_error(exc)}"
            snippet = _clean_text(text, 120)
            if snippet:
                message += f"（{snippet}）"
            return {"ok": False, "error": message}
        return self._parse_response(data)

    @staticmethod
    def _parse_response(data: object) -> dict:
        """解析 OpenAI 形响应；空正文绝不是成功。"""
        def fail(message: str) -> dict:
            return {"ok": False, "error": message}

        if not isinstance(data, dict):
            return fail("本机服务响应 JSON 顶层不是对象")
        choices = data.get("choices")
        if not isinstance(choices, list) or not choices:
            return fail("本机服务响应缺少 choices")
        first = choices[0]
        if not isinstance(first, dict):
            return fail("本机服务响应 choices[0] 不是对象")
        message = first.get("message")
        if not isinstance(message, dict):
            return fail("本机服务响应缺少 message 对象")
        content = message.get("content")
        if content is not None and not isinstance(content, str):
            return fail("本机服务响应 content 不是字符串")
        reasoning = message.get("reasoning_content")
        if reasoning is not None and not isinstance(reasoning, str):
            return fail("本机服务响应 reasoning_content 不是字符串")
        if content is None or not content.strip():
            if reasoning is not None and reasoning.strip():
                return fail("模型只返回了思考内容，正文为空")
            return fail("模型返回了空正文（没有回答内容）")

        tokens = 0
        usage = data.get("usage")
        if isinstance(usage, dict):
            completion = usage.get("completion_tokens")
            if (
                isinstance(completion, int)
                and not isinstance(completion, bool)
                and completion >= 0
            ):
                tokens = completion
        tok_s = None
        raw_tok_s = data.get("tok_s")
        if (
            isinstance(raw_tok_s, (int, float))
            and not isinstance(raw_tok_s, bool)
            and math.isfinite(raw_tok_s)
            and raw_tok_s >= 0
        ):
            tok_s = float(raw_tok_s)
        return {
            "ok": True,
            "content": content,
            "reasoning": reasoning or "",
            "tokens": tokens,
            "tok_s": tok_s,
        }

    # -- 内部：队列状态机（全部 _locked 方法要求已持有 self._lock）-------------

    def _status_impl(self) -> dict:
        account = self._account_snapshot()
        if account is None:
            return _not_logged_in()
        user_id, username = account
        with self._lock:
            run = self._run
            history_error = ""
            current = None
            if run is not None and run.owner_id == user_id:
                jobs = run.jobs
                current = run.current
            else:
                try:
                    jobs = self._load_history_locked(user_id)
                except BatchQueueError as exc:
                    jobs = []
                    history_error = str(exc)
            running = run is not None
            cancelling = bool(run.cancel_requested) if run is not None else False
            error = "；".join(
                part
                for part in (history_error, self._storage_errors.get(user_id, ""))
                if part
            )
            return {
                "ok": True,
                "requires_account": False,
                "user_id": user_id,
                "username": username,
                "running": running,
                "cancelling": cancelling,
                "current": current,
                "jobs": [_public_job(job) for job in jobs],
                "counts": _counts(jobs),
                "output_dir": str(self._outputs_dir(user_id)),
                "error": error,
            }

    def _finish_run_locked(self, run: _Run) -> None:
        if self._run is run:
            self._run = None
            run.current = None
            self._cond.notify_all()

    def _settle_pending_locked(
        self, run: _Run, state: str, message: str, up_to_gen: int | None
    ) -> None:
        """把 queued 任务标为 cancelled/error；up_to_gen 限定只处理该代及更早的任务。"""
        now = _now_iso()
        for job in run.jobs:
            if job["state"] != "queued":
                continue
            if up_to_gen is not None and job.get("_gen", 0) > up_to_gen:
                continue
            job["state"] = state
            job["error"] = message
            job["finished_at"] = now
            job["tokens"] = 0
            job["tok_s"] = 0.0
            job["output_path"] = ""
            job["_prompt"] = None

    def _abort_run_locked(self, run: _Run, message: str) -> None:
        """worker 异常兜底：running/queued 全部 error，尽力落盘；绝不留运行中。"""
        now = _now_iso()
        for job in run.jobs:
            if job["state"] == "running":
                job["state"] = "error"
                job["error"] = message
                if job["finished_at"] is None:
                    job["finished_at"] = now
                if job["started_at"] and job.get("_t0") is not None:
                    job["duration_s"] = round(
                        max(0.0, time.monotonic() - job["_t0"]), 3
                    )
                job["tokens"] = 0
                job["tok_s"] = 0.0
                job["output_path"] = ""
                job["_prompt"] = None
            elif job["state"] == "queued":
                job["state"] = "error"
                job["error"] = message
                job["finished_at"] = now
                job["_prompt"] = None
        run.current = None
        try:
            self._persist_locked(run.owner_id, run.jobs)
        except Exception as exc:  # noqa: BLE001 — 兜底路径也不能再抛死 worker
            self._storage_errors[run.owner_id] = f"保存历史记录失败：{_clean_error(exc)}"

    def _try_persist_locked(self, run: _Run, job: dict | None = None) -> bool:
        """落盘一次；失败则把当前任务与剩余待办记 error、停队列，并在 status.error 暴露。"""
        try:
            self._persist_locked(run.owner_id, run.jobs)
        except Exception as exc:  # noqa: BLE001 — 落盘失败要成为任务 error/可读异常
            message = f"保存历史记录失败：{_clean_error(exc)}"
            self._storage_errors[run.owner_id] = message
            now = _now_iso()
            if job is not None:
                state = job["state"]
                if state == "running":
                    job["state"] = "error"
                    job["error"] = message
                    job["finished_at"] = now
                    if job["started_at"] and job.get("_t0") is not None:
                        job["duration_s"] = round(
                            max(0.0, time.monotonic() - job["_t0"]), 3
                        )
                    job["tokens"] = 0
                    job["tok_s"] = 0.0
                    job["output_path"] = ""
                    job["_prompt"] = None
                elif state == "done":
                    # 回答文件已写出（保留 output_path），但历史没落盘，不能显示 done。
                    job["state"] = "error"
                    job["error"] = message
                elif state in ("error", "cancelled") and message not in job["error"]:
                    job["error"] = (job["error"] + "；" + message) if job["error"] else message
            for other in run.jobs:
                if other is job or other["state"] != "queued":
                    continue
                other["state"] = "error"
                other["error"] = "保存历史记录失败，队列已停止"
                other["finished_at"] = now
                other["output_path"] = ""
                other["_prompt"] = None
            run.current = None
            self._finish_run_locked(run)
            return False
        self._storage_errors.pop(run.owner_id, None)
        return True

    def _worker_loop(self, run: _Run) -> None:
        """单线程串行执行：取任务 → 发请求 → 写文件 → 落状态；绝不并发请求。"""
        try:
            while True:
                account = self._account_snapshot()
                with self._lock:
                    if self._run is not run:
                        return
                    if run.cancel_requested:
                        self._settle_pending_locked(
                            run, "cancelled", "已取消", up_to_gen=run.cancel_generation
                        )
                        if not self._try_persist_locked(run):
                            return
                        # 取消期间可能又追加了更新一代的任务；清标志后继续处理它们。
                        run.cancel_requested = False
                        run.cancel_generation = 0
                    if account is None or account[0] != run.owner_id:
                        message = (
                            "账号已切换，队列已停止"
                            if account is not None
                            else "登录状态已失效，队列已停止"
                        )
                        self._settle_pending_locked(run, "cancelled", message, up_to_gen=None)
                        self._try_persist_locked(run)
                        self._finish_run_locked(run)
                        return
                    job = next(
                        (item for item in run.jobs if item["state"] == "queued"), None
                    )
                    if job is None:
                        self._finish_run_locked(run)
                        return
                    job["state"] = "running"
                    job["started_at"] = _now_iso()
                    job["_t0"] = time.monotonic()
                    run.current = job["id"]
                    if not self._try_persist_locked(run, job=job):
                        return

                # 请求与写文件都在锁外：期间 cancel()/status()/start() 仍可响应。
                result = self._request(job)
                job["_prompt"] = None
                duration_s = round(max(0.0, time.monotonic() - job["_t0"]), 3)
                finished_at = _now_iso()
                output_path = ""
                tok_s = 0.0
                if result["ok"]:
                    tok_s = _resolve_tok_s(result, duration_s)
                    try:
                        output_path = self._write_output(
                            run, job, result, finished_at, duration_s, tok_s
                        )
                    except Exception as exc:  # noqa: BLE001 — 写文件失败 → 任务 error，不显示 done
                        result = {
                            "ok": False,
                            "error": f"写入输出文件失败：{_clean_error(exc)}",
                        }

                with self._lock:
                    if self._run is not run:
                        return
                    job["finished_at"] = finished_at
                    job["duration_s"] = duration_s
                    if result["ok"]:
                        job["state"] = "done"
                        job["error"] = ""
                        job["tokens"] = int(result["tokens"])
                        job["tok_s"] = float(tok_s)
                        job["output_path"] = output_path
                    else:
                        job["state"] = "error"
                        job["error"] = result["error"]
                        job["tokens"] = 0
                        job["tok_s"] = 0.0
                        job["output_path"] = ""
                    run.current = None
                    if not self._try_persist_locked(run, job=job):
                        return
        except Exception as exc:  # noqa: BLE001 — worker 绝不静默死掉留下 queued
            with self._lock:
                if self._run is run:
                    self._abort_run_locked(run, f"后台队列异常：{_clean_error(exc)}")
                    self._finish_run_locked(run)
        finally:
            with self._lock:
                if self._run is run:
                    self._abort_run_locked(run, "后台队列异常停止")
                    self._finish_run_locked(run)
