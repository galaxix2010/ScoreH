# -*- coding: utf-8 -*-
"""ScoreH 的 GX星云账号客户端：注册、登录、资料刷新、退出与本地凭据保护。

边界（产品契约）：
- 只调用 GX星云公开的 ``/register`` 与 ``/api/cor/*`` 接口；不读论坛数据库、不代持论坛 Cookie。
- 密码只在本机内存里用于提交注册或换 Cor Key，绝不落盘、不写日志、不回显。
- Cor Key 用 Windows DPAPI（当前用户）封装后写入 account.json；任何公开返回都不含 Key。
- 登录设备标签按安装随机：``ScoreH Desktop <8hex>``，8hex 存 account.json 同目录的
  ``device_id`` 文件；不采集 MAC、主机名或硬件序列号。
- 失败必须可读：401/403 清 Key 并提示重登；网络故障保留 Key 与缓存资料并标 ``online=False``。
"""
from __future__ import annotations

import http.client
import json
import math
import os
import re
import secrets
import socket
import ssl
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from html.parser import HTMLParser
from http.cookiejar import CookieJar
from typing import Any, Callable, Dict, List, NamedTuple, Optional, Tuple

try:  # 包内导入；也允许把 scoreh/ 直接加入 sys.path 的调用方式
    from . import secret_store
except ImportError:  # pragma: no cover - 兼容非包方式导入
    import secret_store

GX_BASE = "https://www.gx.link/bbs"
_DEVICE_PREFIX = "ScoreH Desktop "
_DEVICE_ID_RE = re.compile(r"[0-9a-f]{8}")
_USER_AGENT = "ScoreH Desktop"
_ACCOUNT_VERSION = 1
_LOGIN_PATH = "/api/cor/login"
_LINK_EXCHANGE_PATH = "/api/cor/device/link/exchange"
_PROFILE_PATH = "/api/cor/profile"
_REVOKE_PATH = "/api/cor/revoke"
_REGISTER_PATH = "/register"
_REDACTED = "***"


class AccountError(Exception):
    """用户可读的账号操作失败；消息为中文，不含密码/Key。"""

    def __init__(self, message: str, status: int = 0, need_2fa: bool = False,
                 kind: str = "", retryable: Optional[bool] = None):
        super().__init__(str(message))
        self.message = str(message)
        self.status = int(status or 0)
        self.need_2fa = bool(need_2fa)
        # 2026-12-26：结构化错误类别（UI 用来如实提示 + 决定焦点/保留哪些输入）；旧调用方不用改。
        _kind, _retry = classify_account_error(self.message, self.status, self.need_2fa)
        self.kind = kind or _kind
        self.retryable = bool(_retry) if retryable is None else bool(retryable)


class _TransportError(RuntimeError):
    """网络层失败（消息已带 ``无法连接 GX星云：`` 前缀）。"""


class _JsonResponse(NamedTuple):
    status: int
    payload: Optional[Dict[str, Any]]
    text: str


# --------------------------------------------------------------------------- 通用小工具
def _squash(text: Any) -> str:
    return re.sub(r"\s+", " ", str(text or "")).strip()


def _to_int(value: Any) -> int:
    try:
        return int(value)
    except (TypeError, ValueError, OverflowError):
        return 0


def _to_text(value: Any) -> str:
    return "" if value is None else str(value)


def _scrub(text: Any, secrets: Any = ()) -> str:
    """把错误消息里可能被服务端回显的密码/Key 替换掉。"""
    out = str(text or "")
    for secret in secrets or ():
        if isinstance(secret, str) and secret:
            out = out.replace(secret, _REDACTED)
    return out


def _os_detail(exc: BaseException) -> str:
    detail = getattr(exc, "strerror", "") or str(exc) or exc.__class__.__name__
    return _squash(detail)[:200]


def _network_detail(exc: BaseException, timeout: float) -> str:
    reason = exc.reason if isinstance(exc, urllib.error.URLError) else exc
    if isinstance(reason, (TimeoutError, socket.timeout)):
        return "请求超时（%g 秒）" % timeout
    if isinstance(reason, ConnectionRefusedError):
        return "连接被拒绝（GX星云不可达或未开放该端口）"
    if isinstance(reason, socket.gaierror):
        return "域名解析失败（请检查网络与地址）"
    if isinstance(reason, ssl.SSLError):
        return "TLS/证书校验失败（%s）" % (_squash(reason)[:120] or "SSL 错误")
    if isinstance(reason, (ConnectionResetError, ConnectionAbortedError)):
        return "连接被重置（网络不稳定或代理中断）"
    if isinstance(reason, OSError):
        detail = _squash(reason) or exc.__class__.__name__
        return "网络错误（%s）" % detail[:140]
    text = _squash(reason) or exc.__class__.__name__
    if "timed out" in text.lower():
        return "请求超时（%g 秒）" % timeout
    return text[:160]


def _flatten_texts(value: Any) -> str:
    parts: List[str] = []

    def walk(item: Any) -> None:
        if isinstance(item, str):
            text = _squash(item)
            if text:
                parts.append(text)
        elif isinstance(item, dict):
            for child in item.values():
                walk(child)
        elif isinstance(item, (list, tuple)):
            for child in item:
                walk(child)

    walk(value)
    return "；".join(parts)


def _api_error(payload: Any) -> str:
    """从 JSON 错误体里取可读消息（error/message/detail/errors）。"""
    if not isinstance(payload, dict):
        return ""
    for name in ("error", "message", "detail", "msg"):
        if name in payload:
            text = _flatten_texts(payload.get(name))
            if text:
                return text[:300]
    if "errors" in payload:
        text = _flatten_texts(payload.get("errors"))
        if text:
            return text[:300]
    return ""


_CJK_RE = re.compile(r"[\u3400-\u9fff]")


def _localize_error(message: Any) -> str:
    """服务端英文/代码式校验消息 → 可读中文；中文消息原样保留。"""
    text = _squash(message)
    if not text or _CJK_RE.search(text):
        return text[:400]
    low = text.lower()
    # 2026-12-26：凭据错误必须先于「password 强度/格式」规则判断，
    # 否则服务端返回的 incorrect password 会被误译成「密码至少 8 位」。
    if any(w in low for w in ("user not found", "account not found", "no such user",
                              "unknown user", "username not found", "username does not exist",
                              "account does not exist")):
        return "用户名不存在或账号未注册，请检查后重新输入"
    if any(w in low for w in ("incorrect password", "wrong password", "invalid password",
                              "password is incorrect", "password incorrect", "bad password")):
        return "密码不正确，请重新输入"
    if any(w in low for w in ("invalid credentials", "incorrect credentials", "wrong credentials",
                              "incorrect username or password", "invalid username or password",
                              "invalid login", "login failed", "authentication failed",
                              "bad credentials")):
        return "账号或密码不正确，请检查后重新输入"
    if any(word in low for word in ("captcha", "recaptcha", "hcaptcha", "turnstile")):
        return "GX星云要求图形验证码，请前往网页版注册"
    if "username" in low or "user name" in low:
        if any(word in low for word in ("taken", "already", "exists", "in use", "used", "duplicate", "occupied")):
            return "这个用户名已被使用"
        if any(word in low for word in ("must", "invalid", "characters", "between", "length", "required", "format")):
            return "用户名长度需为 2-20 个字符"
    if "email" in low or "e-mail" in low:
        if any(word in low for word in ("taken", "already", "exists", "in use", "used", "registered", "duplicate")):
            return "这个邮箱已被注册"
        if any(word in low for word in ("invalid", "format", "valid", "required")):
            return "请输入有效邮箱"
    if "invite" in low or "invitation" in low:
        if any(word in low for word in ("required", "missing", "empty", "need", "enter")):
            return "请填写邀请码"
        if any(word in low for word in ("invalid", "expired", "wrong", "not found", "used", "incorrect")):
            return "邀请码无效或已过期"
    if "password" in low and any(word in low for word in ("confirm", "match", "again", "repeat")):
        return "两次输入的密码不一致"
    if "password" in low:
        if any(word in low for word in ("at least", "8", "characters", "letters", "numbers", "weak", "strength", "must", "invalid", "format")):
            return "密码至少 8 位，且必须同时包含字母和数字"
    if any(word in low for word in ("agree", "terms", "privacy", "consent")):
        return "请先同意 GX星云协议、隐私规则和内容规则"
    if any(word in low for word in ("token", "csrf", "419", "expired", "session")):
        return "页面已过期，请刷新后重试"
    if any(word in low for word in ("too many", "rate limit", "frequent", "throttle")):
        return "操作过于频繁，请稍后再试"
    if any(word in low for word in ("disabled", "banned", "suspended", "locked", "blocked")):
        return "该账号已被限制登录，请联系 GX星云管理员"
    if "verify" in low and any(word in low for word in ("email", "mail", "account", "address")):
        return "请先完成邮箱验证后再登录"
    if any(word in low for word in ("closed", "not open", "unavailable", "not allowed")):
        return "GX星云当前未开放注册，请前往网页版查看"
    if "not found" in low:
        return "请求的接口或资源不存在"
    if "bad request" in low or low == "invalid":
        return "请求无效，请检查填写内容"
    return text[:400]


def classify_account_error(message: Any, status: int = 0, need_2fa: bool = False) -> Tuple[str, bool]:
    """把账号错误归为可操作的类别 + 是否属于可原样重试的瞬时错误。

    返回 (kind, retryable)：
      two_factor / bad_username / bad_password / bad_credentials / network /
      rate_limited / server / email_unverified / account_restricted /
      local_storage / invalid_input / unknown
    retryable 只表示“原样再试可能成功”（网络/限流/服务端/2FA 重试）；凭据错误需要用户改输入。
    """
    text = str(message or "")
    low = text.lower()
    if need_2fa or any(k in text for k in ("两步验证", "两步验证码")):
        return "two_factor", True
    if any(k in text for k in ("用户名不存在", "账号未注册", "账号不存在")) or any(
            w in low for w in ("user not found", "account not found", "no such user", "unknown user")):
        return "bad_username", False
    if any(k in text for k in ("账号或密码", "凭据")) or "credential" in low:
        return "bad_credentials", False
    if any(k in text for k in ("密码不正确", "密码错误")) or any(
            w in low for w in ("incorrect password", "wrong password", "invalid password", "bad password")):
        return "bad_password", False
    if status == 429 or any(k in text for k in ("请求过于频繁", "操作过于频繁")):
        return "rate_limited", True
    if status >= 500 or "服务器暂时不可用" in text:
        return "server", True
    if any(k in text for k in ("无法连接", "请求超时", "域名解析失败", "连接被拒绝",
                               "连接被重置", "TLS/证书", "网络错误", "检查网络")):
        return "network", True
    if any(k in text for k in ("邮箱尚未验证", "验证邮件", "完成邮箱验证")):
        return "email_unverified", False
    if "限制登录" in text or "管理员" in text or any(
            w in low for w in ("banned", "suspended", "locked", "disabled")):
        return "account_restricted", False
    if status == 401:
        return "bad_credentials", False
    if any(k in text for k in ("无法保存本地", "无法保护 Cor Key", "device_id", "保护器", "无法解密")):
        return "local_storage", False
    if any(k in text for k in ("请输入", "不符合要求", "登录信息", "参数格式", "无效", "检查后重试")):
        return "invalid_input", False
    return "unknown", status == 0


def _join_errors(messages: List[str]) -> str:
    out: List[str] = []
    for message in messages:
        text = _localize_error(message)
        if text and text not in out:
            out.append(text)
    return "；".join(out)[:400]


# --------------------------------------------------------------------------- 极简 HTML 树（论坛错误/表单解析）
_VOID_TAGS = frozenset({"area", "base", "br", "col", "embed", "hr", "img", "input",
                        "link", "meta", "param", "source", "track", "wbr"})
_SKIP_TAGS = frozenset({"script", "style", "template", "noscript"})
_HIDDEN_CLASSES = frozenset({"hidden", "d-none", "is-hidden"})
_TEXT_TAGS = frozenset({"div", "p", "span", "li", "small", "strong", "em", "b", "label",
                        "title", "h1", "h2", "h3", "h4", "h5", "h6", "td", "th", "dt",
                        "dd", "blockquote", "figcaption"})

# 真实注册页（2026-12）的错误模板是 <ul class="error-list"><li>…</li></ul>；
# 其余常见模板（.error/.form-error/.errors/.alert/.flash-error/role=alert）一并支持。
_ERROR_PHRASES = (
    "已被使用", "已被注册", "已被占用", "已被他人", "已存在", "不能为空", "不一致",
    "无效", "错误", "失败", "格式不正确", "不符合要求", "请填写邀请码", "请输入邀请码",
    "邀请码无效", "邀请码错误", "邀请码必填", "邀请码不能为空", "邀请码已失效",
    "邀请码已被使用", "邀请码不正确", "未开放注册", "注册已关闭", "暂不开放注册",
    "暂停注册", "过于频繁", "操作频繁", "请稍后再试", "已被禁用", "禁止注册",
    "未验证邮箱", "请先验证邮箱", "页面已过期", "链接已过期", "验证码错误",
    "验证码不正确", "请先同意",
)
_ERROR_PHRASES_EN = (
    "already taken", "already exists", "already in use", "already registered",
    "already been used", "is required", "invalid", "error", "failed", "too many",
    "not found", "not allowed", "expired", "mismatch", "does not match",
    "must be at least",
)
_SUCCESS_PHRASES = (
    "注册成功", "请查收验证邮件", "请查收邮件", "验证邮件已发送", "已发送验证邮件",
    "验证邮件已发出", "已向你的邮箱发送", "验证邮件已发至", "请前往邮箱验证",
)
_SUCCESS_PHRASES_EN = (
    "registration successful", "registered successfully", "successfully registered",
    "account has been created", "account created", "check your email", "check your inbox",
    "verify your email", "verification email has been sent",
)
_CLOSED_PHRASES = (
    "当前未开放注册", "未开放注册", "注册已关闭", "关闭注册", "暂停注册", "暂不开放注册",
    "registration is closed", "registration closed", "not accepting registrations",
    "signups are closed",
)
_NO_VERIFY_PHRASES = (
    "无需验证邮箱", "无需邮箱验证", "不需要验证邮箱", "不需要邮箱验证", "免邮箱验证",
    "无需验证", "不需要验证", "不用验证", "免验证", "无需等待验证", "邮箱验证已关闭",
    "no verification required", "no email verification required", "verification not required",
    "without verification", "no need to verify",
)
_VERIFY_PHRASES = (
    "验证邮件", "验证邮箱", "邮箱验证", "未验证", "请查收", "激活账号", "激活邮箱",
    "verify your email", "verification email", "verify email", "email verification",
    "activate your account", "confirm your email", "email not verified",
)
_CAPTCHA_INPUT_RE = re.compile(
    r"(captcha|recaptcha|hcaptcha|turnstile|vcode|verify[_-]?code|verification[_-]?code"
    r"|email[_-]?code|sms[_-]?code)",
    re.I,
)
_CAPTCHA_MARKUP = (
    "g-recaptcha", "h-captcha", "cf-turnstile", "recaptcha/api", "hcaptcha.com",
    "challenges.cloudflare.com/turnstile",
)


class _Node:
    __slots__ = ("tag", "attrs", "children")

    def __init__(self, tag: str, attrs: Optional[Dict[str, str]] = None):
        self.tag = tag
        self.attrs = attrs or {}
        self.children: List[Any] = []


class _TreeParser(HTMLParser):
    """把 HTML 建成极简树：属性顺序无关、实体自动还原、忽略脚本/模板文本。"""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.root = _Node("#root")
        self.stack: List[_Node] = [self.root]
        self.inputs: List[Dict[str, str]] = []
        self.metas: List[Dict[str, str]] = []

    @staticmethod
    def _make(tag: str, attrs: Any) -> Tuple[_Node, Dict[str, str]]:
        attr: Dict[str, str] = {}
        for key, value in attrs or []:
            attr[str(key).lower()] = "" if value is None else str(value)
        return _Node(tag, attr), attr

    def handle_starttag(self, tag: str, attrs: Any) -> None:
        node, attr = self._make(tag, attrs)
        self.stack[-1].children.append(node)
        if tag == "input":
            self.inputs.append(attr)
        elif tag == "meta":
            self.metas.append(attr)
        if tag not in _VOID_TAGS:
            self.stack.append(node)

    def handle_startendtag(self, tag: str, attrs: Any) -> None:
        node, attr = self._make(tag, attrs)
        self.stack[-1].children.append(node)
        if tag == "input":
            self.inputs.append(attr)
        elif tag == "meta":
            self.metas.append(attr)

    def handle_endtag(self, tag: str) -> None:
        for index in range(len(self.stack) - 1, 0, -1):
            if self.stack[index].tag == tag:
                del self.stack[index:]
                return

    def handle_data(self, data: str) -> None:
        if data:
            self.stack[-1].children.append(data)


def _classes(node: _Node) -> set:
    return {part.lower() for part in (node.attrs.get("class") or "").split()}


def _is_hidden(node: _Node) -> bool:
    if "hidden" in node.attrs:
        return True
    style = (node.attrs.get("style") or "").replace(" ", "").lower()
    if "display:none" in style or "visibility:hidden" in style:
        return True
    return bool(_classes(node) & _HIDDEN_CLASSES)


def _raw_text(node: Any) -> str:
    parts: List[str] = []

    def walk(current: _Node) -> None:
        for child in current.children:
            if isinstance(child, str):
                parts.append(child)
            elif child.tag not in _SKIP_TAGS and not _is_hidden(child):
                walk(child)

    walk(node)
    return _squash(" ".join(parts))


def _has_strong_error_class(node: _Node) -> bool:
    return any(("error" in token or "invalid" in token or "danger" in token
                or token in ("warning", "warn")) for token in _classes(node))


def _is_error_node(node: _Node) -> bool:
    classes = _classes(node)
    if any(("success" in token or "info" in token or "primary" in token
            or "secondary" in token or "no-error" in token or "error-free" in token)
           for token in classes):
        return False
    if any(("error" in token or "invalid" in token or "danger" in token
            or token in ("alert", "warning", "warn")) for token in classes):
        return True
    ident = (node.attrs.get("id") or "").lower()
    return "error" in ident or "invalid" in ident


def _looks_successful(text: str) -> bool:
    if any(phrase in text for phrase in _SUCCESS_PHRASES):
        return True
    low = text.lower()
    return any(phrase in low for phrase in _SUCCESS_PHRASES_EN)


def _has_strong_error(text: str) -> bool:
    if any(phrase in text for phrase in _ERROR_PHRASES):
        return True
    low = text.lower()
    return any(phrase in low for phrase in _ERROR_PHRASES_EN)


def _dedupe(messages: List[str]) -> List[str]:
    out: List[str] = []
    for message in messages:
        text = _squash(message)[:300]
        if text and text not in out:
            out.append(text)
    return out


def _error_messages(root: _Node) -> List[str]:
    """结构化的错误块（真实模板优先，其次 .alert/role=alert/data-error）。"""
    def collect(node: _Node) -> List[str]:
        found: List[str] = []
        for child in node.children:
            if isinstance(child, str):
                continue
            if child.tag in _SKIP_TAGS or _is_hidden(child):
                continue
            data_error = _squash(child.attrs.get("data-error")
                                 or child.attrs.get("data-error-message") or "")
            if data_error:
                found.append(data_error)
            child_messages = collect(child)
            classes = _classes(child)
            role_alert = (child.attrs.get("role") or "").strip().lower() == "alert"
            error_node = _is_error_node(child) or role_alert
            if error_node and not _has_strong_error_class(child) and _looks_successful(_raw_text(child)):
                error_node = False  # 成功提示若用 role=alert / 泛 .alert，不应被当成错误
            if not error_node:
                found.extend(child_messages)
                continue
            if child.tag == "ul" or "error-list" in classes or "errors" in classes:
                items: List[str] = []
                for li in child.children:
                    if isinstance(li, _Node) and li.tag == "li" and not _is_hidden(li):
                        text = _raw_text(li)
                        if text:
                            items.append(text)
                if items:
                    found.extend(items)
                    continue
            if child_messages:
                found.extend(child_messages)
                continue
            text = _raw_text(child)
            if text:
                found.append(text)
        return found

    return _dedupe(collect(root))


def _plain_error_messages(root: _Node) -> List[str]:
    """兜底：没有错误 class 时，只在短文本节点里找强错误短语，避免把正常提示当错误。"""
    candidates: List[str] = []

    def walk(node: _Node) -> None:
        for child in node.children:
            if isinstance(child, str):
                continue
            if child.tag in _SKIP_TAGS or _is_hidden(child):
                continue
            if child.tag in _TEXT_TAGS:
                text = _raw_text(child)
                if 2 <= len(text) <= 240 and _has_strong_error(text):
                    candidates.append(text)
            walk(child)

    walk(root)
    deduped = _dedupe(candidates)
    leaves = [text for text in deduped
              if not any(text != other and text in other for other in deduped)]
    return leaves[:5]


class _HtmlScan:
    __slots__ = ("html", "root", "inputs", "metas", "text", "structured_errors", "errors")

    def __init__(self, html: str):
        parser = _TreeParser()
        try:
            parser.feed(html or "")
            parser.close()
        except Exception:  # noqa: BLE001 - 畸形 HTML 也不能让注册流程崩
            pass
        self.html = html or ""
        self.root = parser.root
        self.inputs = parser.inputs
        self.metas = parser.metas
        self.text = _raw_text(self.root)
        self.structured_errors = _error_messages(self.root)
        self.errors = self.structured_errors or _plain_error_messages(self.root)


def _csrf_token(scan: _HtmlScan) -> str:
    """兼容 name-first / value-first 两种属性顺序的 hidden `_token`。"""
    for attrs in scan.inputs:
        if (attrs.get("name") or "").strip() == "_token":
            value = (attrs.get("value") or "").strip()
            if value:
                return value
    for attrs in scan.metas:
        if (attrs.get("name") or "").strip().lower() in ("csrf-token", "_token", "csrf"):
            value = (attrs.get("content") or "").strip()
            if value:
                return value
    return ""


def _invite_required(scan: _HtmlScan) -> bool:
    for attrs in scan.inputs:
        if (attrs.get("name") or "").strip() == "invite":
            if "required" in attrs or (attrs.get("aria-required") or "").strip().lower() == "true":
                return True
    return False


def _captcha_required(scan: _HtmlScan) -> bool:
    for attrs in scan.inputs:
        name = (attrs.get("name") or "").strip()
        if name.lower() == "code" or _CAPTCHA_INPUT_RE.search(name):
            return True
    html_low = scan.html.lower()
    if any(marker in html_low for marker in _CAPTCHA_MARKUP):
        return True

    def has_captcha_class(node: _Node) -> bool:
        ident = ((node.attrs.get("class") or "") + " " + (node.attrs.get("id") or "")).lower()
        return "captcha" in ident or "turnstile" in ident

    def walk(node: _Node) -> bool:
        for child in node.children:
            if isinstance(child, str):
                continue
            if has_captcha_class(child) or walk(child):
                return True
        return False

    if walk(scan.root):
        return True
    negative = any(phrase in scan.text for phrase in ("无需验证码", "不需要验证码", "不用验证码", "免验证码"))
    positive = any(phrase in scan.text for phrase in (
        "请输入验证码", "输入验证码", "图形验证码", "填写验证码", "输入下方验证码",
        "完成验证码", "验证码为",
    ))
    return positive and not negative


def _looks_closed(text: str) -> bool:
    low = text.lower()
    return any(phrase in text or phrase in low for phrase in _CLOSED_PHRASES)


def _explicitly_no_verify(text: str) -> bool:
    low = text.lower()
    return any(phrase in text or phrase in low for phrase in _NO_VERIFY_PHRASES)


def _says_verify(text: str) -> bool:
    low = text.lower()
    return any(phrase in text or phrase in low for phrase in _VERIFY_PHRASES)


def _try_json_object(text: str) -> Optional[Dict[str, Any]]:
    stripped = (text or "").strip()
    if not stripped.startswith("{"):
        return None
    try:
        value = json.loads(stripped)
    except ValueError:
        return None
    return value if isinstance(value, dict) else None


def _json_register_error(scan: _HtmlScan) -> str:
    payload = _try_json_object(scan.text)
    if payload is None:
        return ""
    if (payload.get("ok") is False or payload.get("success") is False
            or payload.get("registered") is False):
        return _api_error(payload) or "GX星云返回了失败结果"
    return ""


def _json_register_success(scan: _HtmlScan) -> bool:
    payload = _try_json_object(scan.text)
    if payload is None:
        return False
    return (payload.get("ok") is True or payload.get("success") is True
            or payload.get("registered") is True)


# --------------------------------------------------------------------------- 凭据/账号资料的清洗与归一化
_SECRET_FIELD_NAMES = frozenset({
    "key", "token", "password", "passwd", "pwd", "secret", "cor_key", "corkey",
    "api_key", "apikey", "access_token", "accesstoken", "refresh_token",
    "refreshtoken", "authorization", "cookie",
})


def _clean_mapping(value: Any) -> Any:
    """递归剔除权限/功能表里名字像密钥的字段，确保公开返回绝不夹带凭据。"""
    if isinstance(value, dict):
        out: Dict[str, Any] = {}
        for key, item in value.items():
            if str(key).strip().lower() in _SECRET_FIELD_NAMES:
                continue
            out[str(key)] = _clean_mapping(item)
        return out
    if isinstance(value, list):
        return [_clean_mapping(item) for item in value]
    return value


def _normalize_user(raw: Any) -> Optional[Dict[str, Any]]:
    if not isinstance(raw, dict) or not raw:
        return None
    return {
        "id": _to_int(raw.get("id")),
        "username": _to_text(raw.get("username")),
        "avatar": _to_text(raw.get("avatar") or raw.get("avatar_url")),
        "signature": _to_text(raw.get("signature")),
        "credits": _to_int(raw.get("credits")),
        "group": _to_text(raw.get("group") or raw.get("group_title")),
    }


def _normalize_cor(raw: Any) -> Optional[Dict[str, Any]]:
    if not isinstance(raw, dict) or not raw:
        return None
    return {
        "balance": _to_int(raw.get("balance")),
        "lifetime_used": _to_int(raw.get("lifetime_used", raw.get("lifetimeUsed", 0))),
        "unit": _to_text(raw.get("unit")) or "Cor",
    }


def _extract_beta_free(payload: Dict[str, Any], features: Any, fallback: bool = False) -> bool:
    for name in ("betaFree", "beta_free"):
        if name in payload:
            return bool(payload.get(name))
    if isinstance(features, dict):
        for name in ("betaFree", "beta_free"):
            if name in features:
                return bool(features.get(name))
    return bool(fallback)


def _extract_profile(payload: Dict[str, Any], cached: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    cached = cached or {}
    raw_user = payload.get("user")
    user = _normalize_user(raw_user) if raw_user is not None else None
    if user is None:
        user = cached.get("user")
    raw_cor = payload.get("cor")
    cor = _normalize_cor(raw_cor) if raw_cor is not None else None
    if cor is None:
        cor = cached.get("cor")
    raw_permissions = payload.get("permissions")
    if isinstance(raw_permissions, dict):
        permissions = _clean_mapping(raw_permissions)
    else:
        permissions = dict(cached.get("permissions") or {})
    raw_features = payload.get("features")
    if isinstance(raw_features, dict):
        features = _clean_mapping(raw_features)
    else:
        features = dict(cached.get("features") or {})
    beta_free = _extract_beta_free(payload, features, bool(cached.get("beta_free", False)))
    return {
        "user": user,
        "cor": cor,
        "permissions": permissions,
        "features": features,
        "beta_free": beta_free,
    }


def _read_error_body(exc: urllib.error.HTTPError) -> bytes:
    try:
        return exc.read()
    except Exception:  # noqa: BLE001 - 读错误页失败时仍保留 HTTP 状态
        return b""


# --------------------------------------------------------------------------- 2FA / 错误判定
_TWO_FA_KEYS = (
    "need_2fa", "need2fa", "two_factor", "twoFactor", "requires_2fa", "requires2fa",
    "require_2fa", "need_code", "needCode", "need_totp", "needTotp", "otp_required",
    "otpRequired", "mfa_required", "mfaRequired", "code_required", "codeRequired",
)
_TWO_FA_WORDS = (
    "两步验证", "二次验证", "双重验证", "两步认证", "验证码", "动态码", "动态口令",
    "身份验证器", "手机令牌", "谷歌验证",
)
_TWO_FA_WORDS_EN = (
    "2fa", "two-factor", "two factor", "totp", "one-time code", "one time code",
    "verification code", "otp required", "mfa", "authenticator",
)


def _detect_2fa(payload: Any, message: str) -> bool:
    if isinstance(payload, dict):
        for name in _TWO_FA_KEYS:
            if payload.get(name):
                return True
    if any(word in message for word in _TWO_FA_WORDS):
        return True
    low = message.lower()
    return any(word in low for word in _TWO_FA_WORDS_EN)


def _has_code_hint(message: str) -> bool:
    if any(word in message for word in ("验证码", "动态码", "动态口令", "两步", "二次验证")):
        return True
    low = message.lower()
    return any(word in low for word in ("code", "otp", "2fa", "totp", "authenticator"))


def _is_verify_message(message: str) -> bool:
    low = message.lower()
    return any(phrase in message or phrase in low for phrase in _VERIFY_PHRASES)


def _is_restricted_message(message: str) -> bool:
    low = message.lower()
    return any(word in low for word in (
        "禁用", "封禁", "被封", "冻结", "锁定", "banned", "suspended", "disabled",
        "locked", "blocked",
    ))


def _resolve_path(path: Any) -> str:
    if path is not None and str(os.fspath(path)).strip():
        return os.path.abspath(os.path.expanduser(str(os.fspath(path))))
    env_path = (os.environ.get("SCOREH_ACCOUNT_PATH") or "").strip()
    if env_path:
        return os.path.abspath(os.path.expanduser(env_path))
    local = (os.environ.get("LOCALAPPDATA") or "").strip()
    if local:
        return os.path.join(local, "ScoreH", "account.json")
    return os.path.join(os.path.expanduser("~"), ".scoreh", "account.json")


def _normalize_base(base_url: Optional[str]) -> str:
    raw = str(base_url if base_url is not None else GX_BASE).strip() or GX_BASE
    if "://" not in raw:
        raw = "https://" + raw
    parts = urllib.parse.urlsplit(raw)
    if parts.scheme not in ("http", "https") or not parts.netloc:
        raise ValueError("base_url 必须是 http:// 或 https:// 地址")
    return urllib.parse.urlunsplit((parts.scheme, parts.netloc, parts.path.rstrip("/"), "", ""))


class AccountManager:
    """GX星云账号管理器（线程安全；每次操作都经磁盘读/写，不缓存明文 Key）。

    登录设备标签默认是 ``ScoreH Desktop <8hex>``：8 位随机 hex 首次在本机生成并写入
    account.json 同目录的 ``device_id`` 文件（不含 MAC/主机名/硬件序列号）；同一安装的
    多个实例/重启复用同一个 id，显式传入 ``device`` 时优先使用传入值。
    """

    def __init__(self, path: Any = None, base_url: Optional[str] = None, timeout: float = 12.0,
                 protect: Optional[Callable[[str], str]] = None,
                 unprotect: Optional[Callable[[str], str]] = None,
                 device: Optional[str] = None):
        self.path = _resolve_path(path)
        self._device_file = os.path.join(os.path.dirname(self.path) or ".", "device_id")
        self.base_url = _normalize_base(base_url)
        try:
            timeout_value = float(timeout)
        except (TypeError, ValueError):
            raise ValueError("timeout 必须是正数（秒）") from None
        if not math.isfinite(timeout_value) or timeout_value <= 0:
            raise ValueError("timeout 必须是正数（秒）")
        self.timeout = timeout_value
        self._protect = protect or secret_store.protect
        self._unprotect = unprotect or secret_store.unprotect
        self._custom_protect = protect is not None
        self._custom_unprotect = unprotect is not None
        device_text = "" if device is None else str(device).strip()
        self._device: Optional[str] = device_text or None
        self._lock = threading.RLock()

    # ------------------------------------------------------------------ 每安装唯一 device id
    @property
    def device(self) -> str:
        """登录设备标签：显式值优先；否则读 ``device_id``（缺失/损坏时生成 8hex 并原子落盘）。"""
        with self._lock:
            if self._device is None:
                self._device = _DEVICE_PREFIX + self._load_or_create_device_id()
            return self._device

    def _publish_new_device_file(self, device_path: str, token: str) -> bool:
        """原子发布新 device_id：临时文件写完整后 hardlink 占位；已有文件时让位。"""
        directory = os.path.dirname(device_path) or "."
        os.makedirs(directory, exist_ok=True, mode=0o700)
        fd, temp_path = tempfile.mkstemp(prefix=".device-", suffix=".tmp", dir=directory)
        try:
            with os.fdopen(fd, "wb") as handle:
                handle.write(token.encode("utf-8"))
                handle.flush()
                os.fsync(handle.fileno())
            try:
                os.chmod(temp_path, 0o600)
            except OSError:
                pass
            try:
                os.link(temp_path, device_path)
                return True
            except FileExistsError:
                return False
            except OSError:
                # 某些文件系统不支持 hardlink：退回原子替换（id 已由本实例随机生成）
                os.replace(temp_path, device_path)
                temp_path = ""
                try:
                    os.chmod(device_path, 0o600)
                except OSError:
                    pass
                return True
        finally:
            if temp_path:
                try:
                    os.remove(temp_path)
                except OSError:
                    pass

    def _load_or_create_device_id(self) -> str:
        """读取/生成 device id（8 位小写 hex）；文件只含这一个 id，不含其他信息。"""
        device_path = self._device_file
        for _ in range(2):
            try:
                with open(device_path, "r", encoding="utf-8") as handle:
                    existing = handle.read().strip()
            except FileNotFoundError:
                existing = None
            except UnicodeDecodeError:
                existing = ""  # 损坏：重新生成并原子覆盖
            except OSError as exc:
                raise AccountError("无法读取本机 device_id：%s" % _os_detail(exc), 0) from None
            if existing is not None:
                if _DEVICE_ID_RE.fullmatch(existing):
                    try:
                        os.chmod(device_path, 0o600)
                    except OSError:
                        pass
                    return existing
                token = secrets.token_hex(4)
                try:
                    self._atomic_write(token.encode("utf-8"), device_path)
                except Exception as exc:  # noqa: BLE001 - 无法保存 device_id 必须明说
                    raise AccountError("无法保存本机 device_id：%s" % _os_detail(exc), 0) from None
                return token
            token = secrets.token_hex(4)
            try:
                created = self._publish_new_device_file(device_path, token)
            except Exception as exc:  # noqa: BLE001
                raise AccountError("无法保存本机 device_id：%s" % _os_detail(exc), 0) from None
            if created:
                return token
            # 另一个实例刚创建了文件：回到循环，读回它发布的 id（保证同路径一致）
        raise AccountError("无法初始化本机 device_id（并发写入冲突），请重试", 0)

    # ------------------------------------------------------------------ 凭据加/解密
    def _protect_key(self, key: str) -> str:
        try:
            stored = self._protect(key)
        except Exception as exc:  # noqa: BLE001 - 保护器失败绝不能被当成写入继续
            detail = _scrub(_squash(str(exc)) or exc.__class__.__name__, [key])[:200]
            raise AccountError(
                "无法用 DPAPI 保护 Cor Key：%s；已拒绝把 Key 明文写入本地" % detail, 0
            ) from None
        if not isinstance(stored, str) or not stored.strip():
            raise AccountError("无法保护 Cor Key：保护器返回空结果，已拒绝保存", 0)
        if stored == key:
            raise AccountError("无法保护 Cor Key：保护器返回了明文，已拒绝保存", 0)
        if not self._custom_protect and not secret_store.is_protected(stored):
            raise AccountError("无法保护 Cor Key：保护器没有返回 dpapi:v1: 封装，已拒绝保存", 0)
        return stored

    def _decode_key(self, stored: str) -> str:
        if not self._custom_unprotect and not secret_store.is_protected(stored):
            raise AccountError("Cor Key 不是 dpapi:v1: 受保护格式（拒绝使用明文凭据）", 0)
        try:
            plain = self._unprotect(stored)
        except AccountError:
            raise
        except Exception as exc:  # noqa: BLE001 - DPAPI/注入保护器失败统一转成可读损坏
            detail = _scrub(_squash(str(exc)) or exc.__class__.__name__, [stored])[:200]
            raise AccountError("Cor Key 无法解密（%s）" % detail, 0) from None
        if not isinstance(plain, str):
            raise AccountError("Cor Key 解密结果不是文本", 0)
        key = plain.strip()
        if not key or any(ch.isspace() or ord(ch) < 32 or ord(ch) == 127 for ch in key):
            raise AccountError("Cor Key 解密结果为空或包含非法字符", 0)
        return key

    # ------------------------------------------------------------------ 本地文件（UTF-8 / 原子写）
    def _atomic_write(self, data: bytes, target: Optional[str] = None) -> None:
        path = target or self.path
        directory = os.path.dirname(path) or "."
        os.makedirs(directory, exist_ok=True, mode=0o700)
        fd, temp_path = tempfile.mkstemp(prefix=".account-", suffix=".tmp", dir=directory)
        try:
            with os.fdopen(fd, "wb") as handle:
                handle.write(data)
                handle.flush()
                os.fsync(handle.fileno())
            try:
                os.chmod(temp_path, 0o600)
            except OSError:
                pass  # Windows 上无 POSIX 权限位；文件位于当前用户目录，另有 DPAPI 保护
            os.replace(temp_path, path)
            temp_path = ""
            try:
                os.chmod(path, 0o600)
            except OSError:
                pass
        finally:
            if temp_path:
                try:
                    os.remove(temp_path)
                except OSError:
                    pass

    def _save_state(self, state: Dict[str, Any]) -> None:
        payload = {
            "version": _ACCOUNT_VERSION,
            "base_url": self.base_url,
            "key": state["stored_key"],
            "device": state.get("device") or "",
            "scope": state.get("scope") or "",
            "user": state.get("user") or {},
            "cor": state.get("cor") or {},
            "permissions": state.get("permissions") or {},
            "features": state.get("features") or {},
            "beta_free": bool(state.get("beta_free")),
            "rates": state.get("rates") or {},
            "updated_at": float(state.get("updated_at") or 0),
        }
        text = json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
        self._atomic_write(text.encode("utf-8"))

    def _load_state(self) -> Tuple[Optional[Dict[str, Any]], str]:
        """返回 (state, error)。state=None 表示未登录；error 以 ``账号配置损坏：`` 开头。"""
        try:
            with open(self.path, "rb") as handle:
                raw = handle.read()
        except FileNotFoundError:
            return None, ""
        except OSError as exc:
            return None, "账号配置损坏：无法读取本地账号文件（%s）" % _os_detail(exc)
        stored_for_scrub = ""
        try:
            text = raw.decode("utf-8")
            data = json.loads(text)
            if not isinstance(data, dict):
                raise AccountError("账号文件内容不是 JSON 对象")
            version = data.get("version", _ACCOUNT_VERSION)
            if isinstance(version, bool) or not isinstance(version, int) or version != _ACCOUNT_VERSION:
                raise AccountError("不支持的账号配置版本")
            stored = data.get("key")
            if not isinstance(stored, str):
                raise AccountError("缺少 Cor Key 字段")
            stored_for_scrub = stored
            if not stored:
                return None, ""
            key = self._decode_key(stored)
            raw_user = data.get("user")
            if raw_user is None:
                raw_user = {}
            if not isinstance(raw_user, dict):
                raise AccountError("user 字段格式不正确")
            raw_cor = data.get("cor")
            if raw_cor is None:
                raw_cor = {}
            if not isinstance(raw_cor, dict):
                raise AccountError("cor 字段格式不正确")
            permissions = data.get("permissions")
            if permissions is None:
                permissions = {}
            if not isinstance(permissions, dict):
                raise AccountError("permissions 字段格式不正确")
            features = data.get("features")
            if features is None:
                features = {}
            if not isinstance(features, dict):
                raise AccountError("features 字段格式不正确")
            rates = data.get("rates")
            if not isinstance(rates, dict):
                rates = {}
            updated_at = data.get("updated_at", 0)
            try:
                updated_at = float(updated_at or 0)
            except (TypeError, ValueError):
                updated_at = 0.0
            if not math.isfinite(updated_at):
                updated_at = 0.0
            clean_features = _clean_mapping(features)
            state = {
                "key": key,
                "stored_key": stored,
                "device": _to_text(data.get("device")),
                "scope": _to_text(data.get("scope")),
                "user": _normalize_user(raw_user),
                "cor": _normalize_cor(raw_cor),
                "permissions": _clean_mapping(permissions),
                "features": clean_features,
                "beta_free": _extract_beta_free(data, clean_features, False),
                "rates": _clean_mapping(rates),
                "updated_at": updated_at,
                "base_url": _to_text(data.get("base_url")),
            }
            return state, ""
        except AccountError as exc:
            return None, "账号配置损坏：" + _scrub(str(exc), [stored_for_scrub])[:260]
        except UnicodeDecodeError:
            return None, "账号配置损坏：账号文件不是有效的 UTF-8 文本"
        except ValueError:
            return None, "账号配置损坏：账号文件不是有效的 JSON"
        except Exception as exc:  # noqa: BLE001 - 任何损坏的本地文件都不能让 status() 抛异常
            return None, "账号配置损坏：无法读取本地账号配置（%s）" % _squash(str(exc))[:160]

    def _clear_state(self) -> str:
        """清除本地 Key：优先删文件；删不掉（例如被占用）则原子写回不含凭据的空状态。"""
        try:
            os.remove(self.path)
            return ""
        except FileNotFoundError:
            return ""
        except OSError as exc:
            first = _os_detail(exc)
        try:
            self._save_state({"stored_key": "", "updated_at": 0})
            return ""
        except Exception as exc:  # noqa: BLE001 - 清 Key 失败必须如实返回
            return "%s；写入空状态也失败：%s" % (first, _os_detail(exc))

    # ------------------------------------------------------------------ 公开结构
    def _public_not_connected(self, error: str = "", ok: bool = True) -> Dict[str, Any]:
        return {
            "ok": bool(ok),
            "connected": False,
            "online": False,
            "user": None,
            "cor": None,
            "permissions": {},
            "features": {},
            "beta_free": False,
            "error": str(error or ""),
            "updated_at": 0,
            "base_url": self.base_url,
        }

    def _public_from_state(self, state: Dict[str, Any], *, online: bool,
                           error: str = "") -> Dict[str, Any]:
        return {
            "ok": True,
            "connected": True,
            "online": bool(online),
            "user": state.get("user"),
            "cor": state.get("cor"),
            "permissions": state.get("permissions") or {},
            "features": state.get("features") or {},
            "beta_free": bool(state.get("beta_free")),
            "error": str(error or ""),
            "updated_at": float(state.get("updated_at") or 0),
            "base_url": self.base_url,
        }

    def _auth_expired_public(self, clear_error: str = "") -> Dict[str, Any]:
        error = "GX 账号登录已失效，请重新登录"
        if clear_error:
            error += "（本地凭据清除失败：%s）" % clear_error
        out = self._public_not_connected(error=error, ok=False)
        out["auth_expired"] = True
        return out

    # ------------------------------------------------------------------ HTTP
    def _request_json(self, method: str, path: str, body: Optional[Dict[str, Any]] = None,
                      token: str = "", timeout: Optional[float] = None) -> _JsonResponse:
        wait = self.timeout if timeout is None else float(timeout)
        data = None if body is None else json.dumps(body, ensure_ascii=False).encode("utf-8")
        try:
            request = urllib.request.Request(self.base_url + path, data=data, method=method)
        except ValueError as exc:
            raise _TransportError("无法连接 GX星云：地址无效（%s）" % _squash(str(exc))[:120]) from None
        request.add_header("Accept", "application/json")
        request.add_header("User-Agent", _USER_AGENT)
        if data is not None:
            request.add_header("Content-Type", "application/json; charset=utf-8")
        if token:
            request.add_header("Authorization", "Bearer " + token)
        try:
            with urllib.request.urlopen(request, timeout=wait) as response:
                status = int(getattr(response, "status", 200) or 200)
                raw = response.read()
        except urllib.error.HTTPError as exc:
            status = int(exc.code)
            raw = _read_error_body(exc)
        except (urllib.error.URLError, TimeoutError, OSError, http.client.HTTPException, ValueError) as exc:
            raise _TransportError("无法连接 GX星云：" + _network_detail(exc, wait)) from None
        text = raw.decode("utf-8", "replace")
        payload: Optional[Dict[str, Any]] = None
        if text.strip():
            try:
                parsed = json.loads(text)
            except ValueError:
                parsed = None
            if isinstance(parsed, dict):
                payload = parsed
        return _JsonResponse(status, payload, text)

    # ------------------------------------------------------------------ status
    def _profile_failure_detail(self, result: _JsonResponse) -> str:
        if result.status == 404:
            return "接口不存在（HTTP 404，GX星云可能已升级）"
        if result.status == 429:
            return "请求过于频繁（HTTP 429）"
        if result.status >= 500:
            return "服务器暂时不可用（HTTP %d）" % result.status
        detail = _localize_error(_api_error(result.payload))
        if detail:
            return detail + "（HTTP %d）" % result.status
        if result.payload is None and result.text.strip():
            return "返回了无法解析的响应"
        return "服务器返回 HTTP %d" % result.status

    def status(self, refresh: bool = True) -> Dict[str, Any]:
        """账号状态；网络/401/损坏文件都转成可读字段，绝不抛网络异常。"""
        with self._lock:
            state, corrupt = self._load_state()
            if corrupt:
                return self._public_not_connected(error=corrupt, ok=False)
            if state is None:
                return self._public_not_connected()
            if not refresh:
                return self._public_from_state(state, online=False)
            key = state["key"]
            try:
                result = self._request_json("GET", _PROFILE_PATH, token=key)
            except _TransportError as exc:
                return self._public_from_state(state, online=False,
                                               error=_scrub(str(exc), [key]))
            if result.status in (401, 403):
                clear_error = self._clear_state()
                return self._auth_expired_public(clear_error)
            if result.status != 200:
                detail = self._profile_failure_detail(result)
                return self._public_from_state(
                    state, online=False,
                    error=_scrub("无法连接 GX星云：" + detail, [key]),
                )
            payload = result.payload
            if payload is None:
                return self._public_from_state(
                    state, online=False,
                    error="无法连接 GX星云：返回了无法解析的响应（可能被网关拦截）",
                )
            if payload.get("ok") is False:
                detail = _localize_error(_api_error(payload)) or "GX星云返回了失败结果"
                return self._public_from_state(
                    state, online=False,
                    error=_scrub("无法连接 GX星云：" + detail, [key]),
                )
            if not payload or ("user" not in payload and "cor" not in payload
                               and payload.get("ok") is not True):
                return self._public_from_state(
                    state, online=False,
                    error="无法连接 GX星云：返回的账号资料不完整",
                )
            profile = _extract_profile(payload, state)
            raw_rates = payload.get("rates")
            new_state = {
                "key": key,
                "stored_key": state["stored_key"],
                "device": state.get("device") or "",
                "scope": state.get("scope") or "",
                "user": profile["user"],
                "cor": profile["cor"],
                "permissions": profile["permissions"],
                "features": profile["features"],
                "beta_free": profile["beta_free"],
                "rates": (_clean_mapping(raw_rates) if isinstance(raw_rates, dict)
                          else state.get("rates") or {}),
                "updated_at": time.time(),
                "base_url": self.base_url,
            }
            warning = ""
            try:
                self._save_state(new_state)
            except Exception as exc:  # noqa: BLE001 - 刷新成功但缓存写失败必须如实提示
                warning = "资料已刷新，但无法写入本地缓存：" + _os_detail(exc)
            return self._public_from_state(new_state, online=True, error=warning)

    # ------------------------------------------------------------------ login
    def login(self, login: str, password: str, code: str = "") -> Dict[str, Any]:
        """账号密码（+ 可选两步验证码）换 Cor Key；成功后用保护器写入本机。"""
        with self._lock:
            login_text = "" if login is None else str(login).strip()
            password_text = "" if password is None else str(password)
            code_text = "" if code is None else str(code).strip()
            if not login_text:
                raise AccountError("请输入账号（用户名或邮箱）", 400)
            if not password_text:
                raise AccountError("请输入密码", 400)
            body = {
                "login": login_text,
                "password": password_text,
                "code": code_text,
                "device": self.device,
            }
            try:
                result = self._request_json("POST", _LOGIN_PATH, body=body)
            except _TransportError as exc:
                raise AccountError(str(exc), 0) from None
            payload = result.payload if isinstance(result.payload, dict) else {}
            server_message = _api_error(payload)
            if _detect_2fa(payload, server_message):
                if code_text:
                    if server_message and _has_code_hint(server_message):
                        message = _localize_error(server_message)
                    else:
                        message = "验证码不正确或已过期，请重新输入"
                else:
                    message = "该账号已开启两步验证，请输入验证码后重试"
                raise AccountError(_scrub(message, [password_text]), result.status, need_2fa=True)
            if 200 <= result.status < 300:
                if result.payload is None:
                    raise AccountError("GX星云返回了无法解析的响应（可能被网关拦截）", 0)
                key_raw = payload.get("key")
                key = key_raw.strip() if isinstance(key_raw, str) else ""
                if payload.get("ok") is False or not key:
                    message = _localize_error(server_message) or "GX星云没有返回 Cor Key（论坛接口可能已更新）"
                    raise AccountError(_scrub(message, [password_text, key]),
                                       200 if server_message else 0)
                if any(ch.isspace() or ord(ch) < 32 or ord(ch) == 127 for ch in key):
                    raise AccountError("GX星云返回的 Cor Key 格式无效（包含空白或控制字符）", 0)
            elif result.status == 401:
                if _is_verify_message(server_message):
                    raise AccountError("邮箱尚未验证，请先查收验证邮件并完成验证后再登录", 401)
                if _is_restricted_message(server_message):
                    message = _localize_error(server_message) or "该账号已被限制登录，请联系 GX星云管理员"
                    raise AccountError(_scrub(message, [password_text]), 401)
                message = _localize_error(server_message)
                if any(k in message for k in ("账号或密码", "用户名不存在", "密码不正确")):
                    if "重新输入" not in message:
                        message += "，请检查后重新输入"
                    raise AccountError(_scrub(message, [password_text]), 401)
                raise AccountError("账号或密码不正确，请检查用户名/邮箱和密码后重新输入", 401)
            elif result.status == 403:
                message = _localize_error(server_message) or "登录被拒绝（HTTP 403）"
                if _is_verify_message(server_message):
                    message = "邮箱尚未验证，请先查收验证邮件并完成验证后再登录"
                raise AccountError(_scrub(message, [password_text]), 403)
            elif result.status == 429:
                raise AccountError("请求过于频繁，请稍后再试（HTTP 429）", 429)
            elif result.status >= 500:
                raise AccountError("GX星云服务器暂时不可用（HTTP %d），请稍后重试" % result.status,
                                   result.status)
            elif result.status in (400, 422):
                message = _localize_error(server_message) or "登录信息不符合要求，请检查后重试"
                raise AccountError(_scrub(message, [password_text]), result.status)
            else:
                message = _localize_error(server_message) or ("登录失败：HTTP %d" % result.status)
                raise AccountError(_scrub(message, [password_text]), result.status)

            profile = _extract_profile(payload, {})
            stored_key = self._protect_key(key)
            raw_rates = payload.get("rates")
            state = {
                "key": key,
                "stored_key": stored_key,
                "device": _to_text(payload.get("device")) or self.device,
                "scope": _to_text(payload.get("scope")) or "user",
                "user": profile["user"],
                "cor": profile["cor"],
                "permissions": profile["permissions"],
                "features": profile["features"],
                "beta_free": profile["beta_free"],
                "rates": _clean_mapping(raw_rates) if isinstance(raw_rates, dict) else {},
                "updated_at": time.time(),
                "base_url": self.base_url,
            }
            try:
                self._save_state(state)
            except Exception as exc:  # noqa: BLE001 - Key 已签发但落盘失败，必须明确报错
                raise AccountError(
                    "登录成功，但无法保存本地账号配置：%s；请重试，或到 GX星云 Cor 页面撤销本次登录。"
                    % _os_detail(exc), 0,
                ) from None
            return self._public_from_state(state, online=True)

    def link_device(self, code: str) -> Dict[str, Any]:
        """用凌美核心生成的一次性关联码登录：账号共享，本机仍拿到自己的 Cor Key。

        只在用户点击时调用一次；不保存关联码，不保存密码，不撤销凌美那把 Key。
        """
        with self._lock:
            code_text = "" if code is None else str(code).strip().upper()
            if not code_text:
                raise AccountError("请输入凌美核心生成的关联码", 400)
            body = {"code": code_text, "app": "ScoreH", "device": self.device}
            try:
                result = self._request_json("POST", _LINK_EXCHANGE_PATH, body=body)
            except _TransportError as exc:
                raise AccountError(str(exc), 0) from None
            payload = result.payload if isinstance(result.payload, dict) else {}
            server_message = _api_error(payload)
            key = str(payload.get("key") or "").strip() if isinstance(payload.get("key"), str) else ""
            if 200 <= result.status < 300 and payload.get("ok") is not False and key:
                if any(ch.isspace() or ord(ch) < 32 or ord(ch) == 127 for ch in key):
                    raise AccountError("GX星云返回的 Cor Key 格式无效（包含空白或控制字符）", 0)
                profile = _extract_profile(payload, {})
                stored_key = self._protect_key(key)
                raw_rates = payload.get("rates")
                state = {
                    "key": key,
                    "stored_key": stored_key,
                    "device": _to_text(payload.get("device")) or self.device,
                    "scope": _to_text(payload.get("scope")) or "user",
                    "user": profile["user"],
                    "cor": profile["cor"],
                    "permissions": profile["permissions"],
                    "features": profile["features"],
                    "beta_free": profile["beta_free"],
                    "rates": _clean_mapping(raw_rates) if isinstance(raw_rates, dict) else {},
                    "updated_at": time.time(),
                    "base_url": self.base_url,
                }
                try:
                    self._save_state(state)
                except Exception as exc:  # noqa: BLE001 - Key 已签发但落盘失败必须明确报错
                    raise AccountError(
                        "关联成功，但无法保存本地账号配置：%s；请重试，或到 GX星云 Cor 页面撤销本次关联。"
                        % _os_detail(exc), 0,
                    ) from None
                return self._public_from_state(state, online=True)
            if result.status == 429:
                raise AccountError("请求过于频繁，请稍后再试（HTTP 429）", 429)
            if result.status >= 500:
                raise AccountError("GX星云服务器暂时不可用（HTTP %d），请稍后重试" % result.status,
                                   result.status)
            message = _localize_error(server_message)
            if not message:
                message = ("关联码无效、已过期或已使用；请在凌美核心重新生成"
                           if result.status in (400, 404, 409, 410)
                           else "关联失败（HTTP %d）" % result.status)
            raise AccountError(_scrub(message, [code_text, key]), result.status)

    # ------------------------------------------------------------------ register
    def _build_register_opener(self):
        return urllib.request.build_opener(urllib.request.HTTPCookieProcessor(CookieJar()))

    def _open_register_page(self, opener) -> Tuple[str, str]:
        url = self.base_url + _REGISTER_PATH
        request = urllib.request.Request(
            url,
            headers={"Accept": "text/html,application/xhtml+xml", "User-Agent": _USER_AGENT},
            method="GET",
        )
        try:
            with opener.open(request, timeout=self.timeout) as response:
                final_url = str(response.geturl() or url)
                raw = response.read()
        except urllib.error.HTTPError as exc:
            scan = _HtmlScan(_read_error_body(exc).decode("utf-8", "replace"))
            message = _join_errors(scan.errors) or ("打不开 GX星云注册页：HTTP %d" % int(exc.code))
            raise AccountError(message, int(exc.code)) from None
        except (urllib.error.URLError, TimeoutError, OSError, http.client.HTTPException, ValueError) as exc:
            raise AccountError("无法连接 GX星云：" + _network_detail(exc, self.timeout), 0) from None
        return final_url, raw.decode("utf-8", "replace")

    def _submit_register(self, opener, fields: List[Tuple[str, str]]) -> Tuple[int, str, str]:
        url = self.base_url + _REGISTER_PATH
        data = urllib.parse.urlencode(fields, encoding="utf-8").encode("utf-8")
        request = urllib.request.Request(
            url,
            data=data,
            headers={
                "Accept": "text/html,application/xhtml+xml",
                "User-Agent": _USER_AGENT,
                "Content-Type": "application/x-www-form-urlencoded",
                "Referer": url,
            },
            method="POST",
        )
        try:
            with opener.open(request, timeout=self.timeout) as response:
                final_url = str(response.geturl() or url)
                status = int(getattr(response, "status", 200) or 200)
                raw = response.read()
        except urllib.error.HTTPError as exc:
            final_url = str(exc.geturl() or url)
            status = int(exc.code)
            raw = _read_error_body(exc)
        except (urllib.error.URLError, TimeoutError, OSError, http.client.HTTPException, ValueError) as exc:
            raise AccountError(
                "提交注册时连接中断，注册结果未知（%s）；请前往 GX星云登录确认，避免重复提交"
                % _network_detail(exc, self.timeout), 0,
            ) from None
        return status, final_url, raw.decode("utf-8", "replace")

    @staticmethod
    def _registration_failure(scan: _HtmlScan, status: int) -> str:
        payload = _try_json_object(scan.text)
        if payload is not None:
            message = _api_error(payload)
            if message:
                return _localize_error(message)
        if scan.structured_errors:
            return _join_errors(scan.structured_errors)
        if status >= 500:
            return "GX星云服务器暂时不可用（HTTP %d）" % status
        if status == 429:
            return "操作过于频繁，请稍后再试（HTTP 429）"
        if status in (404, 405):
            return "注册接口不可用（HTTP %d，GX星云可能已升级）" % status
        if scan.errors:
            return _join_errors(scan.errors)
        return "注册失败：HTTP %d" % status

    def register(self, username: str, email: str, password: str, password_confirm: str,
                 agree_terms: bool, agree_privacy: bool, agree_content: bool,
                 invite: str = "") -> Dict[str, Any]:
        """原生注册：GET 注册页取 CSRF/Cookie → POST 表单 → 同账号密码尝试自动登录。"""
        with self._lock:
            username_text = "" if username is None else str(username).strip()
            email_text = "" if email is None else str(email).strip()
            password_text = "" if password is None else str(password)
            confirm_text = "" if password_confirm is None else str(password_confirm)
            invite_text = "" if invite is None else str(invite).strip()
            if len(username_text) < 2 or len(username_text) > 20:
                raise AccountError("用户名长度需为 2-20 个字符", 400)
            if not re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]+", email_text):
                raise AccountError("请输入有效邮箱", 400)
            if (len(password_text) < 8 or not re.search(r"[A-Za-z]", password_text)
                    or not re.search(r"[0-9]", password_text)):
                raise AccountError("密码至少 8 位，且必须同时包含字母和数字", 400)
            if password_text != confirm_text:
                raise AccountError("两次输入的密码不一致", 400)
            if not (agree_terms and agree_privacy and agree_content):
                raise AccountError("请先同意 GX星云协议、隐私规则和内容规则", 400)

            opener = self._build_register_opener()
            page_url, page_html = self._open_register_page(opener)
            page = _HtmlScan(page_html)
            web_register_url = self.base_url + _REGISTER_PATH
            if _looks_closed(page.text):
                raise AccountError("GX星云当前未开放注册，请前往网页版查看：" + web_register_url, 400)
            if _captcha_required(page):
                raise AccountError("GX星云注册页要求验证码，请前往网页版注册：" + web_register_url, 400)
            token = _csrf_token(page)
            register_path = urllib.parse.urlsplit(web_register_url).path.rstrip("/")
            final_path = urllib.parse.urlsplit(page_url).path.rstrip("/")
            if not token:
                if final_path != register_path:
                    raise AccountError(
                        "GX星云注册页已重定向到 %s（当前可能未开放注册），请前往网页版查看"
                        % urllib.parse.urlsplit(page_url).path, 0,
                    )
                raise AccountError("注册页没有找到 CSRF token（GX星云可能升级了表单，或当前无法注册）", 0)
            if _invite_required(page) and not invite_text:
                raise AccountError("请填写邀请码（GX星云当前要求邀请注册）", 400)

            fields: List[Tuple[str, str]] = [("_token", token), ("website", "")]
            if invite_text:
                fields.append(("invite", invite_text))
            fields.extend([
                ("username", username_text),
                ("email", email_text),
                ("password", password_text),
                ("password_confirm", confirm_text),
                ("agree_terms", "1"),
                ("agree_privacy", "1"),
                ("agree_content", "1"),
            ])
            status, final_url, html = self._submit_register(opener, fields)
            scan = _HtmlScan(html)
            secrets_to_hide = [password_text, confirm_text]
            if status >= 400:
                message = self._registration_failure(scan, status)
                raise AccountError(_scrub(message, secrets_to_hide), status)
            json_error = _json_register_error(scan)
            if json_error:
                raise AccountError(_scrub(_localize_error(json_error), secrets_to_hide), 400)
            if scan.errors:
                raise AccountError(_scrub(_join_errors(scan.errors), secrets_to_hide), 400)
            success = _looks_successful(scan.text) or _json_register_success(scan)
            if not success:
                final_path = urllib.parse.urlsplit(final_url).path.rstrip("/")
                success = final_path != register_path
            if not success:
                raise AccountError(
                    "注册请求已提交，但论坛没有返回明确的成功或失败结果；请前往 GX星云登录确认，避免重复提交",
                    0,
                )

            needs_verify = not _explicitly_no_verify(scan.text)
            logged_in = False
            account: Optional[Dict[str, Any]] = None
            login_error = ""
            try:
                account = self.login(username_text, password_text)
                logged_in = True
            except AccountError as exc:
                login_error = _scrub(str(exc), secrets_to_hide)
            except Exception as exc:  # noqa: BLE001 - 自动登录失败不能推翻已确认的注册成功
                login_error = _scrub(_squash(str(exc)) or exc.__class__.__name__, secrets_to_hide)
            login_error = login_error[:300]
            if login_error and _says_verify(login_error):
                needs_verify = True
            if not logged_in:
                account = self.status(refresh=False)

            if needs_verify:
                message = "注册成功，请查收验证邮件并完成邮箱验证。"
            else:
                message = "注册成功。"
            if logged_in:
                if needs_verify:
                    message += "已自动登录，邮箱验证完成前部分功能可能受限。"
                else:
                    message += "已自动登录。"
            else:
                detail = login_error or "未返回原因"
                message += "自动登录未成功：" + detail + "。"
                if needs_verify:
                    message += "请先完成邮箱验证后再手动登录。"
            return {
                "ok": True,
                "registered": True,
                "username": username_text,
                "email": email_text,
                "needs_verify": bool(needs_verify),
                "logged_in": bool(logged_in),
                "message": message,
                "account": account,
            }

    # ------------------------------------------------------------------ logout
    def logout(self) -> Dict[str, Any]:
        """退出：有 Key 先尝试撤销；无论论坛端结果如何都清本地 Key，并如实告警。"""
        with self._lock:
            state, corrupt = self._load_state()
            revoked = False
            warning = ""
            if corrupt:
                warning = ("本地账号配置损坏，未能在论坛端撤销 Cor Key；已清除本地配置，"
                           "请到 GX星云 Cor 页面手动检查或撤销。")
            elif state and state.get("key"):
                key = state["key"]
                try:
                    result = self._request_json(
                        "POST", _REVOKE_PATH, body={}, token=key,
                        timeout=min(self.timeout, 5.0),
                    )
                except _TransportError as exc:
                    warning = "本地已退出，但论坛端撤销失败：" + _scrub(str(exc), [key])
                else:
                    if 200 <= result.status < 300:
                        payload = result.payload
                        failure = ""
                        if isinstance(payload, dict):
                            failure = _localize_error(_api_error(payload))
                        if isinstance(payload, dict) and (payload.get("ok") is False or failure):
                            warning = ("本地已退出，但论坛端撤销失败："
                                       + _scrub(failure or "GX星云返回了失败结果", [key])
                                       + "（可在 GX星云 Cor 页面手动撤销）")
                        else:
                            revoked = True
                    else:
                        if result.status == 401:
                            detail = "Cor Key 已失效（HTTP 401）"
                        else:
                            reason = _localize_error(_api_error(result.payload))
                            detail = (reason + "（HTTP %d）" % result.status) if reason else (
                                "HTTP %d" % result.status)
                        warning = ("本地已退出，但论坛端撤销失败："
                                   + _scrub(detail + "（可在 GX星云 Cor 页面手动撤销）", [key]))
            clear_error = self._clear_state()
            if clear_error:
                local_warning = "本地凭据清除失败：" + clear_error
                warning = (warning + "；" + local_warning) if warning else local_warning
                return {"ok": False, "connected": True, "revoked": revoked, "warning": warning}
            return {"ok": True, "connected": False, "revoked": revoked, "warning": warning}
