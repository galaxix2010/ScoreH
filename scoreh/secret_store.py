# -*- coding: utf-8 -*-
"""ScoreH 本机凭据封装：Windows DPAPI（当前用户作用域）。

为什么不是明文：GX星云 Cor Key 等价于账号的长期凭证；DPAPI 让密文绑定当前
Windows 用户，换用户/换机器后解不开，避免 account.json 被备份、同步或误拷后
直接泄露 Key。

格式：``dpapi:v1:<base64(CryptProtectData)>``。
- 只支持 Windows；非 Windows 明确抛 SecretStoreError，绝不回退明文。
- 加密使用当前 Windows 用户 + ScoreH 固定 entropy，不另存主密钥。
"""
from __future__ import annotations

import base64
import ctypes
import os

PREFIX = "dpapi:v1:"
# 固定 entropy 绑定 ScoreH 的用途：同一 Windows 用户下的其他程序不能直接解本文件密文。
_ENTROPY = b"ScoreH/GX Cor Key/DPAPI/v1"
_DESCRIPTION = "ScoreH GX Cor Key"
# CRYPTPROTECT_UI_FORBIDDEN：后台调用不弹 Windows 提示框；不设 LOCAL_MACHINE，保持当前用户作用域。
_FLAGS = 0x1

_CRYPT32 = None
_KERNEL32 = None


class SecretStoreError(RuntimeError):
    """DPAPI 封装/解封失败；调用方不得因此回退明文。"""


class _DATA_BLOB(ctypes.Structure):
    _fields_ = [("cbData", ctypes.c_uint32),
                ("pbData", ctypes.POINTER(ctypes.c_byte))]


def is_protected(value: str) -> bool:
    """值是否是本模块生成的 ``dpapi:v1:`` 封装（纯字符串判断，不触碰 DPAPI）。"""
    return isinstance(value, str) and value.startswith(PREFIX)


def _api():
    global _CRYPT32, _KERNEL32
    if os.name != "nt":
        raise SecretStoreError("当前系统不是 Windows，无法使用 DPAPI 保护 Cor Key（拒绝明文回退）")
    if _CRYPT32 is not None and _KERNEL32 is not None:
        return _CRYPT32, _KERNEL32
    try:
        crypt32 = ctypes.WinDLL("crypt32", use_last_error=True)
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    except Exception as exc:  # noqa: BLE001 - 缺 DLL/权限时给出明确原因
        raise SecretStoreError(f"加载 Windows DPAPI 失败：{exc}") from exc
    crypt32.CryptProtectData.argtypes = [
        ctypes.POINTER(_DATA_BLOB), ctypes.c_wchar_p, ctypes.POINTER(_DATA_BLOB),
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32, ctypes.POINTER(_DATA_BLOB),
    ]
    crypt32.CryptProtectData.restype = ctypes.c_int
    crypt32.CryptUnprotectData.argtypes = [
        ctypes.POINTER(_DATA_BLOB), ctypes.c_void_p, ctypes.POINTER(_DATA_BLOB),
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32, ctypes.POINTER(_DATA_BLOB),
    ]
    crypt32.CryptUnprotectData.restype = ctypes.c_int
    kernel32.LocalFree.argtypes = [ctypes.c_void_p]
    kernel32.LocalFree.restype = ctypes.c_void_p
    _CRYPT32, _KERNEL32 = crypt32, kernel32
    return _CRYPT32, _KERNEL32


def _blob(data: bytes):
    buf = ctypes.create_string_buffer(data, len(data))
    return _DATA_BLOB(len(data), ctypes.cast(buf, ctypes.POINTER(ctypes.c_byte))), buf


def _last_error() -> str:
    code = ctypes.get_last_error()
    try:
        text = ctypes.FormatError(code).strip()
    except Exception:  # noqa: BLE001 - FormatError 不可用时仍要给出错误码
        text = ""
    return f"{text}（WinError {code}）" if text else f"WinError {code}"


def protect(text: str) -> str:
    """把明文封装为 ``dpapi:v1:...``；空串保持空串，已封装值原样返回。"""
    value = str(text or "")
    if not value:
        return ""
    if is_protected(value):
        return value
    crypt32, _ = _api()
    data = value.encode("utf-8")
    in_blob, in_buf = _blob(data)
    entropy_blob, entropy_buf = _blob(_ENTROPY)
    out = _DATA_BLOB()
    ok = crypt32.CryptProtectData(
        ctypes.byref(in_blob), _DESCRIPTION, ctypes.byref(entropy_blob),
        None, None, _FLAGS, ctypes.byref(out),
    )
    _ = (in_buf, entropy_buf)  # 调用返回前保持底层缓冲区存活
    if not ok:
        raise SecretStoreError("DPAPI 加密失败：" + _last_error())
    if not out.pbData:
        raise SecretStoreError("DPAPI 加密失败：系统没有返回密文")
    try:
        raw = ctypes.string_at(out.pbData, out.cbData)
    finally:
        _KERNEL32.LocalFree(ctypes.cast(out.pbData, ctypes.c_void_p))
    if not raw:
        raise SecretStoreError("DPAPI 加密失败：返回了空密文")
    return PREFIX + base64.b64encode(raw).decode("ascii")


def unprotect(value: str) -> str:
    """解开 ``dpapi:v1:...``；空串返回空串；非封装值明确报错（不回退明文）。"""
    text = str(value or "")
    if not text:
        return ""
    if not is_protected(text):
        raise SecretStoreError("Cor Key 不是 dpapi:v1: 封装格式（拒绝回退明文）")
    crypt32, _ = _api()
    try:
        raw = base64.b64decode(text[len(PREFIX):], validate=True)
    except Exception as exc:  # noqa: BLE001 - 任何 base64 错误都归为密文损坏
        raise SecretStoreError("DPAPI 封装格式损坏：不是有效的 base64 密文") from exc
    if not raw:
        raise SecretStoreError("DPAPI 封装格式损坏：密文为空")
    in_blob, in_buf = _blob(raw)
    entropy_blob, entropy_buf = _blob(_ENTROPY)
    out = _DATA_BLOB()
    ok = crypt32.CryptUnprotectData(
        ctypes.byref(in_blob), None, ctypes.byref(entropy_blob),
        None, None, _FLAGS, ctypes.byref(out),
    )
    _ = (in_buf, entropy_buf)
    if not ok:
        raise SecretStoreError(
            "DPAPI 解密失败（可能换了 Windows 用户/机器，或密文被篡改）：" + _last_error()
        )
    if not out.pbData:
        raise SecretStoreError("DPAPI 解密失败：系统没有返回明文")
    try:
        plain = ctypes.string_at(out.pbData, out.cbData)
    finally:
        _KERNEL32.LocalFree(ctypes.cast(out.pbData, ctypes.c_void_p))
    try:
        return plain.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise SecretStoreError("DPAPI 解密失败：明文不是有效的 UTF-8") from exc
