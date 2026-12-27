"""ScoreH 量化表与块几何。

权威来源：llama.cpp 生态的 gguf-py（参考引擎自带的副本
third_party/strata-gguf-py/gguf/quants.py）与 参考引擎的 quants.py，
两者逐位一致；tests/test_dequant.py 用真实模型张量验证。
改这里的语义必须重跑测试。
"""
from __future__ import annotations

import numpy as np

# ---- GGUF KV 值类型（参考引擎方言，权威 = control/tools/gguf_reader.py GGUF_META）----
# 注意：与上游 gguf-py 不同！string/array 被重映射到 8/9，u64/i64/f64 顺延到 10/11/12。
# 上游枚举（STRING=11, ARRAY=12）读这些文件会在第一个 KV 就错位。
KV_UINT8 = 0
KV_INT8 = 1
KV_UINT16 = 2
KV_INT16 = 3
KV_UINT32 = 4
KV_INT32 = 5
KV_FLOAT32 = 6
KV_BOOL = 7
KV_STRING = 8
KV_ARRAY = 9
KV_UINT64 = 10
KV_INT64 = 11
KV_FLOAT64 = 12

# ---- GGML 张量类型（ScoreH 支持的子集）----
T_F32 = 0
T_F16 = 1
T_Q8_0 = 8
T_IQ3_XXS = 18
T_Q4_K = 12
T_Q5_K = 13
T_Q6_K = 14
T_IQ4_NL = 20
T_IQ3_S = 21
T_IQ2_S = 22
T_IQ4_XS = 23
T_BF16 = 30
T_Q2_0 = 42  # 参考引擎私有 GSQ-RCO 2-bit（PyPI gguf-py 没有此类型）

TYPE_NAME = {
    T_F32: "F32", T_F16: "F16", T_Q8_0: "Q8_0", T_Q4_K: "Q4_K", T_Q5_K: "Q5_K",
    T_Q6_K: "Q6_K", T_IQ4_NL: "IQ4_NL", T_IQ3_S: "IQ3_S", T_IQ2_S: "IQ2_S",
    T_IQ3_XXS: "IQ3_XXS", T_IQ4_XS: "IQ4_XS", T_BF16: "BF16", T_Q2_0: "Q2_0",
}
NAME_TYPE = {v: k for k, v in TYPE_NAME.items()}

# 块几何：名字 -> (每块元素数, 每块字节数)。与 gguf-py GGML_QUANT_SIZES 一致
# （Q2_0 为 参考引擎扩展，几何出自 control/tools/gguf_reader.py BLOCK_GEOMETRY）。
BLOCK = {
    "F32": (1, 4), "F16": (1, 2), "BF16": (1, 2),
    "Q8_0": (32, 34), "Q4_K": (256, 144), "Q5_K": (256, 176), "Q6_K": (256, 210),
    "IQ4_NL": (32, 18), "IQ4_XS": (256, 136),
    "IQ3_XXS": (256, 98), "IQ3_S": (256, 110), "IQ2_S": (256, 82), "Q2_0": (64, 18),
}

# IQ4_NL / IQ4_XS 共用非线性码本（gguf-py IQ4_NL.kvalues，实测自 参考引擎表）
KVALUES_IQ4NL = np.array(
    [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113],
    dtype=np.int8,
)

# ---- ggml 标准网格/符号表（IQ3_XXS / IQ2_S 用；zlib+base64，解码见 _decode）----
# 来源：ggml imatrix 训练表（公有），经 参考引擎的量化表 转录，
# 与 vendored gguf-py quants.py 的 grid_hex 解码结果一致（tests 对拍背书）。

IQ3XXS_GRID_B64 = (
    "eNpFkzEOQzEIQxdGRkZGRkZm7n+sPpMv9UdW0jQBYxwzswAF3M0SrL/NAJ7M/Jlr1sAZCXQ4gIdbx7sYwMut+h9Eo4D7CxjA"
    "MyzBAm9m0BsXeYGSBuhgvUnoYiqrYu6CS3G+ON+cb/KCbuscqxnurxUYkLXms8c4H31RFh3RuGJI4wW+kFecGOtTkRFvIVa6"
    "raFNS1b7io9PAM/0KTCsYdHAGkR7gUEc32Z/CIFI9YSSOv4kPNEk1cRLiv6XWFShd2KKgYZSJ6EWoPmJrOt+0Z/g+tCaRgQy"
    "PeKqvvw1oUBnISNA9Q06Ws2+OrvsbaBldL1i7Sp/RauVaJY97H3Ni6+BGkWSASqNzVMbCiQE+wTTR6Noa7FHJ66TDePObpj5"
    "pEYiaiaGGLnhlKtOZoAFoItFFrPElYRhwASW4DcJuqDDEW+cNEWF2ukzFU4qOSDkgtRsNOwzGC4dIRw63PZj/4SidA0cBOHC"
    "xoTdkqPbU6YcVN0Ts8LIajOgRgbw0aBP/A4UvApH7HSRZr2iba/Deg2QWZ6hDP0aA0N4neHlRiUTM71YCKwEs0lSSJm6V6zX"
    "hheRZPYHxKhj+Q=="
)
IQ2S_GRID_B64 = (
    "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"
)
KSIGNS_IQ2XS_B64 = (
    "eNoBgAB//wCBggOEBQaHiAkKiwyNjg+QERKTFJWWFxiZmhucHR6foCEioySlpicoqaorrC0urzCxsjO0NTa3uDk6uzy9vj/A"
    "QULDRMXGR0jJykvMTU7PUNHSU9RVVtfYWVrbXN3eX2Dh4mPkZWbn6Glq62zt7m/wcXLzdPX2d3j5+nv8fX7/ZoM/wQ=="
)


IQ3S_GRID_B64 = (
    "eNpFlYuKxTAIRAkiIiL+/9/uGe1yKUPaNPU1o33vPQMOCsy7DQMOEvR3wECBCJ6TLVBggPFxyECzDwxDCeYzqMtBfsYN1Ock"
    "wAAL9kDi1HBawOec6+sC8wUSoIE5+66g/CXw5BkMMIINBTysApdZ4JcEPJ4DI5kADTLZL/bBNO+Gs3PJhuUbYCSdwIOkk31g"
    "XxEUYaqKTqSgQVAUyyKm4gh7zd6wcpk1dlmj+YR1ehlQlikmnHvQIILnYr+uoHZ0WH7FtSufFZiv2JRF6RppmdLBveFebg2T"
    "S4TdEW2tlQTm3Af7cRsiykXWcG6ONF0FBhCkJXARmW4Bqrhv9uaMqYJksVHq4rANIDHi4zlhtHke3qI6Konl3AuDxMIzwmiJ"
    "o9itC0wZh12AkI1Z7ot7b2JqfLBm811vAjC7FVLkBGcVrMkziSHWFZutOsSiGDjxKctcq0qe9wBJSVSSEaGuJLxOBqLfoXMF"
    "C3Ven3BFy9vs5Z1nrJWKSfoqgedXWEzksq8TuABo3Ceu2OjaB5Cg51wD6ECpmyz2ixQhEY6+OUTEFd59JKGkbRadInAkD2nJ"
    "PY1TI4UTFQ1EIvikibLwyTpqqMZXrzIpnFexttQusqm4X8MFgaHZDc6WaTHEG7tg7VovaDfC2FaKkVDUNv0TjLoU2YaUYJvR"
    "SoSmJVEo7bmGlgLFhi7SpXlPYG/Vg/utRCiy9SzhcRCfdGlxPwonV4yoZotmslR0UGck0IRCc/gqqsJK9JkVLQPDSqdZnpDR"
    "GvHMsobOdpBoaogA1EC1nyoECWSTOzrU9ppcjM5txQ1GjKuFShGrIYp7IEmGpjDSQTIp9UTcgIIm5M/9+E4pNZGSkUpFuEpC"
    "xDvEFAqf5IgBbm1yJ9ao0UjemwKo86KTAYY/JpnNsgXHxKNpS/TbmTuOdxBijTc8Y6z7DKphVcDSdLZVulgqtaJaTo0cvjIu"
    "pLpF1hSftxJATYFdZMQbDqis2GQaAEqBrSwiLU0gKZNFJ6lGr3hTAqZz0KNIaj5uu/HfezEi6eZGyRoZK3AU0KomVloXNeUc"
    "xUB6aKqRTMsB5eNt8o7IAGFisVpT/2UzgPirfEM+79e4w5566XezQ1+/ifWgIcUHiAVajMA11l1/mdH0bo0PjQd1QP03nBQY"
    "KzZqwl8GSiUlXyrxQ/n4gdC72zUK4Q/ZMDHN"
)


def _decode(b64: str) -> bytes:
    import base64
    import zlib
    return zlib.decompress(base64.b64decode(b64))


def iq3xxs_grid() -> np.ndarray:
    """(256, 4) uint8 value grid for IQ3_XXS."""
    return np.frombuffer(_decode(IQ3XXS_GRID_B64), dtype=np.uint8).reshape(256, 4)


def iq3s_grid() -> np.ndarray:
    """(512, 4) uint8 value grid for IQ3_S."""
    return np.frombuffer(_decode(IQ3S_GRID_B64), dtype=np.uint8).reshape(512, 4)


def iq2s_grid() -> np.ndarray:
    """(1024, 8) uint8 value grid for IQ2_S."""
    return np.frombuffer(_decode(IQ2S_GRID_B64), dtype=np.uint8).reshape(1024, 8)


def ksigns_iq2xs() -> np.ndarray:
    """128-byte sign table for the IQ2/IQ3 sign indices."""
    return np.frombuffer(_decode(KSIGNS_IQ2XS_B64), dtype=np.uint8)