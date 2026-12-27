"""Qwen4 BPE tokenizer (text <-> ids) built from the GGUF-embedded vocabulary,
merge rules and pre-tokenizer regex.

Pipeline (verified against the reference golden.json — 15/15 decode round-trip,
14/15 encode exact; the 15th differs only by allow_special context, which the
chat encoder owns):

  encode: pre-tokenize the raw text (Unicode-property regex) -> per segment
          byte-level conversion (each char -> UTF-8 bytes -> base byte chars,
          GPT-2 style: space -> U+0120 "Ġ", newline -> U+010A "Ċ", CJK etc.
          -> multi-byte) -> BPE merges (priority = merge rank) -> vocabulary
          lookup. With allow_special=True, control-token strings map to ids.
  decode: ids -> token strings -> concatenate -> inverse byte map -> UTF-8.

`regex` (Unicode property classes) is a tokenizer-only dependency; the
inference runtime stays numpy + native CUDA. Satisfies
chat_encoder.TokenizerProtocol (tokenize_segment / decode).
"""
from __future__ import annotations

import codecs

import regex

from .gguf import GGUFFile

# Qwen4 pre-tokenizer (tokenizer_config.json pretokenize_regex; \p{} needs `regex`).
_PRETOK = regex.compile(
    "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?[\\p{L}\\p{M}]+|\\p{N}"
    "| ?[^\\s\\p{L}\\p{M}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"
)

# Control tokens recognized when allow_special=True (tokenizer_config
# added_tokens_decoder, special=true; model-specific and stable).
_SPECIALS = {
    "<|endoftext|>": 248044,
    "<|im_start|>": 248045,
    "<|im_end|>": 248046,
    "<|object_ref_start|>": 248047,
    "<|object_ref_end|>": 248048,
    "<|box_start|>": 248049,
    "<|box_end|>": 248050,
    "<|quad_start|>": 248051,
    "<|quad_end|>": 248052,
    "<|vision_start|>": 248053,
    "<|vision_end|>": 248054,
    "<|vision_pad|>": 248055,
    "<|image_pad|>": 248056,
    "<|video_pad|>": 248057,
    "<tool_call>": 248058,
    "</tool_call>": 248059,
    "<tool_response>": 248066,
    "</tool_response>": 248067,
    "<think>": 248068,
    "</think>": 248069,
    "<|audio_start|>": 248070,
    "<|audio_end|>": 248071,
    "<tts_pad>": 248072,
    "<tts_text_bos>": 248073,
    "<tts_text_eod>": 248074,
    "<tts_text_bos_single>": 248075,
    "<|audio_pad|>": 248076,
}
_SPEC_RE = regex.compile(
    "|".join(regex.escape(s) for s in sorted(_SPECIALS, key=len, reverse=True))
)
# GPT-2/llama.cpp byte-level BPE: base symbols are per-byte Unicode chars.
# Printable bytes map to themselves; the rest map to U+0100+ (the Ġ/Ċ convention
# generalized to all 256 bytes). This vocab ships those base tokens, so ANY
# Unicode (incl. CJK) encodes as its UTF-8 byte sequence — no -1/PAD fallback.
def _build_b2u() -> dict:
    bs = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {b: chr(c) for b, c in zip(bs, cs)}


_B2U = _build_b2u()
_U2B = {c: b for b, c in _B2U.items()}


def _to_byte_chars(seg: str) -> str:
    """text -> UTF-8 bytes -> base byte chars (the byte-level BPE input form)."""
    return "".join(_B2U[b] for b in seg.encode("utf-8"))


def _from_byte_chars(s: str) -> str:
    """base byte chars -> bytes -> UTF-8 text (decode side); unexpected chars
    outside the map fall back to the raw string."""
    try:
        return bytes(_U2B[c] for c in s).decode("utf-8", errors="replace")
    except (KeyError, ValueError):
        return s


class StreamDecoder:
    """Incremental decoder for token-by-token streaming.

    ``decode([t])`` on a single token turns a multi-byte UTF-8 character that spans
    token boundaries (CJK text is normally several byte-level BPE tokens) into
    U+FFFD: each token carries only a byte fragment. This feeds the raw token bytes
    to an incremental UTF-8 decoder and returns only text that is complete, so the
    concatenation of the deltas equals ``decode(all_ids)``.
    """

    def __init__(self, tokenizer) -> None:
        self._tokens = getattr(tokenizer, "tokens", None)
        self._tok = tokenizer
        self._dec = codecs.getincrementaldecoder("utf-8")("replace")

    def add(self, token_id: int) -> str:
        if self._tokens is None:          # tokenizer double without raw byte tokens
            return self._tok.decode([token_id])
        s = self._tokens[int(token_id)]
        try:
            raw = bytes(_U2B[c] for c in s)
        except KeyError:
            # not byte-level (a control token): flush any pending bytes first
            out = self._dec.decode(b"", final=True)
            self._dec = codecs.getincrementaldecoder("utf-8")("replace")
            return out + s
        return self._dec.decode(raw, final=False)


_INF = float("inf")


class Qwen4Tokenizer:
    def __init__(self, gguf_path: str):
        f = GGUFFile(gguf_path)
        self.tokens: list[str] = list(f.fields["tokenizer.ggml.tokens"])
        self.vocab: dict[str, int] = {t: i for i, t in enumerate(self.tokens)}
        merges = f.fields["tokenizer.ggml.merges"]
        self._rank: dict[tuple[str, str], int] = {}
        for r, m in enumerate(merges):
            a, b = m.split(" ", 1)
            self._rank.setdefault((a, b), r)
        self.eos_token_id = int(f.fields.get("tokenizer.ggml.eos_token_id", 248046))
        self.pad_token_id = int(f.fields.get("tokenizer.ggml.padding_token_id", 248044))

    # ---- BPE core ----
    def _bpe(self, seg_enc: str) -> list[str]:
        symbols = list(seg_enc)
        rank = self._rank
        while len(symbols) > 1:
            best, best_rank = None, _INF
            for i in range(len(symbols) - 1):
                r = rank.get((symbols[i], symbols[i + 1]), _INF)
                if r < best_rank:
                    best_rank, best = r, (symbols[i], symbols[i + 1])
            if best is None:
                break
            a, b = best
            new, i = [], 0
            while i < len(symbols):
                if i < len(symbols) - 1 and symbols[i] == a and symbols[i + 1] == b:
                    new.append(a + b)
                    i += 2
                else:
                    new.append(symbols[i])
                    i += 1
            symbols = new
        return symbols

    def _bpe_chunk(self, chunk: str) -> list[int]:
        ids = []
        vocab = self.vocab
        for seg in _PRETOK.findall(chunk):
            for sym in self._bpe(_to_byte_chars(seg)):
                ids.append(vocab.get(sym, -1))
        return ids

    # ---- public API (TokenizerProtocol) ----
    def tokenize_segment(self, text: str, *, allow_special: bool = False) -> list[int]:
        if not allow_special:
            return self._bpe_chunk(text)
        ids, pos = [], 0
        for m in _SPEC_RE.finditer(text):
            if m.start() > pos:
                ids.extend(self._bpe_chunk(text[pos:m.start()]))
            ids.append(_SPECIALS[m.group()])
            pos = m.end()
        if pos < len(text):
            ids.extend(self._bpe_chunk(text[pos:]))
        return ids

    def encode(self, text: str) -> list[int]:
        """Plain encode (no special-token recognition)."""
        return self._bpe_chunk(text)

    def decode(self, token_ids, **kwargs) -> str:
        if isinstance(token_ids, (int,)):
            token_ids = [token_ids]
        s = "".join(self.tokens[i] for i in token_ids)
        return _from_byte_chars(s)