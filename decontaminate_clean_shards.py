#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""Автономный очиститель (деконтаминатор) бинарных uint16-шардов корпуса Сибирь под стандарт 243-ФЗ / 152-ФЗ.

Работает строго READ-ONLY по исходному каталогу (`--src-root`, например `./data/shards_raw/fineweb2_hq_ru`)
и пишет очищенные, готовые к обучению копии в отдельный каталог (`--dst-root`, например
`./data/shards_clean_243fz/fineweb2_hq_ru`):

  - Обрабатывает ТОЛЬКО завершенные чанки, в которых уже записан `corpus-manifest.json`
    (никогда не мешает активному `wave3_fineweb2_hq.py` / `b2g_to_siberia_shards.py`).
  - Идемпотентен: пропускает уже готовые чанки в `--dst-root` с валидным `corpus-manifest.json`.
  - Для каждого документа в uint16-шарде (разделенного EOS_ID=1) применяет те же правила, что и
    `decontaminate_and_gate_shards.py`:
      1. Вырезает совпадения по 13-граммам и 8-граммам из `eval_decontam_bank.json`.
      2. Вырезает канонические MERA-канарейки (`MERA_TASK_CANARIES`).
      3. Вырезает документы с остаточными ПДн 152-ФЗ и секретами (`scan_pii_and_secrets`).
      4. Вырезает документы с битым UTF-8 (`\ufffd`).
  - При наличии `gcc` автоматически собирает встроенный C99-ускоритель SHA-256 (100% побайтовая
    эквивалентность Python-эталону, проверяется в `--self-test`), ускоряя проверку n-грамм в ~30-50x.
  - Пишет новые шарды (`<= 50M` токенов) атомарно во временный каталог с пересчетом SHA-256,
    `corpus-manifest.json` (схема `siberia.corpus-manifest/1`) и `decontam_clean_stats.json`.
"""
from __future__ import annotations

import argparse
import collections
import ctypes
import hashlib
import json
import multiprocessing as mp
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import decontaminate_and_gate_shards as gate  # noqa: E402

EOS_ID = gate.EOS_ID
VOCAB_SIZE = gate.VOCAB_SIZE
EXPECTED_TOK_SHA = gate.EXPECTED_TOK_SHA
RE_WORD = gate.RE_WORD
MERA_TASK_CANARIES = gate.MERA_TASK_CANARIES

# Встроенный C99 SHA-256 + O(1) open-addressing 10-byte hash tables (80 бит = 20 hex-символов)
_C_ACCEL_SRC = r"""
#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>

static const uint32_t K256[64] = {
  0x428a2f98u,0x71374491u,0xb5c0fbcfu,0xe9b5dba5u,0x3956c25bu,0x59f111f1u,0x923f82a4u,0xab1c5ed5u,
  0xd807aa98u,0x12835b01u,0x243185beu,0x550c7dc3u,0x72be5d74u,0x80deb1feu,0x9bdc06a7u,0xc19bf174u,
  0xe49b69c1u,0xefbe4786u,0x0fc19dc6u,0x240ca1ccu,0x2de92c6fu,0x4a7484aau,0x5cb0a9dcu,0x76f988dau,
  0x983e5152u,0xa831c66du,0xb00327c8u,0xbf597fc7u,0xc6e00bf3u,0xd5a79147u,0x06ca6351u,0x14292967u,
  0x27b70a85u,0x2e1b2138u,0x4d2c6dfcu,0x53380d13u,0x650a7354u,0x766a0abbu,0x81c2c92eu,0x92722c85u,
  0xa2bfe8a1u,0xa81a664bu,0xc24b8b70u,0xc76c51a3u,0xd192e819u,0xd6990624u,0xf40e3585u,0x106aa070u,
  0x19a4c116u,0x1e376c08u,0x2748774cu,0x34b0bcb5u,0x391c0cb3u,0x4ed8aa4au,0x5b9cca4fu,0x682e6ff3u,
  0x748f82eeu,0x78a5636fu,0x84c87814u,0x8cc70208u,0x90befffau,0xa4506cebu,0xbef9a3f7u,0xc67178f2u
};

static inline uint32_t rotr32(uint32_t x, int n) { return (x >> n) | (x << (32 - n)); }

static void sha256_transform(uint32_t s[8], const uint8_t b[64]) {
    uint32_t w[64];
    for (int i = 0; i < 16; ++i) {
        w[i] = ((uint32_t)b[4*i] << 24) | ((uint32_t)b[4*i+1] << 16)
             | ((uint32_t)b[4*i+2] << 8) | (uint32_t)b[4*i+3];
    }
    for (int i = 16; i < 64; ++i) {
        uint32_t s0 = rotr32(w[i-15], 7) ^ rotr32(w[i-15], 18) ^ (w[i-15] >> 3);
        uint32_t s1 = rotr32(w[i-2], 17) ^ rotr32(w[i-2], 19) ^ (w[i-2] >> 10);
        w[i] = w[i-16] + s0 + w[i-7] + s1;
    }
    uint32_t a=s[0], c_b=s[1], c=s[2], d=s[3], e=s[4], f=s[5], g=s[6], h=s[7];
    for (int i = 0; i < 64; ++i) {
        uint32_t S1 = rotr32(e, 6) ^ rotr32(e, 11) ^ rotr32(e, 25);
        uint32_t ch = (e & f) ^ ((~e) & g);
        uint32_t t1 = h + S1 + ch + K256[i] + w[i];
        uint32_t S0 = rotr32(a, 2) ^ rotr32(a, 13) ^ rotr32(a, 22);
        uint32_t maj = (a & c_b) ^ (a & c) ^ (c_b & c);
        uint32_t t2 = S0 + maj;
        h = g; g = f; f = e; e = d + t1;
        d = c; c = c_b; c_b = a; a = t1 + t2;
    }
    s[0]+=a; s[1]+=c_b; s[2]+=c; s[3]+=d; s[4]+=e; s[5]+=f; s[6]+=g; s[7]+=h;
}

static inline void sha256_prefix10(const uint8_t *data, size_t len, uint64_t *hi, uint16_t *lo) {
    uint32_t s[8] = {
        0x6a09e667u,0xbb67ae85u,0x3c6ef372u,0xa54ff53au,
        0x510e527fu,0x9b05688cu,0x1f83d9abu,0x5be0cd19u
    };
    size_t pos = 0;
    while (pos + 64 <= len) {
        sha256_transform(s, data + pos);
        pos += 64;
    }
    uint8_t blk[64];
    size_t rem = len - pos;
    if (rem > 0) memcpy(blk, data + pos, rem);
    blk[rem++] = 0x80;
    if (rem > 56) {
        memset(blk + rem, 0, 64 - rem);
        sha256_transform(s, blk);
        rem = 0;
    }
    memset(blk + rem, 0, 56 - rem);
    uint64_t bitlen = (uint64_t)len * 8u;
    for (int i = 0; i < 8; ++i) blk[56 + i] = (uint8_t)(bitlen >> (56 - 8*i));
    sha256_transform(s, blk);
    *hi = ((uint64_t)s[0] << 32) | (uint64_t)s[1];
    *lo = (uint16_t)(s[2] >> 16);
}

typedef struct {
    uint64_t hi;
    uint16_t lo;
    uint8_t  used;
    uint8_t  pad[5];
} Slot;

typedef struct {
    Slot  *slots;
    size_t mask;
    size_t count;
} HashTable;

static int ht_init(HashTable *ht, const uint8_t *keys10, size_t n) {
    if (n == 0) {
        ht->slots = NULL;
        ht->mask = 0;
        ht->count = 0;
        return 0;
    }
    size_t cap = 16;
    while (cap < n * 3) cap <<= 1;
    ht->slots = (Slot *)calloc(cap, sizeof(Slot));
    if (!ht->slots) return -1;
    ht->mask = cap - 1;
    ht->count = n;
    for (size_t i = 0; i < n; ++i) {
        const uint8_t *p = keys10 + i * 10;
        uint64_t hi = ((uint64_t)p[0] << 56) | ((uint64_t)p[1] << 48) | ((uint64_t)p[2] << 40)
                    | ((uint64_t)p[3] << 32) | ((uint64_t)p[4] << 24) | ((uint64_t)p[5] << 16)
                    | ((uint64_t)p[6] << 8)  |  (uint64_t)p[7];
        uint16_t lo = (uint16_t)(((uint16_t)p[8] << 8) | p[9]);
        size_t idx = (size_t)(hi ^ (hi >> 33)) & ht->mask;
        while (ht->slots[idx].used) {
            if (ht->slots[idx].hi == hi && ht->slots[idx].lo == lo) break;
            idx = (idx + 1) & ht->mask;
        }
        ht->slots[idx].hi = hi;
        ht->slots[idx].lo = lo;
        ht->slots[idx].used = 1;
    }
    return 0;
}

static inline int ht_has(const HashTable *ht, uint64_t hi, uint16_t lo) {
    if (!ht->slots) return 0;
    size_t idx = (size_t)(hi ^ (hi >> 33)) & ht->mask;
    while (ht->slots[idx].used) {
        if (ht->slots[idx].hi == hi && ht->slots[idx].lo == lo) return 1;
        idx = (idx + 1) & ht->mask;
    }
    return 0;
}

typedef struct {
    HashTable t13;
    HashTable t8;
} BankCtx;

void *bank_create(const uint8_t *k13, size_t n13, const uint8_t *k8, size_t n8) {
    BankCtx *ctx = (BankCtx *)calloc(1, sizeof(BankCtx));
    if (!ctx) return NULL;
    if (ht_init(&ctx->t13, k13, n13) != 0 || ht_init(&ctx->t8, k8, n8) != 0) {
        free(ctx->t13.slots);
        free(ctx->t8.slots);
        free(ctx);
        return NULL;
    }
    return ctx;
}

void bank_free(void *ptr) {
    if (!ptr) return;
    BankCtx *ctx = (BankCtx *)ptr;
    free(ctx->t13.slots);
    free(ctx->t8.slots);
    free(ctx);
}

/* Проверяет пакет документов (разделены '\n', слова внутри документа разделены одним ' ').
 * out_flags[d]: 0 = чистый, 1 = совпадение 13-граммы, 2 = совпадение 8-граммы. */
int bank_check_batch(
    const void *ptr,
    const uint8_t *buf,
    size_t buf_len,
    size_t n_docs,
    uint8_t *out_flags
) {
    const BankCtx *ctx = (const BankCtx *)ptr;
    if (!ctx || !out_flags) return -1;
    size_t cap_w = 4096;
    size_t *ws = (size_t *)malloc(cap_w * sizeof(size_t));
    size_t *we = (size_t *)malloc(cap_w * sizeof(size_t));
    if (!ws || !we) { free(ws); free(we); return -2; }

    size_t doc_idx = 0;
    size_t pos = 0;
    while (doc_idx < n_docs && pos <= buf_len) {
        size_t line_start = pos;
        while (pos < buf_len && buf[pos] != '\n') pos++;
        size_t line_end = pos;
        if (pos < buf_len && buf[pos] == '\n') pos++;

        size_t nw = 0;
        size_t p = line_start;
        while (p < line_end) {
            while (p < line_end && buf[p] == ' ') p++;
            if (p >= line_end) break;
            size_t s = p;
            while (p < line_end && buf[p] != ' ') p++;
            if (nw >= cap_w) {
                cap_w *= 2;
                size_t *nws = (size_t *)realloc(ws, cap_w * sizeof(size_t));
                size_t *nwe = (size_t *)realloc(we, cap_w * sizeof(size_t));
                if (!nws || !nwe) { free(nws ? nws : ws); free(nwe ? nwe : we); return -2; }
                ws = nws; we = nwe;
            }
            ws[nw] = s;
            we[nw] = p;
            nw++;
        }

        uint8_t flag = 0;
        if (ctx->t13.slots && nw >= 13) {
            for (size_t i = 0; i + 13 <= nw; ++i) {
                uint64_t hi; uint16_t lo;
                sha256_prefix10(buf + ws[i], we[i + 12] - ws[i], &hi, &lo);
                if (ht_has(&ctx->t13, hi, lo)) { flag = 1; break; }
            }
        }
        if (flag == 0 && ctx->t8.slots && nw >= 8) {
            for (size_t i = 0; i + 8 <= nw; ++i) {
                uint64_t hi; uint16_t lo;
                sha256_prefix10(buf + ws[i], we[i + 7] - ws[i], &hi, &lo);
                if (ht_has(&ctx->t8, hi, lo)) { flag = 2; break; }
            }
        }
        out_flags[doc_idx++] = flag;
    }

    free(ws);
    free(we);
    return (int)doc_idx;
}
"""


def compile_c_accel(cache_dir: Path | None = None) -> Path | None:
    """Компилирует встроенный C99-ускоритель при наличии gcc (Linux/POSIX)."""
    if os.name == "nt":
        return None
    gcc = shutil.which("gcc")
    if not gcc:
        return None
    src_hash = hashlib.sha256(_C_ACCEL_SRC.encode("utf-8")).hexdigest()[:12]
    cdir = cache_dir or Path(tempfile.gettempdir()) / "siberia_decontam_c"
    cdir.mkdir(parents=True, exist_ok=True)
    so_path = cdir / f"ngram_sha256_{src_hash}.so"
    if so_path.is_file():
        return so_path
    c_path = cdir / f"ngram_sha256_{src_hash}.c"
    tmp_so = cdir / f"ngram_sha256_{src_hash}.{os.getpid()}.so"
    c_path.write_text(_C_ACCEL_SRC, encoding="utf-8")
    r = subprocess.run(
        [gcc, "-O3", "-march=native", "-shared", "-fPIC", "-o", str(tmp_so), str(c_path)],
        capture_output=True,
        text=True,
    )
    if r.returncode != 0:
        # Фоллбек без -march=native на случай нестандартного CPU
        r = subprocess.run(
            [gcc, "-O3", "-shared", "-fPIC", "-o", str(tmp_so), str(c_path)],
            capture_output=True,
            text=True,
        )
    if r.returncode != 0:
        tmp_so.unlink(missing_ok=True)
        return None
    os.replace(tmp_so, so_path)
    return so_path


class NgramMatcher:
    """Единый интерфейс проверки 13-грамм и 8-грамм (C99-ускоритель или чистый Python)."""

    def __init__(self, hashes_13: list[str], hashes_8: list[str], so_path: Path | None = None):
        self.use_c = False
        self._lib = None
        self._ctx = None
        self._h13_py: frozenset[bytes] = frozenset()
        self._h8_py: frozenset[bytes] = frozenset()

        if so_path is not None and so_path.is_file():
            lib = ctypes.CDLL(str(so_path))
            lib.bank_create.argtypes = [ctypes.c_char_p, ctypes.c_size_t, ctypes.c_char_p, ctypes.c_size_t]
            lib.bank_create.restype = ctypes.c_void_p
            lib.bank_free.argtypes = [ctypes.c_void_p]
            lib.bank_free.restype = None
            lib.bank_check_batch.argtypes = [
                ctypes.c_void_p,
                ctypes.c_char_p,
                ctypes.c_size_t,
                ctypes.c_size_t,
                ctypes.POINTER(ctypes.c_uint8),
            ]
            lib.bank_check_batch.restype = ctypes.c_int

            b13 = b"".join(bytes.fromhex(h) for h in hashes_13 if len(h) == 20)
            b8 = b"".join(bytes.fromhex(h) for h in hashes_8 if len(h) == 20)
            ctx = lib.bank_create(b13, len(b13) // 10, b8, len(b8) // 10)
            if not ctx:
                raise RuntimeError("bank_create returned NULL")
            self._lib = lib
            self._ctx = ctx
            self.use_c = True
        else:
            self._h13_py = frozenset(bytes.fromhex(h) for h in hashes_13 if len(h) == 20)
            self._h8_py = frozenset(bytes.fromhex(h) for h in hashes_8 if len(h) == 20)

    def close(self) -> None:
        if self._lib is not None and self._ctx is not None:
            self._lib.bank_free(self._ctx)
            self._ctx = None

    def check_word_lines(self, word_lines: list[str]) -> list[int]:
        """Возвращает для каждой строки слов: 0=чисто, 1=13-грамма, 2=8-грамма."""
        n = len(word_lines)
        if n == 0:
            return []
        if self.use_c:
            payload = "\n".join(word_lines).encode("utf-8")
            out = (ctypes.c_uint8 * n)()
            rc = self._lib.bank_check_batch(self._ctx, payload, len(payload), n, out)
            if rc != n:
                raise RuntimeError(f"bank_check_batch failed: rc={rc} expected={n}")
            return list(out)
        # Чистый Python-эталон (100% эквивалентен gate.shingle_hashes)
        sha = hashlib.sha256
        h13 = self._h13_py
        h8 = self._h8_py
        res: list[int] = []
        for line in word_lines:
            words = line.split(" ") if line else []
            nw = len(words)
            flag = 0
            if h13 and nw >= 13:
                for i in range(nw - 12):
                    if sha(" ".join(words[i : i + 13]).encode("utf-8")).digest()[:10] in h13:
                        flag = 1
                        break
            if flag == 0 and h8 and nw >= 8:
                for i in range(nw - 7):
                    if sha(" ".join(words[i : i + 8]).encode("utf-8")).digest()[:10] in h8:
                        flag = 2
                        break
            res.append(flag)
        return res


# Глобальное состояние воркера (наследуется через fork на Linux или инициализируется явно)
_W_TOK: Tokenizer | None = None
_W_MATCHER: NgramMatcher | None = None


def _init_worker(tok_path_str: str, hashes_13: list[str], hashes_8: list[str], so_path_str: str | None) -> None:
    global _W_TOK, _W_MATCHER
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    _W_TOK = Tokenizer.from_file(tok_path_str)
    _W_MATCHER = NgramMatcher(hashes_13, hashes_8, Path(so_path_str) if so_path_str else None)


def _process_bin_file(args: tuple[str, str, int]) -> dict:
    """Читает 1 .bin шард (read-only) и пишет очищенные документы во временный файл .clean.bin."""
    src_bin_str, out_bin_str, batch_size = args
    t0 = time.time()
    src_bin = Path(src_bin_str)
    out_bin = Path(out_bin_str)
    tok = _W_TOK
    matcher = _W_MATCHER
    assert tok is not None and matcher is not None

    arr = np.memmap(src_bin, dtype=np.uint16, mode="r")
    eos_pos = np.flatnonzero(arr == EOS_ID)
    starts = np.concatenate(([0], eos_pos + 1))
    ends = np.concatenate((eos_pos, [arr.size]))
    n_total = len(starts)

    stats = {
        "src_file": src_bin.name,
        "tokens_in": int(arr.size),
        "tokens_out": 0,
        "docs_in": 0,
        "docs_kept": 0,
        "dropped_short": 0,
        "dropped_mojibake": 0,
        "dropped_mera": 0,
        "dropped_pii": 0,
        "dropped_13gram": 0,
        "dropped_8gram": 0,
        "pii_categories": collections.Counter(),
    }

    out_bin.parent.mkdir(parents=True, exist_ok=True)
    with out_bin.open("wb") as fh_out:
        i = 0
        while i < n_total:
            j = min(n_total, i + batch_size)
            doc_spans: list[tuple[int, int]] = []
            id_batch: list[list[int]] = []
            for k in range(i, j):
                s, e = int(starts[k]), int(ends[k])
                if e <= s:
                    continue
                stats["docs_in"] += 1
                if e - s < 4:
                    # Совпадает с порогом в gate (e - s < 4 пропускается гейтом, но лучше выкинуть мусорные 1-3 ток.)
                    stats["dropped_short"] += 1
                    continue
                doc_spans.append((s, e))
                id_batch.append(arr[s:e].tolist())

            if id_batch:
                texts = tok.decode_batch(id_batch)
                cand_spans: list[tuple[int, int]] = []
                cand_word_lines: list[str] = []

                for span, text in zip(doc_spans, texts):
                    if "\ufffd" in text:
                        stats["dropped_mojibake"] += 1
                        continue
                    low = text.lower()
                    if any(c in low for c in MERA_TASK_CANARIES):
                        stats["dropped_mera"] += 1
                        continue
                    pii = gate.scan_pii_and_secrets(text)
                    if pii:
                        stats["dropped_pii"] += 1
                        stats["pii_categories"].update(pii)
                        continue
                    words = RE_WORD.findall(low)
                    cand_spans.append(span)
                    cand_word_lines.append(" ".join(words))

                if cand_spans:
                    flags = matcher.check_word_lines(cand_word_lines)
                    keep_chunks: list[np.ndarray] = []
                    eos_arr = np.array([EOS_ID], dtype=np.uint16)
                    for (s, e), fl in zip(cand_spans, flags):
                        if fl == 1:
                            stats["dropped_13gram"] += 1
                        elif fl == 2:
                            stats["dropped_8gram"] += 1
                        else:
                            keep_chunks.append(arr[s:e])
                            keep_chunks.append(eos_arr)
                            stats["docs_kept"] += 1
                            stats["tokens_out"] += (e - s) + 1
                    if keep_chunks:
                        merged = np.concatenate(keep_chunks)
                        fh_out.write(merged.tobytes())
            i = j

    del arr
    stats["pii_categories"] = dict(stats["pii_categories"])
    stats["elapsed_sec"] = round(time.time() - t0, 2)
    return stats


def _repack_clean_bins(tmp_clean_bins: list[Path], out_dir: Path, max_tokens_per_shard: int = 50_000_000) -> tuple[list[dict], int]:
    """Переупаковывает очищенные временные .bin в ровные shard-XXXXX.bin <= 50M токенов с точным SHA-256."""
    shards_meta: list[dict] = []
    total_tokens = 0
    shard_idx = 0
    cur_tokens = 0
    cur_path = out_dir / f"shard-{shard_idx:05d}.bin"
    cur_fh = cur_path.open("wb")
    cur_hasher = hashlib.sha256()

    def _finish_shard() -> None:
        nonlocal cur_fh, cur_tokens, cur_hasher, cur_path, shard_idx
        cur_fh.close()
        if cur_tokens > 0:
            shards_meta.append({
                "path": cur_path.name,
                "n_tokens": cur_tokens,
                "sha256": cur_hasher.hexdigest(),
            })
            shard_idx += 1
        else:
            cur_path.unlink(missing_ok=True)
        cur_tokens = 0

    for tb in tmp_clean_bins:
        if not tb.is_file() or tb.stat().st_size == 0:
            continue
        arr = np.memmap(tb, dtype=np.uint16, mode="r")
        eos_pos = np.flatnonzero(arr == EOS_ID)
        # Режем строго по границе документа (EOS_ID), чтобы не разрывать документы между шардами
        pos = 0
        n_arr = int(arr.size)
        for ep in eos_pos:
            end = int(ep) + 1
            doc_len = end - pos
            if cur_tokens > 0 and cur_tokens + doc_len > max_tokens_per_shard:
                _finish_shard()
                cur_path = out_dir / f"shard-{shard_idx:05d}.bin"
                cur_fh = cur_path.open("wb")
                cur_hasher = hashlib.sha256()
            chunk_bytes = arr[pos:end].tobytes()
            cur_fh.write(chunk_bytes)
            cur_hasher.update(chunk_bytes)
            cur_tokens += doc_len
            total_tokens += doc_len
            pos = end
        del arr

    _finish_shard()
    return shards_meta, total_tokens


def clean_chunk_dir(
    src_chunk: Path,
    dst_chunk: Path,
    tok_path: Path,
    bank_path: Path,
    hashes_13: list[str],
    hashes_8: list[str],
    bank_sha256: str,
    so_path: Path | None,
    workers: int = 4,
    batch_size: int = 2000,
    max_tokens_per_shard: int = 50_000_000,
    force: bool = False,
) -> dict:
    """Идемпотентно и атомарно очищает один завершенный чанк (с corpus-manifest.json)."""
    t0 = time.time()
    src_manifest = src_chunk / "corpus-manifest.json"
    if not src_manifest.is_file():
        return {"chunk": src_chunk.name, "status": "SKIPPED_ACTIVE_NO_MANIFEST"}

    dst_manifest = dst_chunk / "corpus-manifest.json"
    if dst_manifest.is_file() and not force:
        return {"chunk": src_chunk.name, "status": "ALREADY_CLEAN_SKIPPED"}

    src_bins = sorted(src_chunk.glob("*.bin"))
    if not src_bins:
        return {"chunk": src_chunk.name, "status": "SKIPPED_NO_BINS"}

    # Читаем исходный манифест (для сохранения поля license, если задано)
    src_mf = {}
    try:
        src_mf = json.loads(src_manifest.read_text(encoding="utf-8"))
    except Exception:
        src_mf = {}

    tmp_dir = dst_chunk.parent / f".{dst_chunk.name}.tmp_clean_{os.getpid()}"
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    stage_dir = tmp_dir / "_stage"
    stage_dir.mkdir(parents=True, exist_ok=True)

    tasks = [(str(bf), str(stage_dir / f"clean_{bf.name}"), batch_size) for bf in src_bins]
    eff_workers = max(1, min(workers, len(tasks)))

    if eff_workers == 1:
        _init_worker(str(tok_path), hashes_13, hashes_8, str(so_path) if so_path else None)
        bin_stats = [_process_bin_file(t) for t in tasks]
        if _W_MATCHER is not None:
            _W_MATCHER.close()
    else:
        ctx = mp.get_context("fork") if hasattr(os, "fork") else mp.get_context("spawn")
        with ctx.Pool(
            processes=eff_workers,
            initializer=_init_worker,
            initargs=(str(tok_path), hashes_13, hashes_8, str(so_path) if so_path else None),
        ) as pool:
            bin_stats = pool.map(_process_bin_file, tasks)

    tmp_clean_bins = [Path(t[1]) for t in tasks]
    shards_meta, total_tokens = _repack_clean_bins(tmp_clean_bins, tmp_dir, max_tokens_per_shard=max_tokens_per_shard)
    shutil.rmtree(stage_dir, ignore_errors=True)

    agg = {
        "schema": "siberia.decontam-clean-stats/1",
        "ts_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "chunk": src_chunk.name,
        "src_dir": str(src_chunk),
        "dst_dir": str(dst_chunk),
        "c_accelerator": bool(so_path is not None and so_path.is_file()),
        "workers": eff_workers,
        "bank_sha256": bank_sha256,
        "tokens_in": sum(s["tokens_in"] for s in bin_stats),
        "tokens_out": total_tokens,
        "tokens_retention_pct": round(100.0 * total_tokens / max(1, sum(s["tokens_in"] for s in bin_stats)), 4),
        "docs_in": sum(s["docs_in"] for s in bin_stats),
        "docs_kept": sum(s["docs_kept"] for s in bin_stats),
        "dropped_short": sum(s["dropped_short"] for s in bin_stats),
        "dropped_mojibake": sum(s["dropped_mojibake"] for s in bin_stats),
        "dropped_mera": sum(s["dropped_mera"] for s in bin_stats),
        "dropped_pii": sum(s["dropped_pii"] for s in bin_stats),
        "dropped_13gram": sum(s["dropped_13gram"] for s in bin_stats),
        "dropped_8gram": sum(s["dropped_8gram"] for s in bin_stats),
        "pii_categories": {},
        "shards_out": len(shards_meta),
        "elapsed_sec": round(time.time() - t0, 2),
        "status": "CLEANED",
    }
    pii_tot: collections.Counter[str] = collections.Counter()
    for s in bin_stats:
        pii_tot.update(s["pii_categories"])
    agg["pii_categories"] = dict(pii_tot)

    manifest_out = {
        "schema": "siberia.corpus-manifest/1",
        "vocab": VOCAB_SIZE,
        "tokenizer_sha256": EXPECTED_TOK_SHA,
        "decontaminated_243fz": True,
        "decontam_bank_sha256": bank_sha256,
        "source_chunk": src_chunk.name,
        "tokens": total_tokens,
        "shards": shards_meta,
    }
    if src_mf.get("license"):
        manifest_out["license"] = src_mf["license"]

    (tmp_dir / "decontam_clean_stats.json").write_text(json.dumps(agg, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (tmp_dir / "corpus-manifest.json").write_text(json.dumps(manifest_out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    dst_chunk.parent.mkdir(parents=True, exist_ok=True)
    if dst_chunk.exists():
        shutil.rmtree(dst_chunk)
    os.replace(tmp_dir, dst_chunk)
    return agg


def run_self_test() -> int:
    tok_path = next(
        (
            p
            for p in (
                HERE.parent / "tokenizer" / "tokenizer.json",
                HERE / "tokenizer" / "tokenizer.json",
                Path("./config/tokenizer/tokenizer.json"),
            )
            if p.is_file()
        ),
        None,
    )
    assert tok_path is not None and tok_path.is_file(), "Не найден tokenizer.json для --self-test"
    tok = Tokenizer.from_file(str(tok_path))
    so_path = compile_c_accel()

    with tempfile.TemporaryDirectory(prefix="decontam_clean_st_") as td:
        tmp = Path(td)
        bank_path = tmp / "bank.json"
        eval_13 = "Эталонная проверочная фраза из тринадцати русских слов для строгого контроля утечек бенчмарка Сибирь."
        eval_8 = "Контрольный короткий тестовый вопрос о налоге на добавленную стоимость"
        gate.build_eval_bank(
            bank_path,
            extra_texts=[("MERA:synthetic_13", eval_13), ("SAFETY:synthetic_8", eval_8)],
        )
        bank = json.loads(bank_path.read_text(encoding="utf-8"))
        h13 = list((bank.get("hashes_13") or {}).keys())
        h8 = list((bank.get("hashes_8_short") or {}).keys())
        bank_sha = gate.sha256_file(bank_path)

        # Сверка 100% эквивалентности C99-ускорителя и Python-эталона
        test_lines = [
            " ".join(RE_WORD.findall("чистый деловой документ по закупкам инн 5402076457 и окпд2 62 01 29 000")),
            " ".join(RE_WORD.findall(eval_13.lower())),
            " ".join(RE_WORD.findall(eval_8.lower())),
            " ".join(RE_WORD.findall("короткая строка")),
        ]
        m_py = NgramMatcher(h13, h8, so_path=None)
        res_py = m_py.check_word_lines(test_lines)
        assert res_py == [0, 1, 2, 0], f"Python matcher mismatch: {res_py}"
        if so_path is not None:
            m_c = NgramMatcher(h13, h8, so_path=so_path)
            res_c = m_c.check_word_lines(test_lines)
            m_c.close()
            assert res_c == res_py, f"C vs Python parity mismatch: C={res_c} PY={res_py}"

        # Собираем синтетический грязный чанк: 4 чистых + 5 грязных документов
        rd_dir = tmp / "rd_only_non243fz"
        (rd_dir / "OpenFrontier-10K").mkdir(parents=True)
        (rd_dir / "OpenFrontier-10K" / "DO_NOT_MIX_243FZ_README.txt").write_text("DO NOT MIX\n", encoding="utf-8")

        src_root = tmp / "src_shards" / "fineweb2_hq_ru"
        src_ch0 = src_root / "chunk_0000"
        src_ch1 = src_root / "chunk_0001"  # активный без манифеста
        src_ch0.mkdir(parents=True)
        src_ch1.mkdir(parents=True)

        docs_dirty = [
            "Статья о распределенных базах данных и транзакционной согласованности для российских серверов.",
            f"Начало абзаца. {eval_13} Конец абзаца.",  # 13-грамма
            f"Вводный контекст: {eval_8} при работе на УСН.",  # 8-грамма
            "Пример из тестового набора ruOpenBookQA с четырьмя вариантами ответа.",  # MERA canary
            "Контакт ответственного лица: +7-913-555-44-33, СНИЛС 112-233-445 95.",  # ПДн 152-ФЗ
            "Битый текст с поврежденным символом кодировки \ufffd в середине документа.",  # mojibake
            "Закупка по 44-ФЗ на поставку отечественного программного обеспечения для заказчика ИНН 5402076457.",
            "Методика анализа технических заданий и проверки сроков исполнения государственного контракта.",
            "Инженерное руководство по настройке локального инференса языковых моделей на Linux без внешних API.",
        ]
        sh_sha = gate._write_uint16_shard(src_ch0 / "shard-00000.bin", tok, docs_dirty)
        (src_ch0 / "corpus-manifest.json").write_text(
            json.dumps({"schema": "siberia.corpus-manifest/1", "vocab": VOCAB_SIZE, "tokenizer_sha256": EXPECTED_TOK_SHA, "shards": [{"path": "shard-00000.bin", "sha256": sh_sha}]}),
            encoding="utf-8",
        )
        gate._write_uint16_shard(src_ch1 / "shard-00000.bin", tok, ["Активный чанк без манифеста."], age_sec=0)

        # Красный вход: независимый шлюз ОБЯЗАН заблокировать исходный грязный чанк
        r_before = gate.run_gate(src_root, tok_path, bank_path, rd_dir)
        assert r_before["overall_status"] == "BLOCKED", f"Expected BLOCKED before clean, got: {r_before}"

        # Запускаем очистку (chunk_0000 чистится, chunk_0001 пропускается как активный)
        dst_root = tmp / "clean_shards" / "fineweb2_hq_ru"
        st0 = clean_chunk_dir(src_ch0, dst_root / "chunk_0000", tok_path, bank_path, h13, h8, bank_sha, so_path, workers=1)
        st1 = clean_chunk_dir(src_ch1, dst_root / "chunk_0001", tok_path, bank_path, h13, h8, bank_sha, so_path, workers=1)
        assert st0["status"] == "CLEANED", f"chunk_0000 status={st0}"
        assert st1["status"] == "SKIPPED_ACTIVE_NO_MANIFEST", f"chunk_0001 not skipped: {st1}"
        assert st0["docs_kept"] == 4, f"Expected 4 clean docs, got {st0}"
        assert st0["dropped_13gram"] == 1 and st0["dropped_8gram"] == 1 and st0["dropped_mera"] == 1 and st0["dropped_pii"] == 1 and st0["dropped_mojibake"] == 1, f"Unexpected drop counters: {st0}"

        # Повторный вызов -> идемпотентный пропуск
        st0_again = clean_chunk_dir(src_ch0, dst_root / "chunk_0000", tok_path, bank_path, h13, h8, bank_sha, so_path, workers=1)
        assert st0_again["status"] == "ALREADY_CLEAN_SKIPPED", f"Idempotency failed: {st0_again}"

        # Зеленый выход: независимый шлюз на чистом Python ОБЯЗАН выдать PASS (0 нарушений)
        r_after = gate.run_gate(dst_root, tok_path, bank_path, rd_dir)
        assert r_after["overall_status"] == "PASS" and r_after["total_violations"] == 0, f"Gate failed on cleaned output: {r_after}"

        print(
            f"DECONTAM_CLEAN_SELF_TEST_PASS: c_accel={so_path is not None} "
            f"red_before=BLOCKED kept=4/9 dropped=(13g=1,8g=1,mera=1,pii=1,moji=1) "
            f"active_skipped=OK idempotent=OK green_gate_after=PASS (6/6)"
        )
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Очиститель (деконтаминатор) завершенных uint16-шардов под 243-ФЗ")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--src-root", type=Path, default=Path("./data/shards_raw/fineweb2_hq_ru"))
    ap.add_argument("--dst-root", type=Path, default=Path("./data/shards_clean_243fz/fineweb2_hq_ru"))
    ap.add_argument("--tokenizer", type=Path, default=Path("./config/tokenizer/tokenizer.json"))
    ap.add_argument("--bank", type=Path, default=Path("./config/eval_decontam_bank.json"))
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--batch-size", type=int, default=2000)
    ap.add_argument("--max-chunks", type=int, default=0, help="Ограничить число новых чанков за один запуск (0 = все)")
    ap.add_argument("--force", action="store_true", help="Пересобрать даже уже очищенные чанки")
    ap.add_argument("--no-c-accel", action="store_true", help="Отключить C99-ускоритель (использовать чистый Python)")
    ap.add_argument("--out", type=Path, default=Path("./logs/decontam_clean_report.json"))
    a = ap.parse_args()

    if a.self_test:
        return run_self_test()

    t_all = time.time()
    tok_sha = gate.sha256_file(a.tokenizer)
    if EXPECTED_TOK_SHA and tok_sha != EXPECTED_TOK_SHA:
        raise RuntimeError(f"SHA-256 токенизатора не совпал: {tok_sha} != {EXPECTED_TOK_SHA}")

    bank = json.loads(a.bank.read_text(encoding="utf-8"))
    hashes_13 = list((bank.get("hashes_13") or {}).keys())
    hashes_8 = list((bank.get("hashes_8_short") or {}).keys())
    bank_sha = gate.sha256_file(a.bank)
    so_path = None if a.no_c_accel else compile_c_accel(cache_dir=Path("./config/.c_cache"))

    print(
        f"[decontam-clean] start src={a.src_root} dst={a.dst_root} "
        f"bank=(13g={len(hashes_13)},8g={len(hashes_8)}) c_accel={so_path is not None} workers={a.workers}",
        flush=True,
    )

    chunk_dirs = sorted(p for p in a.src_root.iterdir() if p.is_dir() and p.name.startswith("chunk_"))
    results: list[dict] = []
    processed_new = 0

    for cd in chunk_dirs:
        dst_cd = a.dst_root / cd.name
        if not (cd / "corpus-manifest.json").is_file():
            results.append({"chunk": cd.name, "status": "SKIPPED_ACTIVE_NO_MANIFEST"})
            print(f"[decontam-clean] {cd.name}: SKIPPED (active, no corpus-manifest.json)", flush=True)
            continue
        if (dst_cd / "corpus-manifest.json").is_file() and not a.force:
            # Подтягиваем сохраненную статистику для полной сводки
            st_file = dst_cd / "decontam_clean_stats.json"
            if st_file.is_file():
                prev = json.loads(st_file.read_text(encoding="utf-8"))
                prev["status"] = "ALREADY_CLEAN_SKIPPED"
                results.append(prev)
            else:
                results.append({"chunk": cd.name, "status": "ALREADY_CLEAN_SKIPPED"})
            continue

        if a.max_chunks > 0 and processed_new >= a.max_chunks:
            break

        res = clean_chunk_dir(
            cd,
            dst_cd,
            a.tokenizer,
            a.bank,
            hashes_13,
            hashes_8,
            bank_sha,
            so_path,
            workers=a.workers,
            batch_size=a.batch_size,
            force=a.force,
        )
        results.append(res)
        processed_new += 1
        print(
            f"[decontam-clean] {cd.name}: CLEANED kept={res['docs_kept']}/{res['docs_in']} "
            f"tokens={res['tokens_out']:,}/{res['tokens_in']:,} ({res['tokens_retention_pct']:.2f}%) "
            f"drop=(13g={res['dropped_13gram']},8g={res['dropped_8gram']},mera={res['dropped_mera']},pii={res['dropped_pii']},moji={res['dropped_mojibake']}) "
            f"in {res['elapsed_sec']}s",
            flush=True,
        )

    summary = {
        "schema": "siberia.decontam-clean-report/1",
        "ts_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "src_root": str(a.src_root),
        "dst_root": str(a.dst_root),
        "c_accelerator": bool(so_path is not None and so_path.is_file()),
        "chunks_total_seen": len(chunk_dirs),
        "chunks_cleaned_now": sum(1 for r in results if r.get("status") == "CLEANED"),
        "chunks_already_clean": sum(1 for r in results if r.get("status") == "ALREADY_CLEAN_SKIPPED"),
        "chunks_active_skipped": sum(1 for r in results if r.get("status") == "SKIPPED_ACTIVE_NO_MANIFEST"),
        "tokens_in_all_clean": sum(int(r.get("tokens_in", 0)) for r in results if r.get("status") in ("CLEANED", "ALREADY_CLEAN_SKIPPED")),
        "tokens_out_all_clean": sum(int(r.get("tokens_out", 0)) for r in results if r.get("status") in ("CLEANED", "ALREADY_CLEAN_SKIPPED")),
        "docs_in_all_clean": sum(int(r.get("docs_in", 0)) for r in results if r.get("status") in ("CLEANED", "ALREADY_CLEAN_SKIPPED")),
        "docs_kept_all_clean": sum(int(r.get("docs_kept", 0)) for r in results if r.get("status") in ("CLEANED", "ALREADY_CLEAN_SKIPPED")),
        "dropped_13gram_total": sum(int(r.get("dropped_13gram", 0)) for r in results),
        "dropped_8gram_total": sum(int(r.get("dropped_8gram", 0)) for r in results),
        "dropped_mera_total": sum(int(r.get("dropped_mera", 0)) for r in results),
        "dropped_pii_total": sum(int(r.get("dropped_pii", 0)) for r in results),
        "dropped_mojibake_total": sum(int(r.get("dropped_mojibake", 0)) for r in results),
        "elapsed_total_sec": round(time.time() - t_all, 2),
        "chunks": results,
    }
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "chunks"}, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
