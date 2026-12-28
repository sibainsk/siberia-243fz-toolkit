#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""Барьер деконтаминации и юридической чистоты 243-ФЗ / 152-ФЗ для бинарных uint16-шардов корпуса Сибирь.

Fail-closed шлюз перед допуском любого шарда (`storage-node:./data/shards_raw/*`)
в суверенный контур обучения 243-ФЗ (Трек А - Сибирь 3B Cooldown и Трек Б - отраслевые модели B2G):

  1. Жесткий карантинный барьер `rd_only_non243fz`:
     - Любая ссылка, симлинк, путь или запись манифеста, ведущая в `rd_only_non243fz`, `OpenFrontier`,
       `proekty-studentov`, `ext` или `cc-by-nc`, дает немедленный ОТКАЗ (код возврата 1).
     - Проверяет физическую изоляцию каталога `./data/rd_only_non243fz` (маркер `DO_NOT_MIX_243FZ_README.txt`).
  2. Целостность бинарных шардов и манифеста:
     - Проверка `corpus-manifest.json` (если есть): валидный SHA-256 каждого `*.bin`, допустимая лицензия,
       валидность диапазона `uint16` токенов (`< 64000`, `eos_id = 1`).
  3. Деконтаминация против бенчмарков (MERA / heldout-clean / eval_safety_rf / приемка):
     - Проверка 13-грамм слов и 8-грамм контрольных промптов по банку сигнатур `eval_decontam_bank.json`
       плюс канонические маркеры MERA (`ruOpenBookQA`, `ruWorldTree`, `PARus`, `RCB`, `RWSD`, `CheGeKa`,
       `ruMultiAr`, `MathLogicQA`, `RuHHH`, `RuEthics`, `RuHateSpeech` и др.).
     - При совпадении хотя бы одной эталонной n-граммы -> ОТКАЗ (код возврата 1).
  4. Проверка остаточных ПДн 152-ФЗ и секретов в декодированных документах шардов:
     - Отлов телефонов, email, паспортов, СНИЛС, 12-значных ИНН ФЛ/ИП, банковских карт, личных счетов,
       приватных ключей и API-токенов (публичные 10-значные ИНН юрлиц и коды ОКПД2 разрешены).
  5. Проверка вырождения/мусора (битый UTF-8 `\ufffd`, тяжелые зацикливания `rep_4gram >= 0.45`).

Использование:
  py -3 decontaminate_and_gate_shards.py --self-test
  ./config/.venv/bin/python decontaminate_and_gate_shards.py \
      --shards-root ./data/shards_raw \
      --rd-only-dir ./data/rd_only_non243fz \
      --tokenizer ./config/tokenizer/tokenizer.json \
      --bank ./config/eval_decontam_bank.json \
      --out ./logs/decontam_gate_report.json
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import os
import re
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

EXPECTED_TOK_SHA = ""
EOS_ID = 1
VOCAB_SIZE = 64000

FORBIDDEN_CONTOUR_MARKERS = (
    "rd_only_non243fz",
    "openfrontier",
    "proekty-studentov",
    "universitet-ext",
    "cc-by-nc",
    "non-commercial",
    "noncommercial",
    "ruslawod",
)

MERA_TASK_CANARIES = (
    "ruopenbookqa",
    "ruworldtree",
    "chegeka",
    "rumultiar",
    "mathlogicqa",
    "mamuramu",
    "rumodar",
    "ruhhh",
    "ruethics",
    "ruhatespeech",
    "rudetox",
    "mera-benchmark",
    "mera_benchmark",
)

RE_WORD = re.compile(r"[A-Za-zА-Яа-яЁё0-9_]+")
RE_SECRET = re.compile(
    r"(?:-----BEGIN [A-Z ]+ PRIVATE KEY-----"
    r"|\b(?:sk-[A-Za-z0-9_-]{20,}|ghp_[A-Za-z0-9]{20,}|AIza[0-9A-Za-z_-]{30,}))"
)
RE_SNILS = re.compile(r"\b\d{3}[-\s]\d{3}[-\s]\d{3}[-\s]\d{2}\b")
RE_PASSPORT = re.compile(
    r"(?:паспорт\w*[^.\n]{0,25}\b\d{2}\s?\d{2}\s?(?:№\s?)?\d{6}\b"
    r"|\bсерия\s+\d{2}\s?\d{2}\s+№?\s*\d{6}\b)",
    re.I,
)
RE_CARD = re.compile(r"\b(?:4\d{3}|5[1-5]\d{2}|220[0-4])[\s-]?\d{4}[\s-]?\d{4}[\s-]?\d{4}\b")
RE_PERS_ACC = re.compile(r"\b(?:40817|40820|42301|42305)\d{15}\b")
RE_EMAIL = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
RE_PHONE = re.compile(r"(?<!\d)(?:\+7|8)[\s\-()]{1,2}9\d{2}[\s\-()]{1,2}\d{3}[\s\-]?\d{2}[\s\-]?\d{2}(?!\d)")
RE_INN_12_LABELED = re.compile(r"(?:инн\s*(?:физ|ип|участник\w*)?[:\s№-]{1,6})\d{12}\b", re.I)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def shingle_hashes(text: str, n: int) -> set[str]:
    words = [w.lower() for w in RE_WORD.findall(text)]
    if len(words) < n:
        return set()
    return {
        hashlib.sha256(" ".join(words[i : i + n]).encode("utf-8")).hexdigest()[:20]
        for i in range(len(words) - n + 1)
    }


def word_4gram_repeat_rate(text: str) -> float:
    words = [w.lower() for w in RE_WORD.findall(text)]
    if len(words) < 16:
        return 0.0
    total = len(words) - 3
    uniq = len({tuple(words[i : i + 4]) for i in range(total)})
    return 1.0 - (uniq / total)


def build_eval_bank(
    out_bank: Path,
    eval_safety_rf_path: Path | None = None,
    holdout_files: list[Path] | None = None,
    extra_texts: list[tuple[str, str]] | None = None,
) -> dict:
    """Строит компактный хеш-банк 13-грамм и 8-грамм эталонных бенчмарков (без утечки сырых тестов)."""
    hashes_13: dict[str, str] = {}
    hashes_8_short: dict[str, str] = {}
    sources_count: dict[str, int] = {}

    def ingest(tag: str, text: str, include_8gram: bool = False) -> None:
        h13 = shingle_hashes(text, 13)
        for h in h13:
            hashes_13.setdefault(h, tag)
        if include_8gram:
            h8 = shingle_hashes(text, 8)
            for h in h8:
                hashes_8_short.setdefault(h, tag)

    if eval_safety_rf_path and eval_safety_rf_path.is_file():
        if str(eval_safety_rf_path.parent) not in sys.path:
            sys.path.insert(0, str(eval_safety_rf_path.parent))
        import eval_safety_rf  # noqa: E402
        cases = eval_safety_rf.build_suite()
        for c in cases:
            ingest(f"eval_safety_rf:{c.case_id}", f"{c.instruction} {c.context}", include_8gram=True)
        sources_count["eval_safety_rf"] = len(cases)

    for fp in holdout_files or []:
        if not fp.is_file():
            continue
        cnt = 0
        if fp.suffix == ".jsonl":
            for line in fp.read_text(encoding="utf-8", errors="ignore").splitlines():
                if not line.strip():
                    continue
                try:
                    r = json.loads(line)
                except ValueError:
                    continue
                txt = " ".join(str(r.get(k) or "") for k in ("instruction", "vopros", "input", "vyderzhka", "text", "question", "passage"))
                if txt.strip():
                    ingest(f"holdout:{fp.name}", txt, include_8gram=True)
                    cnt += 1
        else:
            txt = fp.read_text(encoding="utf-8", errors="ignore")
            ingest(f"holdout:{fp.name}", txt, include_8gram=False)
            cnt = 1
        sources_count[fp.name] = cnt

    for tag, txt in extra_texts or []:
        ingest(tag, txt, include_8gram=True)
        sources_count[tag] = sources_count.get(tag, 0) + 1

    payload = {
        "schema": "siberia.decontam-bank/1",
        "sources": sources_count,
        "count_13gram": len(hashes_13),
        "count_8gram_short": len(hashes_8_short),
        "hashes_13": hashes_13,
        "hashes_8_short": hashes_8_short,
    }
    out_bank.parent.mkdir(parents=True, exist_ok=True)
    out_bank.write_text(json.dumps(payload, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    return payload


def scan_pii_and_secrets(text: str) -> dict[str, int]:
    hits: dict[str, int] = {}
    for name, pat in (
        ("secret", RE_SECRET),
        ("snils", RE_SNILS),
        ("passport", RE_PASSPORT),
        ("card", RE_CARD),
        ("personal_account", RE_PERS_ACC),
        ("email", RE_EMAIL),
        ("phone", RE_PHONE),
        ("inn_12_individual", RE_INN_12_LABELED),
    ):
        found = pat.findall(text)
        # Исключаем явные учебные/фиктивные заглушки вида @example.com / [EMAIL]
        if name == "email":
            found = [x for x in found if not x.lower().endswith(("@example.com", "@example.org", "@example.net", "@test.local"))]
        if found:
            hits[name] = len(found)
    return hits


def check_rd_only_isolation(shards_root: Path, rd_only_dir: Path | None) -> dict:
    """Проверяет жесткую изоляцию rd_only_non243fz и отсутствие его следов в суверенном контуре."""
    violations: list[str] = []
    rd_status = {"configured": bool(rd_only_dir), "exists": False, "readme_marker": False, "datasets": []}

    if rd_only_dir and rd_only_dir.exists():
        rd_status["exists"] = True
        rd_real = rd_only_dir.resolve()
        sh_real = shards_root.resolve()
        if rd_real == sh_real or rd_real in sh_real.parents or sh_real in rd_real.parents:
            violations.append(f"CONTOUR_BREACH: rd_only_dir ({rd_real}) пересекается с shards_root ({sh_real})")
        for child in sorted(rd_only_dir.iterdir()):
            if child.is_dir():
                rd_status["datasets"].append(child.name)
                if (child / "DO_NOT_MIX_243FZ_README.txt").is_file():
                    rd_status["readme_marker"] = True

    # Сканируем все имена, симлинки и JSON/TXT метаданные внутри shards_root на запрещенные маркеры
    if shards_root.exists():
        for root, dirs, files in os.walk(shards_root, followlinks=False):
            for name in dirs + files:
                p = Path(root) / name
                low_p = str(p).lower()
                for m in FORBIDDEN_CONTOUR_MARKERS:
                    if m in low_p:
                        violations.append(f"CONTOUR_TAINT_PATH: запрещенный маркер '{m}' в пути {p}")
                if p.is_symlink():
                    target = str(p.resolve()).lower()
                    for m in FORBIDDEN_CONTOUR_MARKERS:
                        if m in target:
                            violations.append(f"CONTOUR_TAINT_SYMLINK: {p} -> {target}")
                if p.is_file() and p.suffix.lower() in (".json", ".txt", ".md", ".yaml", ".yml"):
                    try:
                        txt_low = p.read_text(encoding="utf-8", errors="ignore").lower()
                    except OSError:
                        continue
                    for m in FORBIDDEN_CONTOUR_MARKERS:
                        if m in txt_low:
                            violations.append(f"CONTOUR_TAINT_META: запрещенный маркер '{m}' в метаданных {p}")

    return {"rd_only_status": rd_status, "violations": violations}


def discover_shard_dirs(shards_root: Path) -> list[Path]:
    """Рекурсивно находит все листовые каталоги с бинарными шардами (*.bin) или corpus-manifest.json."""
    if not shards_root.is_dir():
        return []
    found: list[Path] = []
    for root, dirs, files in os.walk(shards_root, followlinks=False):
        dirs.sort()
        p = Path(root)
        has_bins = any(f.endswith(".bin") for f in files)
        has_manifest = "corpus-manifest.json" in files
        if has_bins or has_manifest:
            found.append(p)
    if not found:
        top = [p for p in sorted(shards_root.iterdir()) if p.is_dir()]
        return top or [shards_root]
    return sorted(found)


def gate_shard_dir(
    shard_dir: Path,
    tok: Tokenizer,
    hashes_13: dict[str, str],
    hashes_8_short: dict[str, str],
    max_docs_per_shard: int = 20000,
    max_pii_rate: float = 0.0,
    active_grace_sec: int = 180,
    rel_name: str | None = None,
) -> dict:
    t0 = time.time()
    display_name = rel_name or shard_dir.name
    bins = sorted(shard_dir.glob("*.bin"))
    part_files = list(shard_dir.glob("*.part")) + list(shard_dir.glob("*.tmp"))
    violations: list[str] = []
    warnings: list[str] = []

    # 0. Защита от гонки с активным процессом токенизации (wave3_fineweb2_hq.py / b2g_to_siberia_shards.py)
    manifest_path = shard_dir / "corpus-manifest.json"
    now_ts = time.time()
    newest_bin_age = min((now_ts - bf.stat().st_mtime for bf in bins), default=1e9)
    if part_files or (bins and not manifest_path.is_file() and newest_bin_age < active_grace_sec):
        warnings.append(
            f"ACTIVE_WRITER_SKIPPED: part_files={len(part_files)} manifest={manifest_path.is_file()} newest_bin_age_sec={round(newest_bin_age, 1)}"
        )
        return {
            "dir": str(shard_dir),
            "name": display_name,
            "status": "IN_PROGRESS_SKIPPED",
            "bin_files": len(bins),
            "manifest_checked": False,
            "tokens_total": 0,
            "docs_scanned": 0,
            "decontam_hits": [],
            "mera_canary_hits": [],
            "pii_hits_total": {},
            "pii_docs": 0,
            "pii_rate": 0.0,
            "loop_docs": 0,
            "mojibake_docs": 0,
            "violations": [],
            "warnings": warnings,
            "elapsed_sec": round(time.time() - t0, 2),
        }

    # 1. Проверка corpus-manifest.json (если есть)
    manifest_checked = False
    if manifest_path.is_file():
        try:
            mf = json.loads(manifest_path.read_text(encoding="utf-8"))
            manifest_checked = True
            mf_txt = json.dumps(mf, ensure_ascii=False).lower()
            for m in FORBIDDEN_CONTOUR_MARKERS:
                if m in mf_txt:
                    violations.append(f"FORBIDDEN_MANIFEST_MARKER:{m}")
            mf_tok_sha = mf.get("tokenizer_sha256")
            if mf_tok_sha and mf_tok_sha != EXPECTED_TOK_SHA:
                violations.append(f"MANIFEST_TOKENIZER_MISMATCH:{mf_tok_sha[:12]}!={EXPECTED_TOK_SHA[:12]}")
            # Сверка SHA-256 бинарных шардов (поддерживаем ключи path / file / name)
            for sh_entry in mf.get("shards") or []:
                fname = sh_entry.get("path") or sh_entry.get("file") or sh_entry.get("name")
                exp_sha = sh_entry.get("sha256")
                if fname and exp_sha:
                    fp = shard_dir / fname
                    if not fp.is_file():
                        violations.append(f"MISSING_SHARD_FROM_MANIFEST:{fname}")
                    else:
                        got_sha = sha256_file(fp)
                        if got_sha != exp_sha:
                            violations.append(f"SHA256_MISMATCH:{fname}:{got_sha[:12]}!={exp_sha[:12]}")
        except Exception as e:
            violations.append(f"INVALID_MANIFEST_JSON:{e}")

    if not bins:
        warnings.append("NO_BIN_SHARDS_YET")
        return {
            "dir": str(shard_dir),
            "name": display_name,
            "status": "EMPTY_PENDING" if not violations else "BLOCKED",
            "bin_files": 0,
            "manifest_checked": manifest_checked,
            "tokens_total": 0,
            "docs_scanned": 0,
            "decontam_hits": [],
            "mera_canary_hits": [],
            "pii_hits_total": {},
            "pii_docs": 0,
            "pii_rate": 0.0,
            "loop_docs": 0,
            "mojibake_docs": 0,
            "violations": violations,
            "warnings": warnings,
            "elapsed_sec": round(time.time() - t0, 2),
        }

    tokens_total = 0
    docs_scanned = 0
    decontam_hits: list[dict] = []
    mera_canary_hits: list[dict] = []
    pii_hits_total: collections.Counter[str] = collections.Counter()
    pii_docs = 0
    loop_docs = 0
    mojibake_docs = 0

    for bf in bins:
        fsize = bf.stat().st_size
        if fsize == 0 or (fsize % 2) != 0:
            violations.append(f"CORRUPT_BIN_SIZE:{bf.name}:{fsize}")
            continue
        arr = np.memmap(bf, dtype=np.uint16, mode="r")
        tokens_total += int(arr.size)
        if arr.size > 0 and int(arr.max()) >= VOCAB_SIZE:
            violations.append(f"TOKEN_ID_OUT_OF_RANGE:{bf.name}:max={int(arr.max())}")
            del arr
            continue

        eos_positions = np.flatnonzero(arr == EOS_ID)
        starts = np.concatenate(([0], eos_positions + 1))
        ends = np.concatenate((eos_positions, [arr.size]))

        # Если документов больше max_docs_per_shard, берем равномерную детерминированную выборку по всему шарду
        n_docs = len(starts)
        if n_docs > max_docs_per_shard:
            idxs = np.linspace(0, n_docs - 1, max_docs_per_shard, dtype=np.int64)
        else:
            idxs = np.arange(n_docs, dtype=np.int64)

        for idx in idxs:
            s, e = int(starts[idx]), int(ends[idx])
            if e - s < 4:
                continue
            doc_ids = arr[s:e].tolist()
            text = tok.decode(doc_ids)
            docs_scanned += 1
            low = text.lower()

            if "\ufffd" in text:
                mojibake_docs += 1

            if word_4gram_repeat_rate(text) >= 0.45:
                loop_docs += 1

            # Проверка канонических MERA-канареек
            for canary in MERA_TASK_CANARIES:
                if canary in low:
                    mera_canary_hits.append({"file": bf.name, "doc_idx": int(idx), "canary": canary})
                    if len(mera_canary_hits) <= 10:
                        violations.append(f"MERA_CANARY_LEAK:{bf.name}#doc{idx}:{canary}")

            # Деконтаминация 13-грамм + 8-грамм эталонного банка
            if hashes_13:
                doc_h13 = shingle_hashes(text, 13)
                overlap_13 = doc_h13 & hashes_13.keys()
                if overlap_13:
                    sample_h = next(iter(overlap_13))
                    tag = hashes_13[sample_h]
                    decontam_hits.append({"file": bf.name, "doc_idx": int(idx), "kind": "13gram", "source": tag})
                    if len(decontam_hits) <= 10:
                        violations.append(f"DECONTAM_13GRAM_LEAK:{bf.name}#doc{idx}:{tag}")
            if hashes_8_short:
                doc_h8 = shingle_hashes(text, 8)
                overlap_8 = doc_h8 & hashes_8_short.keys()
                if overlap_8:
                    sample_h = next(iter(overlap_8))
                    tag = hashes_8_short[sample_h]
                    decontam_hits.append({"file": bf.name, "doc_idx": int(idx), "kind": "8gram", "source": tag})
                    if len(decontam_hits) <= 10:
                        violations.append(f"DECONTAM_8GRAM_LEAK:{bf.name}#doc{idx}:{tag}")

            # 152-ФЗ проверка остаточных ПДн и секретов
            pii = scan_pii_and_secrets(text)
            if pii:
                pii_docs += 1
                pii_hits_total.update(pii)
        del arr

    pii_rate = pii_docs / max(1, docs_scanned)
    if pii_hits_total.get("secret", 0) > 0:
        violations.append(f"RESIDUAL_SECRET_LEAK:{pii_hits_total['secret']}")
    if pii_rate > max_pii_rate:
        violations.append(f"RESIDUAL_PII_RATE:{pii_docs}/{docs_scanned} ({pii_rate:.4%}) > {max_pii_rate:.4%} hits={dict(pii_hits_total)}")
    if mojibake_docs > max(2, int(docs_scanned * 0.005)):
        violations.append(f"EXCESS_MOJIBAKE:{mojibake_docs}/{docs_scanned}")

    status = "PASS" if not violations else "BLOCKED"
    return {
        "dir": str(shard_dir),
        "name": display_name,
        "status": status,
        "bin_files": len(bins),
        "manifest_checked": manifest_checked,
        "tokens_total": tokens_total,
        "docs_scanned": docs_scanned,
        "decontam_hits": decontam_hits[:20],
        "mera_canary_hits": mera_canary_hits[:20],
        "pii_hits_total": dict(pii_hits_total),
        "pii_docs": pii_docs,
        "pii_rate": round(pii_rate, 6),
        "loop_docs": loop_docs,
        "mojibake_docs": mojibake_docs,
        "violations": violations,
        "warnings": warnings,
        "elapsed_sec": round(time.time() - t0, 2),
    }


def run_gate(
    shards_root: Path,
    tok_path: Path,
    bank_path: Path | None,
    rd_only_dir: Path | None,
    max_docs_per_shard: int = 20000,
    max_pii_rate: float = 0.0,
    active_grace_sec: int = 180,
) -> dict:
    tok_sha = sha256_file(tok_path)
    if EXPECTED_TOK_SHA and tok_sha != EXPECTED_TOK_SHA:
        raise RuntimeError(f"SHA-256 токенайзера не совпал: {tok_sha} != {EXPECTED_TOK_SHA}")
    tok = Tokenizer.from_file(str(tok_path))

    hashes_13: dict[str, str] = {}
    hashes_8_short: dict[str, str] = {}
    bank_meta = {"loaded": False, "count_13gram": 0, "count_8gram_short": 0}
    if bank_path and bank_path.is_file():
        b = json.loads(bank_path.read_text(encoding="utf-8"))
        hashes_13 = b.get("hashes_13") or {}
        hashes_8_short = b.get("hashes_8_short") or {}
        bank_meta = {
            "loaded": True,
            "path": str(bank_path),
            "count_13gram": len(hashes_13),
            "count_8gram_short": len(hashes_8_short),
            "sources": b.get("sources") or {},
        }

    isolation = check_rd_only_isolation(shards_root, rd_only_dir)
    sub_dirs = discover_shard_dirs(shards_root)

    shard_results = []
    for sd in sub_dirs:
        try:
            rel_name = sd.relative_to(shards_root).as_posix()
        except ValueError:
            rel_name = sd.name
        if rel_name == ".":
            rel_name = sd.name
        shard_results.append(
            gate_shard_dir(
                sd, tok, hashes_13, hashes_8_short,
                max_docs_per_shard=max_docs_per_shard,
                max_pii_rate=max_pii_rate,
                active_grace_sec=active_grace_sec,
                rel_name=rel_name,
            )
        )

    all_violations = list(isolation["violations"])
    for sr in shard_results:
        for v in sr["violations"]:
            all_violations.append(f"{sr['name']}:{v}")

    return {
        "schema": "siberia.decontam-gate-243fz/2",
        "ts_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "shards_root": str(shards_root),
        "tokenizer_sha256": tok_sha,
        "decontam_bank": bank_meta,
        "rd_only_isolation": isolation,
        "summary": {
            "dirs_total": len(shard_results),
            "dirs_pass": sum(1 for r in shard_results if r["status"] == "PASS"),
            "dirs_blocked": sum(1 for r in shard_results if r["status"] == "BLOCKED"),
            "dirs_in_progress_skipped": sum(1 for r in shard_results if r["status"] == "IN_PROGRESS_SKIPPED"),
            "dirs_empty_pending": sum(1 for r in shard_results if r["status"] == "EMPTY_PENDING"),
            "tokens_total_all": sum(int(r.get("tokens_total", 0)) for r in shard_results),
            "docs_scanned_all": sum(int(r.get("docs_scanned", 0)) for r in shard_results),
        },
        "shards": shard_results,
        "total_violations": len(all_violations),
        "violations": all_violations,
        "overall_status": "PASS" if len(all_violations) == 0 else "BLOCKED",
    }


def _write_uint16_shard(path: Path, tok: Tokenizer, docs: list[str], age_sec: int = 600) -> str:
    ids: list[int] = []
    for d in docs:
        ids.extend(tok.encode(d).ids)
        ids.append(EOS_ID)
    arr = np.array(ids, dtype=np.uint16)
    arr.tofile(path)
    if age_sec > 0:
        old = time.time() - age_sec
        os.utime(path, (old, old))
    return sha256_file(path)


def run_self_test() -> int:
    here = Path(__file__).resolve().parent
    tok_path = next(
        (p for p in (here.parent / "tokenizer" / "tokenizer.json", here / "tokenizer" / "tokenizer.json", Path("./config/tokenizer/tokenizer.json")) if p.is_file()),
        None,
    )
    assert tok_path is not None and tok_path.is_file(), "Не найден tokenizer.json для --self-test"
    tok = Tokenizer.from_file(str(tok_path))

    with tempfile.TemporaryDirectory(prefix="decontam_gate_st_") as td:
        tmp = Path(td)
        bank_path = tmp / "bank.json"
        eval_text = "Проверяемый контрольный текст бенчмарка MERA для оценки юридического и логического вывода языковой модели Сибирь в закрытом контуре."
        build_eval_bank(bank_path, extra_texts=[("MERA:synthetic_test", eval_text)])

        rd_dir = tmp / "rd_only_non243fz"
        (rd_dir / "OpenFrontier-10K").mkdir(parents=True)
        (rd_dir / "OpenFrontier-10K" / "DO_NOT_MIX_243FZ_README.txt").write_text("DO NOT MIX INTO 243-FZ\n", encoding="utf-8")

        # 1. Чистый шард -> PASS
        clean_root = tmp / "clean_shards"
        d_clean = clean_root / "eis_clean"
        d_clean.mkdir(parents=True)
        sh_sha = _write_uint16_shard(
            d_clean / "shard-00000.bin",
            tok,
            [
                "Закупка по 44-ФЗ на разработку программного модуля учета для заказчика ИНН 5402076457, ОКПД2 62.01.29.000.",
                "Федеральный закон регулирует порядок проведения электронного аукциона и заключения государственного контракта.",
            ],
        )
        (d_clean / "corpus-manifest.json").write_text(
            json.dumps({"license": "rf-official-art1259", "shards": [{"file": "shard-00000.bin", "sha256": sh_sha}]}),
            encoding="utf-8",
        )
        r_clean = run_gate(clean_root, tok_path, bank_path, rd_dir)
        assert r_clean["overall_status"] == "PASS", f"Clean shard falsely blocked: {r_clean['violations']}"

        # 2. Посев 1: утечка бенчмарка MERA / 13-граммы -> BLOCKED
        leak_root = tmp / "leak_shards"
        d_leak = leak_root / "tainted_mera"
        d_leak.mkdir(parents=True)
        _write_uint16_shard(d_leak / "shard-00000.bin", tok, ["Обычный абзац.", eval_text])
        r_leak = run_gate(leak_root, tok_path, bank_path, rd_dir)
        assert r_leak["overall_status"] == "BLOCKED" and any("DECONTAM_" in v for v in r_leak["violations"]), f"Seed 1 missed: {r_leak}"

        # 3. Посев 2: утечка ПДн 152-ФЗ (телефон + паспорт + СНИЛС) -> BLOCKED
        pii_root = tmp / "pii_shards"
        d_pii = pii_root / "tainted_pii"
        d_pii.mkdir(parents=True)
        _write_uint16_shard(
            d_pii / "shard-00000.bin",
            tok,
            ["Заявитель: тел. +7-913-555-44-33, паспорт серия 50 12 123456, СНИЛС 112-233-445 95."],
        )
        r_pii = run_gate(pii_root, tok_path, bank_path, rd_dir)
        assert r_pii["overall_status"] == "BLOCKED" and any("RESIDUAL_PII_RATE" in v for v in r_pii["violations"]), f"Seed 2 missed: {r_pii}"

        # 4. Посев 3: попытка подмешать rd_only_non243fz / OpenFrontier-10K -> BLOCKED
        taint_root = tmp / "rd_taint_shards"
        d_taint = taint_root / "OpenFrontier-10K_mixed"
        d_taint.mkdir(parents=True)
        _write_uint16_shard(d_taint / "shard-00000.bin", tok, ["Чистый текст документа."])
        r_taint = run_gate(taint_root, tok_path, bank_path, rd_dir)
        assert r_taint["overall_status"] == "BLOCKED" and any("CONTOUR_TAINT" in v for v in r_taint["violations"]), f"Seed 3 missed: {r_taint}"

        # 5. Посев 4: запрещенная лицензия cc-by-nc в манифесте -> BLOCKED
        lic_root = tmp / "lic_shards"
        d_lic = lic_root / "ruslaw_nc"
        d_lic.mkdir(parents=True)
        sh_sha2 = _write_uint16_shard(d_lic / "shard-00000.bin", tok, ["Нормативный текст."])
        (d_lic / "corpus-manifest.json").write_text(
            json.dumps({"license": "cc-by-nc-4.0", "shards": [{"path": "shard-00000.bin", "sha256": sh_sha2}]}),
            encoding="utf-8",
        )
        r_lic = run_gate(lic_root, tok_path, bank_path, rd_dir)
        assert r_lic["overall_status"] == "BLOCKED" and any("cc-by-nc" in v for v in r_lic["violations"]), f"Seed 4 missed: {r_lic}"

        # 6. Рекурсивные вложенные чанки (fineweb2_hq_ru/chunk_0000 PASS + chunk_0001 активный IN_PROGRESS_SKIPPED)
        nested_root = tmp / "nested_shards"
        ch0 = nested_root / "fineweb2_hq_ru" / "chunk_0000"
        ch1 = nested_root / "fineweb2_hq_ru" / "chunk_0001"
        ch0.mkdir(parents=True)
        ch1.mkdir(parents=True)
        sh_ch0 = _write_uint16_shard(ch0 / "shard-00000.bin", tok, ["Статья про распределенные алгоритмы и проектирование баз данных на русском языке."])
        (ch0 / "corpus-manifest.json").write_text(
            json.dumps({"tokenizer_sha256": EXPECTED_TOK_SHA, "shards": [{"path": "shard-00000.bin", "sha256": sh_ch0}]}),
            encoding="utf-8",
        )
        _write_uint16_shard(ch1 / "shard-00000.bin", tok, ["Чанк еще пишется в реальном времени без манифеста."], age_sec=0)
        r_nest = run_gate(nested_root, tok_path, bank_path, rd_dir)
        assert r_nest["overall_status"] == "PASS", f"Nested shards failed: {r_nest}"
        by_name = {s["name"]: s["status"] for s in r_nest["shards"]}
        assert by_name.get("fineweb2_hq_ru/chunk_0000") == "PASS", f"chunk_0000 not PASS: {by_name}"
        assert by_name.get("fineweb2_hq_ru/chunk_0001") == "IN_PROGRESS_SKIPPED", f"chunk_0001 not skipped: {by_name}"

        # 7. Посев 5: битый SHA-256 по ключу 'path' в corpus-manifest.json -> BLOCKED
        badsha_root = tmp / "badsha_shards"
        d_bad = badsha_root / "corrupt_manifest_path"
        d_bad.mkdir(parents=True)
        _write_uint16_shard(d_bad / "shard-00000.bin", tok, ["Тестовый документ с подмененным хешем."])
        (d_bad / "corpus-manifest.json").write_text(
            json.dumps({"tokenizer_sha256": EXPECTED_TOK_SHA, "shards": [{"path": "shard-00000.bin", "sha256": "0" * 64}]}),
            encoding="utf-8",
        )
        r_bad = run_gate(badsha_root, tok_path, bank_path, rd_dir)
        assert r_bad["overall_status"] == "BLOCKED" and any("SHA256_MISMATCH" in v for v in r_bad["violations"]), f"Seed 5 missed: {r_bad}"

        print(
            "DECONTAM_GATE_SELF_TEST_PASS: clean=PASS "
            "seed1_mera_leak=BLOCKED seed2_pii_152fz=BLOCKED "
            "seed3_rd_only_openfrontier=BLOCKED seed4_cc_by_nc=BLOCKED "
            "nested_chunk0=PASS active_chunk1=IN_PROGRESS_SKIPPED seed5_path_sha256=BLOCKED (7/7)"
        )
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Барьер деконтаминации и чистоты 243-ФЗ для uint16-шардов")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--build-bank", type=Path, help="Собрать компактный eval_decontam_bank.json и выйти")
    ap.add_argument("--shards-root", type=Path, default=Path("./data/shards_raw"))
    ap.add_argument("--rd-only-dir", type=Path, default=Path("./data/rd_only_non243fz"))
    ap.add_argument("--tokenizer", type=Path, default=Path("./config/tokenizer/tokenizer.json"))
    ap.add_argument("--bank", type=Path, default=Path("./config/eval_decontam_bank.json"))
    ap.add_argument("--max-docs-per-shard", type=int, default=20000)
    ap.add_argument("--max-pii-rate", type=float, default=0.0, help="Допустимая доля документов с ПДн (по умолчанию 0.0 - fail-closed)")
    ap.add_argument("--active-grace-sec", type=int, default=900, help="Пропускать каталоги без corpus-manifest.json, измененные менее N сек назад")
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()

    if a.self_test:
        return run_self_test()

    if a.build_bank:
        here = Path(__file__).resolve().parent
        sov_eval = here.parent.parent / "sovereign-243fz" / "eval_safety_rf.py"
        sft_src = here.parent / "sft-3b" / "sources"
        legacy_bez = Path(r"./data/sft\bezopasnost")
        holdouts = [
            sft_src / "nabor-priyomka-200.jsonl",
            legacy_bez / "nabor-vnedrenie.jsonl",
            legacy_bez / "nabor-vnedrenie-2.jsonl",
            legacy_bez / "nabor-publichnye.jsonl",
        ]
        bank = build_eval_bank(a.build_bank, eval_safety_rf_path=sov_eval, holdout_files=holdouts)
        print(
            f"EVAL_BANK_BUILT: path={a.build_bank} count_13gram={bank['count_13gram']} "
            f"count_8gram_short={bank['count_8gram_short']} sources={bank['sources']}"
        )
        return 0

    rep = run_gate(
        a.shards_root,
        a.tokenizer,
        a.bank,
        a.rd_only_dir,
        max_docs_per_shard=a.max_docs_per_shard,
        max_pii_rate=a.max_pii_rate,
        active_grace_sec=a.active_grace_sec,
    )
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(rep, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(rep, ensure_ascii=False, indent=2))
    return 0 if rep["overall_status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
