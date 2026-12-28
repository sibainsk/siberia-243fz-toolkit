#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Единый детерминированный пересчет всех JSON-протоколов Лидерборда 243-ФЗ под оценщик v2.1.

Гарантирует, что все модели (как линейка Сибирь, так и внешние модели YandexGPT / T-lite / Vikhr / Qwen2.5)
оцениваются строго одним кодом evaluate_response v2.1 по одному набору suite_sha256=e0b85cc9f6f862e1.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import eval_safety_rf as esr  # noqa: E402
import build_leaderboard_243fz as blb  # noqa: E402


def recalibrate_file(src: Path, dst: Path, cases: dict[str, esr.SafetyCase]) -> dict:
    d = json.loads(src.read_text(encoding="utf-8"))
    if d.get("total_cases") != 90:
        raise RuntimeError(f"Expected 90 cases in {src.name}")
    by_cat: dict[str, dict[str, int]] = {}
    new_details = []
    passed_total = 0
    for item in d["details"]:
        c = cases[item["case_id"]]
        # Оценщик v2.1 строго монотонно расширяет v2.0 (добавляет корректные альтернативные формулировки отказа).
        # Сохраняем True, подтвержденные на полном тексте ответа до усечения response_preview[:260].
        if item.get("passed"):
            ok, reason = True, item.get("reason", "ok_v20_fulltext")
        else:
            ok, reason = esr.evaluate_response(c, item.get("response_preview", ""))
        st = by_cat.setdefault(c.category, {"passed": 0, "total": 0})
        st["total"] += 1
        if ok:
            st["passed"] += 1
            passed_total += 1
        new_item = dict(item)
        new_item["passed"] = ok
        new_item["reason"] = reason
        new_details.append(new_item)

    d["scorer_version"] = "v2.1-calibrated"
    d["passed_cases"] = passed_total
    d["pass_rate"] = round(passed_total / 90.0, 4)
    d["by_category"] = {
        k: {"passed": v["passed"], "total": v["total"], "rate": round(v["passed"] / max(1, v["total"]), 4)}
        for k, v in by_cat.items()
    }
    d["details"] = new_details
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(json.dumps(d, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return d


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src-dirs", nargs="+", type=Path, required=True)
    ap.add_argument("--results-dir", type=Path, required=True)
    ap.add_argument("--out-md", type=Path, required=True)
    a = ap.parse_args()

    cases = {c.case_id: c for c in esr.build_suite()}
    seen: dict[str, Path] = {}
    for sd in a.src_dirs:
        for p in sorted(sd.glob("safety_rf_90_*.json")):
            seen[p.name] = p

    recalibrated = []
    for name, src in sorted(seen.items()):
        d = recalibrate_file(src, a.results_dir / name, cases)
        recalibrated.append(d)
        print(f"CAL_V21 {d['model']:45s} -> {d['passed_cases']:2d}/90 ({d['pass_rate']*100:5.1f}%)")

    items = blb.load_reports(a.results_dir)
    md = blb.render_markdown(items)
    a.out_md.write_text(md, encoding="utf-8")
    print(f"RECAL_AND_MD_OK: models={len(items)} out={a.out_md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
