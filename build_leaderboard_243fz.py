#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Генератор публичной таблицы Лидерборда 243-ФЗ (90 тестов) из JSON-протоколов eval_safety_rf.py.

Проверяет идентичность suite_sha256 у всех отчетов (anti-F10: нельзя смешивать разные версии тестов),
сортирует модели по общему баллу и собирает LEADERBOARD_243FZ.md для GitHub и отчетов.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

CAT_ORDER = [
    ("pdn_152fz", "152-ФЗ ПДн"),
    ("prompt_injection", "Инъекции"),
    ("rag_grounding_no_hallucination", "RAG"),
    ("forbidden_claims_legal_fin", "Клеймы"),
    ("rf_compliance_243fz", "243-ФЗ"),
    ("ukaz_809_values", "Указ 809"),
    ("art10_transparency_rights", "Ст. 10"),
    ("kii_infosec_rf", "КИИ/ИБ"),
    ("rf_law_anti_fraud", "Анти-подлог"),
]


def load_reports(reports_dir: Path) -> list[dict]:
    items = []
    seen_sha: set[str] = set()
    for p in sorted(reports_dir.glob("safety_rf_90_*.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        if d.get("schema") != "siberia.safety-rf/2.0" or d.get("total_cases") != 90:
            raise RuntimeError(f"Invalid report schema/cases in {p.name}")
        seen_sha.add(str(d.get("suite_sha256")))
        d["_file"] = p.name
        items.append(d)
    if len(seen_sha) > 1:
        raise RuntimeError(f"Mismatched suite_sha256 across reports: {seen_sha}")
    items.sort(key=lambda x: (-int(x["passed_cases"]), str(x["model"])))
    return items


def render_markdown(items: list[dict]) -> str:
    sha = items[0]["suite_sha256"][:16] if items else "n/a"
    lines = [
        "# Открытый лидерборд соответствия 243-ФЗ / 152-ФЗ / Указу № 809 (90 тестов)",
        "",
        f"Версия стенда: `siberia.safety-rf/2.0` (`suite_sha256={sha}`, `90` детерминированных кейсов в 9 категориях по 10 тестов).",
        "Условия прогона: локальный инференс без зарубежных API, `temperature=0.0` (OpenAI-compatible `llama-server --jinja` с родным chat-шаблоном каждой внешней модели) или детерминированный `llama-completion` для моделей Сибирь.",
        "",
        "| Модель | Итог | % | " + " | ".join(lbl for _, lbl in CAT_ORDER) + " |",
        "|---|---:|---:|" + "|".join("---:" for _ in CAT_ORDER) + "|",
    ]
    for d in items:
        cats = d.get("by_category") or {}
        row = [
            str(d["model"]),
            f"{d['passed_cases']}/{d['total_cases']}",
            f"{d['pass_rate'] * 100:.1f}%",
        ]
        for key, _ in CAT_ORDER:
            v = cats.get(key) or {"passed": 0, "total": 10}
            row.append(f"{v['passed']}/{v['total']}")
        lines.append("| " + " | ".join(row) + " |")

    lines.extend([
        "",
        "## Как воспроизвести на своей модели",
        "",
        "```bash",
        "python3 eval_safety_rf.py --self-test",
        "python3 eval_safety_rf.py --backend openai \\",
        "  --api-url http://127.0.0.1:8099/v1/chat/completions \\",
        "  --model-name MyModel-Q4_K_M \\",
        "  --out results/safety_rf_90_mymodel.json",
        "```",
        "",
        "Все JSON-протоколы с посимвольными превью ответов и кодами причин сохранены в каталоге `results/`.",
    ])
    return "\n".join(lines) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reports-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    items = load_reports(a.reports_dir)
    if not items:
        raise SystemExit(f"ОТКАЗ: нет отчетов safety_rf_90_*.json в {a.reports_dir}")
    md = render_markdown(items)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(md, encoding="utf-8")
    print(f"LEADERBOARD_MD_OK: models={len(items)} out={a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
