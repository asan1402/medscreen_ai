"""Evaluate MedScreen AI RAG on all 20 control questions using LM Studio and export report."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import DATA_DIR, RAG_TEST_QUESTIONS_PATH
from src.rag_engine import LMStudioRAGEngine, check_lm_studio_status


def evaluate_item(item: dict, resp_answer: str, resp_sources: list[str], resp_status: str) -> bool:
    ans_lower = resp_answer.lower()
    if item["type"] == "out_of_docs":
        if resp_status in ("not_in_docs", "off_topic"):
            return True
        return any(kw.lower() in ans_lower for kw in item["expected_keywords"])

    # In-docs question: must match at least one expected keyword AND cite a source
    has_keyword = any(kw.lower() in ans_lower for kw in item["expected_keywords"])
    has_source = len(resp_sources) > 0
    return has_keyword and has_source


def main() -> None:
    status = check_lm_studio_status()
    if not status.connected:
        print(f"[ERROR] LM Studio is not running: {status.error}")
        sys.exit(1)

    rag = LMStudioRAGEngine(
        chat_model=status.detected_chat_model,
        embed_model=status.detected_embed_model,
    )
    if not rag.is_indexed:
        print("[INFO] Index not found; building via LM Studio first...")
        rag.build_index()

    questions = json.loads(RAG_TEST_QUESTIONS_PATH.read_text(encoding="utf-8"))
    records = []
    passed = 0

    for item in questions:
        t0 = time.perf_counter()
        resp = rag.answer(item["question"], ui_lang=item["language"])
        elapsed = round(time.perf_counter() - t0, 2)
        ok = evaluate_item(item, resp.answer, resp.sources, resp.status)
        passed += int(ok)
        records.append(
            {
                "id": item["id"],
                "language": item["language"],
                "type": item["type"],
                "question": item["question"],
                "expected_answer": item["expected_answer"],
                "actual_answer": resp.answer,
                "sources": resp.sources,
                "status": resp.status,
                "max_similarity": round(resp.max_similarity, 3),
                "latency_sec": elapsed,
                "passed": ok,
            }
        )
        mark = "PASS" if ok else "FAIL"
        print(f"[{mark}] Q{item['id']:02d} ({item['language']}/{item['type']}) sim={resp.max_similarity:.2f} {elapsed}s")

    total = len(questions)
    acc = passed / total * 100.0
    print(f"\n=== RAG Evaluation Summary: {passed}/{total} ({acc:.1f}%) ===")

    out_json = DATA_DIR / "rag_eval_results.json"
    out_json.write_text(
        json.dumps(
            {
                "chat_model": rag.chat_model,
                "embed_model": rag.embed_model,
                "passed": passed,
                "total": total,
                "accuracy_pct": round(acc, 1),
                "results": records,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    md_lines = [
        "# MedScreen AI — RAG Evaluation Results (20 Control Questions)",
        "",
        f"- **LM Studio LLM:** `{rag.chat_model}`",
        f"- **LM Studio Embeddings:** `{rag.embed_model}`",
        f"- **Score:** **{passed} / {total} ({acc:.1f}%)**",
        "",
        "| # | Lang | Type | Question | Status | Sim | Sources | Pass |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in records:
        q_short = r["question"].replace("|", " ")[:65]
        srcs = ", ".join(r["sources"]) if r["sources"] else "—"
        md_lines.append(
            f"| {r['id']} | {r['language'].upper()} | {r['type']} | {q_short} | {r['status']} | {r['max_similarity']:.2f} | {srcs} | {'✅' if r['passed'] else '❌'} |"
        )

    out_md = PROJECT_ROOT / "rag_test_results.md"
    out_md.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print(f"[OK] Saved JSON report to {out_json}")
    print(f"[OK] Saved Markdown report to {out_md}")


if __name__ == "__main__":
    main()
