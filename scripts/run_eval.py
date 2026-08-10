"""M6 CLI：评测集跑 Milvus 双路 + grep 基线，输出对比报告。

用法：
    python scripts/run_eval.py [--no-llm] [--book-id <id>]
评测集：data/books/<book-id>/eval_set.json（make_eval_set.py 生成）。
输出：data/books/<book-id>/eval_report.json、grep_report.json。
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from bookchat.answer import FallbackLLM, default_llm
from bookchat.eval import (
    grep_eval, grep_lookup, load_eval_set, run_case, save_report, summarize,
)
from bookchat.parse import load_book, load_library
from bookchat.retrieve import Retriever


def _print_table(results, grep_results) -> None:
    print(f"\n{'id':<4}{'type':<9}{'query':<26}{'Milvus':<8}{'grep':<6}{'e2e_ms':<9}{'retr_ms':<8}{'引用':<5}")
    print("-" * 78)
    for r, g in zip(results, grep_results):
        m_hit = "✓" if r.hit else ("✗" if r.hit is not None else "-")
        g_hit = "✓" if g.hit else "✗"
        cite = f"{r.n_valid_citations}/{r.n_citations}" if r.n_citations else "-"
        print(f"{r.case_id:<4}{r.type:<9}{r.query[:24]:<26}{m_hit:<8}{g_hit:<6}"
              f"{r.answer_ms:<9.1f}{r.retrieve_ms:<8.1f}{cite:<5}")


def main() -> None:
    ap = argparse.ArgumentParser(description="BookChat 评测")
    ap.add_argument("--no-llm", action="store_true", help="强制演示模式（不调 LLM）")
    ap.add_argument("--book-id", default=None, help="默认取书库第一本")
    args = ap.parse_args()

    lib = load_library()
    if not lib:
        sys.exit("书库为空，先运行 scripts/ingest_book.py")
    book_id = args.book_id or lib[0]["book_id"]
    lines, meta = load_book(book_id)
    book_dir = Path(__file__).resolve().parent.parent / "data" / "books" / book_id
    cases = load_eval_set(book_dir / "eval_set.json")
    llm = FallbackLLM() if args.no_llm else default_llm()
    print(f"书：{meta['title']}（{book_id}）| 评测集 {len(cases)} 条 | LLM: {type(llm).__name__}")

    retriever = Retriever(lines, book_id=book_id)
    # 预热（模型加载/Milvus 连接/gRPC 首次调用不计入延迟统计）
    retriever.retrieve("预热查询")
    grep_lookup(lines, "预热查询")

    results = [run_case(retriever, llm, c) for c in cases]
    grep_results = grep_eval(lines, cases)

    _print_table(results, grep_results)

    m_report = summarize(results)
    g_report = summarize(grep_results)
    print("\n=== Milvus 路径（spec 指标）===")
    for k, v in m_report.items():
        print(f"  {k}: {v}")
    print("\n=== grep 基线 ===")
    print(f"  整体命中率: {g_report['overall_hit_rate']}")
    print(f"  语义 recall@5: {g_report['semantic_recall_at_5']}")
    print(f"  直查准确率: {g_report['direct_accuracy']}")
    print(f"  延迟: {g_report['latency_retrieve_ms']}")

    save_report(m_report, book_dir / "eval_report.json")
    save_report(g_report, book_dir / "grep_report.json")
    print(f"\n已保存：{book_dir / 'eval_report.json'}、{book_dir / 'grep_report.json'}")


if __name__ == "__main__":
    main()
