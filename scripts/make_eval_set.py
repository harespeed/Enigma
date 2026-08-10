"""为指定书生成评测集（data/books/<book-id>/eval_set.json）。

用例默认面向合成测试书（data/books/ 中第一本）；真书接入后请按内容改写。
用法：python scripts/make_eval_set.py [--book-id <id>]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from bookchat.parse import load_library

# 直查（含越界用例 e1，预期 error 且 hit=False）；语义 answer_page = 主题词所在页
CASES = [
    {"id": "d1", "type": "direct", "query": "第 3 页 第 4 行 是什么意思", "answer_page": 3, "answer_line": 4},
    {"id": "d2", "type": "direct", "query": "第2页讲了什么", "answer_page": 2},
    {"id": "d3", "type": "direct", "query": "第 1 页 第 12 行 说了什么", "answer_page": 1, "answer_line": 12},
    {"id": "d4", "type": "direct", "query": "第5页第1行是什么", "answer_page": 5, "answer_line": 1},
    {"id": "e1", "type": "direct", "query": "第 99 页 第 1 行 是什么", "answer_page": 99, "answer_line": 1},
    {"id": "s1", "type": "semantic", "query": "什么是量子", "answer_page": 3},
    {"id": "s2", "type": "semantic", "query": "苹果相关的内容", "answer_page": 1},
    {"id": "s3", "type": "semantic", "query": "河流的表述", "answer_page": 2},
    {"id": "s4", "type": "semantic", "query": "山脉相关", "answer_page": 4},
    {"id": "s5", "type": "semantic", "query": "音乐主题", "answer_page": 5},
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--book-id", default=None)
    args = ap.parse_args()

    lib = load_library()
    if not lib:
        sys.exit("书库为空，先运行 scripts/ingest_book.py")
    book_id = args.book_id or lib[0]["book_id"]
    out = Path(__file__).resolve().parent.parent / "data" / "books" / book_id / "eval_set.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(CASES, ensure_ascii=False, indent=2), encoding="utf-8")
    n_d = len([c for c in CASES if c["type"] == "direct"])
    print(f"已生成评测集：{out}（{len(CASES)} 条：{n_d} 直查 + {len(CASES) - n_d} 语义）")


if __name__ == "__main__":
    main()
