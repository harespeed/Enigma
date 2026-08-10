"""删除书籍：移除 data/books/<book_id>/ 目录与 Milvus 中的全部块。

用法：python scripts/delete_book.py <book_id>
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from bookchat.parse import book_dir, load_library
from bookchat.store import delete_blocks, get_client


def main() -> None:
    ap = argparse.ArgumentParser(description="删除书籍（目录 + Milvus 块）")
    ap.add_argument("book_id")
    args = ap.parse_args()

    lib = load_library()
    if args.book_id not in {e["book_id"] for e in lib}:
        sys.exit(f"书库中不存在：{args.book_id}（现有：{[e['book_id'] for e in lib]}）")

    d = book_dir(args.book_id)
    shutil.rmtree(d, ignore_errors=True)
    delete_blocks(get_client(), args.book_id)
    print(f"已删除：{d} + Milvus 中 {args.book_id} 的全部块")


if __name__ == "__main__":
    main()
