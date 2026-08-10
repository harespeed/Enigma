"""M1-M2 CLI：解析书籍 → 分块 → 嵌入 → 入库（多书，幂等覆盖）。

用法：
    python scripts/ingest_book.py <book.pdf|book.epub> [--drop]

幂等语义：
- 同标题同源文件重导 = 覆盖（先删 Milvus 旧块再写入，复用 book_no）；
- 每本书：data/books/<book_id>/（book_lines.json + book_meta.json）；
- 主键 = book_no * 1_000_000 + 块序号。
"""
from __future__ import annotations

import argparse
import re
import sys
import time
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from bookchat.config import COLLECTION
from bookchat.embed import get_embedder
from bookchat.parse import build_blocks, load_library, parse_book, save_book
from bookchat.store import ID_BASE, delete_blocks, ensure_collection, get_client, index_blocks


def _book_id(title: str, stem: str, existing_sources: dict[str, str], source: str) -> str:
    """标题/文件名 → book_id。

    同标题同源文件（重导）→ 复用 id 走覆盖；仅当同标题但来源不同才加后缀。
    """
    base = re.sub(r"[^\w\u4e00-\u9fff]+", "-", title or stem).strip("-")[:40] or "book"
    if base not in existing_sources:
        return base
    if existing_sources.get(base) == source:
        return base  # 同源重导 → 覆盖
    bid, n = base, 1
    while bid in existing_sources:
        n += 1
        bid = f"{base}-{n}"
    return bid


def main() -> None:
    ap = argparse.ArgumentParser(description="BookChat 入库：解析 → 分块 → 嵌入 → Milvus（多书，幂等覆盖）")
    ap.add_argument("book", type=Path, help="文本版 PDF 或 EPUB")
    ap.add_argument("--drop", action="store_true", help="重建 collection（清空全部书数据）")
    args = ap.parse_args()

    if not args.book.exists():
        sys.exit(f"文件不存在：{args.book}")

    t0 = time.time()
    lines, meta = parse_book(args.book)
    meta_dict = asdict(meta)
    print(f"解析完成：{meta.fmt} | {meta.total_pages} 页 / {meta.total_lines} 行（{time.time() - t0:.1f}s）")

    lib = load_library()
    existing = {e["book_id"]: e for e in lib}
    source = str(args.book.resolve())
    book_id = _book_id(meta.title, args.book.stem,
                       {bid: e.get("source", "") for bid, e in existing.items()}, source)
    client = get_client()
    ensure_collection(client, drop=args.drop)
    if book_id in existing:
        book_no = int(existing[book_id].get("book_no", 0))
        delete_blocks(client, book_id)  # 覆盖导入：先清旧块
        print(f"覆盖导入 {book_id}（book_no={book_no}），旧块已清")
    else:
        book_no = max([int(e.get("book_no", 0)) for e in lib] + [0]) + 1
        print(f"新书 {book_id}（book_no={book_no}，主键段 {book_no * ID_BASE}）")
    meta_dict["book_no"] = book_no
    meta_dict["source"] = source

    save_book(lines, meta_dict, book_id)
    print(f"书目录：data/books/{book_id}/")

    blocks = build_blocks(lines)
    print(f"分块：{len(blocks)} 块")

    embedder = get_embedder()
    vecs = embedder.embed_passages([b.text for b in blocks])
    index_blocks(client, blocks, vecs, book_id=book_id, book_no=book_no)
    print(f"入库完成：{len(blocks)} 块 → {COLLECTION}（累计 {time.time() - t0:.1f}s）")


if __name__ == "__main__":
    main()
