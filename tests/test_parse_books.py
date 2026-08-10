"""存取与书库测试：save_book/load_book/load_library 多书目录约定。"""
from __future__ import annotations

from bookchat.parse import Line, load_book, load_library, save_book


def test_save_book_and_library(tmp_path):
    lines = [Line(1, 1, "测试内容"), Line(1, 2, "第二行")]
    save_book(lines, {"title": "书A", "fmt": "epub", "book_no": 1}, "book-a", data_dir=tmp_path)
    save_book(lines, {"title": "书B", "fmt": "pdf", "book_no": 2}, "book-b", data_dir=tmp_path)

    lib = load_library(tmp_path)
    assert [e["book_id"] for e in lib] == ["book-a", "book-b"]
    assert [e["title"] for e in lib] == ["书A", "书B"]

    got_lines, meta = load_book("book-a", tmp_path)
    assert [l.text for l in got_lines] == ["测试内容", "第二行"]
    assert meta["title"] == "书A" and meta["book_id"] == "book-a"


def test_save_book_overwrites_book_id(tmp_path):
    save_book([Line(1, 1, "x")], {"title": "T", "book_no": 1}, "b1", data_dir=tmp_path)
    _, meta = load_book("b1", tmp_path)
    assert meta["book_id"] == "b1"  # 入参 meta 无 book_id 时自动补写
