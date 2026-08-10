"""生成合成测试书（PDF + EPUB）到 data/ 下。"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from bookchat.config import DATA_DIR
from bookchat.testing import make_test_epub, make_test_pdf

if __name__ == "__main__":
    pdf = make_test_pdf(DATA_DIR / "test_book.pdf")
    epub = make_test_epub(DATA_DIR / "test_book.epub")
    print(f"已生成：{pdf}\n已生成：{epub}")
