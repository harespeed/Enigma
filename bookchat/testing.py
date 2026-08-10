"""合成测试书籍生成器（单元/冒烟测试用，内容与版式完全可控）。"""

from __future__ import annotations

import zipfile
from pathlib import Path

import fitz  # PyMuPDF

PAGES = 5
LINES_PER_PAGE = 12
HEADER = "BookChat 测试书 第一章"
FOOTER = "第 1 页 共 5 页"
# 每页一个主题词，让语义检索可区分（合成内容刻意模板化，否则向量难以区分页面）
PAGE_TOPIC = {1: "苹果", 2: "河流", 3: "量子", 4: "山脉", 5: "音乐"}


def line_text(page: int, line: int) -> str:
    return f"第{page}页第{line}行：{PAGE_TOPIC[page]}相关的第 {line} 条表述。"


def make_test_pdf(path: Path, page_offset: int = 0) -> Path:
    """生成合成 PDF。

    ``page_offset``：印刷页码偏移（模拟前言/目录导致的 书内页码 ≠ 物理页序）。
    偏移非 0 时，页脚为逐页变化的『第 N 页』，正文页码用印刷页码。
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    doc = fitz.open()
    for p in range(1, PAGES + 1):  # p = 物理页
        printed = p + page_offset
        page = doc.new_page(width=595, height=842)  # A4
        page.insert_text((72, 48), HEADER, fontsize=11, fontname="china-s")
        for ln in range(1, LINES_PER_PAGE + 1):
            if page_offset:
                content = f"第{printed}页第{ln}行：{PAGE_TOPIC[p]}相关的第 {ln} 条表述。"
            else:
                content = line_text(p, ln)
            page.insert_text((72, 60 + ln * 22), content, fontsize=11, fontname="china-s")
        if page_offset:
            page.insert_text((72, 800), f"第 {printed} 页", fontsize=9, fontname="china-s")
        else:
            page.insert_text((72, 800), FOOTER, fontsize=9, fontname="china-s")
    doc.save(str(path))
    doc.close()
    return path


def make_test_epub(path: Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    chapters = [
        ("ch1.xhtml", ["第一章：苹果与果园", "苹果是一种蔷薇科水果。", "果园里种满了红苹果。"]),
        ("ch2.xhtml", ["第二章：河流与山脉", "河流自西向东流淌。"]),
    ]
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("mimetype", "application/epub+zip")
        zf.writestr(
            "META-INF/container.xml",
            '<?xml version="1.0"?>'
            '<container version="1.0" xmlns="urn:oasis:names:tc:opendocument:xmlns:container">'
            '<rootfiles><rootfile full-path="OEBPS/content.opf" media-type="application/oebps-package+xml"/>'
            "</rootfiles></container>",
        )
        zf.writestr(
            "OEBPS/content.opf",
            '<?xml version="1.0" encoding="utf-8"?>'
            '<package xmlns="http://www.idpf.org/2007/opf" version="3.0" unique-identifier="uid">'
            '<metadata xmlns:dc="http://purl.org/dc/elements/1.1/"><dc:title>合成测试书</dc:title></metadata>'
            '<manifest>'
            '<item id="c1" href="ch1.xhtml" media-type="application/xhtml+xml"/>'
            '<item id="c2" href="ch2.xhtml" media-type="application/xhtml+xml"/>'
            "</manifest>"
            '<spine><itemref idref="c1"/><itemref idref="c2"/></spine>'
            "</package>",
        )
        for name, paras in chapters:
            body = "\n".join(f"<p>{p}</p>" for p in paras)
            zf.writestr(
                f"OEBPS/{name}",
                '<?xml version="1.0" encoding="utf-8"?>'
                f'<html xmlns="http://www.w3.org/1999/xhtml"><body>{body}</body></html>',
            )
    return path
