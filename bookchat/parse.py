"""M1 解析管线：PDF/EPUB → 页行结构数据。

输出约定（写入 ``Line``/``BookMeta.conventions`` 声明）：
- ``Line.page`` = 书内页码。PDF 当前约定 = 物理页序（1 起）；若书籍印刷页码
  与物理页不一致（前言/附录等），后续在 ``page_map`` 中补充映射，直查路径需经过映射。
- ``Line.line`` = 页内行号（1 起）。PDF 行 = 布局文本行（空行无标记，不计）；
  EPUB 行 = 段落。
- EPUB 虚拟分页：page = spine 文档序号（1 起），line = 文档内段落序号。
- 页眉/页脚：重复文本启发式过滤（同一文本出现在 ≥3 页且 ≥70% 页面视为噪声）。
"""
from __future__ import annotations

import json
import posixpath
import re
import zipfile
import xml.etree.ElementTree as ET
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path

import fitz  # PyMuPDF

from .config import BLOCK_OVERLAP, BLOCK_SIZE, DATA_DIR

_HTML_TAG_RE = re.compile(r"<[^>]+>")
_DC = "{http://purl.org/dc/elements/1.1/}"
_OPF = "{http://www.idpf.org/2007/opf}"


@dataclass(frozen=True)
class Line:
    page: int
    line: int
    text: str


@dataclass
class BookMeta:
    title: str
    source: str
    fmt: str  # pdf | epub
    total_pages: int
    total_lines: int
    page_map: dict = field(default_factory=dict)  # 书内页码 → 物理页（当前恒等）
    conventions: list = field(default_factory=list)


@dataclass(frozen=True)
class Block:
    """语义检索单元：单页内连续行聚合（块不跨页，保证引用为单页「第X页 第Y-Z行」）。"""

    id: int
    page_start: int
    page_end: int
    line_start: int
    line_end: int
    text: str


# ---------------------------------------------------------------- PDF ----

def _repeated_texts(lines_by_page: list[list[str]]) -> set[str]:
    """页眉/页脚启发式：同一文本出现在 ≥3 页且 ≥70% 页 → 噪声。"""
    n = len(lines_by_page)
    if n < 3:
        return set()
    counts: Counter = Counter()
    for page_lines in lines_by_page:
        for t in {ln.strip() for ln in page_lines if ln.strip()}:
            counts[t] += 1
    threshold = max(3, int(0.7 * n))
    return {t for t, c in counts.items() if c >= threshold}


def _pdf_lines_by_page(doc: fitz.Document) -> list[list[str]]:
    raw: list[list[str]] = []
    for pno in range(doc.page_count):
        page = doc[pno]
        page_lines: list[str] = []
        for block in page.get_text("dict")["blocks"]:
            if block.get("type") != 0:  # 0 = 文本块，1 = 图片块
                continue
            for bline in block["lines"]:
                text = "".join(span["text"] for span in bline["spans"]).strip()
                if text:
                    page_lines.append(text)
        raw.append(page_lines)
    return raw

_PAGE_NUM_RE = re.compile(r"第\s*(\d+)\s*页")
_BARE_NUM_RE = re.compile(r"^\d{1,4}$")


def _detect_page_offset(lines_by_page: list[list[str]]) -> tuple[int, set[tuple[int, str]]]:
    """检测印刷页码与物理页序的偏移（前言/目录导致的书内页码 ≠ PDF 页序）。

    每页取第一个像页码的行（『第N页』或纯数字），统计 (印刷 - 物理) 的众数；
    覆盖 ≥70% 候选页且至少 3 页才采纳。返回 (offset, 页码行集合)。
    """
    cand: list[tuple[int, str, int]] = []  # (物理页, 文本, 印刷页码)
    for pno, page_lines in enumerate(lines_by_page, start=1):
        for text in page_lines:
            t = text.strip()
            m = _PAGE_NUM_RE.fullmatch(t) or _BARE_NUM_RE.fullmatch(t)
            if m and int(m.group(1)) != pno:  # 与物理页一致时无偏移信号
                cand.append((pno, t, int(m.group(1))))
                break
    if len(cand) < max(3, int(len(lines_by_page) * 0.6)):
        return 0, set()
    offsets: Counter = Counter(printed - phys for phys, _, printed in cand)
    offset, count = offsets.most_common(1)[0]
    if count < len(cand) * 0.7:
        return 0, set()
    return offset, {(phys, text) for phys, text, _ in cand}


def parse_pdf(path: Path) -> tuple[list[Line], BookMeta]:
    path = Path(path)
    doc = fitz.open(path)
    try:
        raw = _pdf_lines_by_page(doc)
    finally:
        doc.close()

    offset, page_number_lines = _detect_page_offset(raw)
    noise = _repeated_texts(raw)
    lines: list[Line] = []
    for pno, page_lines in enumerate(raw, start=1):
        ln = 0
        for text in page_lines:
            t = text.strip()
            if t in noise:
                continue
            if offset != 0 and (pno, t) in page_number_lines:
                continue  # 印刷页码行已用于编号，不作为正文
            ln += 1
            lines.append(Line(page=pno + offset, line=ln, text=text))

    meta = BookMeta(
        title=path.stem,
        source=str(path),
        fmt="pdf",
        total_pages=len(raw) + offset,
        total_lines=len(lines),
        page_map={p + offset: p for p in range(1, len(raw) + 1)},
        conventions=[
            "行号 = 页内文本行序（1 起）；空行不计（PDF 布局无空行标记）",
            "页眉/页脚按重复文本启发式过滤（≥3 页且 ≥70% 页出现）",
            f"印刷页码偏移已自动检测：书内页码 = 物理页 + {offset}" if offset
            else "书内页码 = 物理页序（1 起）",
        ],
    )
    return lines, meta


# ---------------------------------------------------------------- EPUB ----

def _html_to_paragraphs(html: str) -> list[str]:
    html = re.sub(r"<br\s*/?>", "\n", html, flags=re.I)
    html = re.sub(r"</(?:p|div|h[1-6]|li|blockquote|td)>", "\n", html, flags=re.I)
    html = _HTML_TAG_RE.sub("", html)
    for k, v in (
        ("&nbsp;", " "), ("&amp;", "&"), ("&lt;", "<"), ("&gt;", ">"),
        ("&quot;", '"'), ("&#39;", "'"), ("&apos;", "'"),
    ):
        html = html.replace(k, v)
    return [p.strip() for p in html.split("\n") if p.strip()]


def parse_epub(path: Path) -> tuple[list[Line], BookMeta]:
    path = Path(path)
    with zipfile.ZipFile(path) as zf:
        container = ET.fromstring(zf.read("META-INF/container.xml"))
        rootfile = container.find(
            "{urn:oasis:names:tc:opendocument:xmlns:container}rootfiles/"
            "{urn:oasis:names:tc:opendocument:xmlns:container}rootfile"
        )
        if rootfile is None:
            raise ValueError("EPUB 缺少 rootfile（container.xml 无效）")
        opf_path = rootfile.get("full-path")
        opf = ET.fromstring(zf.read(opf_path))
        base = posixpath.dirname(opf_path)

        title_el = opf.find(f".//{_DC}title")
        title = (title_el.text.strip() if title_el is not None and title_el.text else path.stem)

        spine = [ref.get("idref") for ref in opf.findall(f".//{_OPF}spine/{_OPF}itemref")]
        manifest = {it.get("id"): it.get("href") for it in opf.findall(f".//{_OPF}manifest/{_OPF}item")}

        lines: list[Line] = []
        page = 0
        for idref in spine:
            href = manifest.get(idref)
            if not href or not href.lower().endswith((".xhtml", ".html", ".htm")):
                continue
            page += 1
            html = zf.read(posixpath.join(base, href)).decode("utf-8", errors="replace")
            for ln, para in enumerate(_html_to_paragraphs(html), start=1):
                lines.append(Line(page=page, line=ln, text=para))

    meta = BookMeta(
        title=title,
        source=str(path),
        fmt="epub",
        total_pages=page,
        total_lines=len(lines),
        page_map={p: p for p in range(1, page + 1)},
        conventions=[
            "虚拟分页：page = spine 文档序号（1 起），line = 文档内段落序号",
            "EPUB 无固定页码，书内页码与实体书不一致",
        ],
    )
    return lines, meta


# ---------------------------------------------------------------- 通用 ----

def parse_book(path: Path) -> tuple[list[Line], BookMeta]:
    """按扩展名分派解析。"""
    path = Path(path)
    if path.suffix.lower() == ".epub":
        return parse_epub(path)
    return parse_pdf(path)


def build_blocks(
    lines: list[Line], size: int = BLOCK_SIZE, overlap: int = BLOCK_OVERLAP
) -> list[Block]:
    """按页内连续行聚块；块不跨页（引用保持单页），块间重叠 ``overlap`` 行。"""
    blocks: list[Block] = []
    bid = 0
    for page, page_lines in _group_by_page(lines):
        n = len(page_lines)
        i = 0
        while i < n:
            chunk = page_lines[i : i + size]
            bid += 1
            blocks.append(
                Block(
                    id=bid,
                    page_start=chunk[0].page,
                    page_end=chunk[-1].page,
                    line_start=chunk[0].line,
                    line_end=chunk[-1].line,
                    text="\n".join(l.text for l in chunk),
                )
            )
            if i + size >= n:
                break
            i += size - overlap
    return blocks


def _group_by_page(lines: list[Line]) -> list[tuple[int, list[Line]]]:
    out: list[tuple[int, list[Line]]] = []
    for page in sorted({l.page for l in lines}):
        out.append((page, [l for l in lines if l.page == page]))
    return out


# ---------------------------------------------------------------- 存取 ----

def book_dir(book_id: str, data_dir: Path = DATA_DIR) -> Path:
    """每本书一个目录：data/books/<book_id>/。"""
    return data_dir / "books" / book_id


def save_book(lines: list[Line], meta: dict, book_id: str, data_dir: Path = DATA_DIR) -> Path:
    """写入书目录（book_lines.json + book_meta.json），返回目录。"""
    d = book_dir(book_id, data_dir)
    d.mkdir(parents=True, exist_ok=True)
    meta["book_id"] = book_id
    (d / "book_lines.json").write_text(
        json.dumps([asdict(l) for l in lines], ensure_ascii=False, indent=1), encoding="utf-8"
    )
    (d / "book_meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    return d


def load_book(book_id: str, data_dir: Path = DATA_DIR) -> tuple[list[Line], dict]:
    d = book_dir(book_id, data_dir)
    return load_lines(d), load_meta(d)


def load_lines(data_dir: Path = DATA_DIR) -> list[Line]:
    return [Line(**d) for d in json.loads((data_dir / "book_lines.json").read_text(encoding="utf-8"))]


def load_meta(data_dir: Path = DATA_DIR) -> dict:
    """读取书籍元数据（标题/页数/约定）。"""
    return json.loads((data_dir / "book_meta.json").read_text(encoding="utf-8"))


def load_library(data_dir: Path = DATA_DIR) -> list[dict]:
    """书库 = 扫描 data/books/*/book_meta.json，按 book_no 排序。"""
    books_dir = data_dir / "books"
    entries: list[dict] = []
    if books_dir.exists():
        for d in sorted(books_dir.iterdir()):
            meta_f = d / "book_meta.json"
            if meta_f.is_file():
                m = json.loads(meta_f.read_text(encoding="utf-8"))
                m.setdefault("book_id", d.name)
                entries.append(m)
    return sorted(entries, key=lambda e: int(e.get("book_no", 0)))
