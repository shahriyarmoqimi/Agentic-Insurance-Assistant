"""Table-preserving HTML parser that extracts clean Markdown AND structured table matrices."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from bs4 import BeautifulSoup, NavigableString, Tag


@dataclass
class ParsedTable:
    headers: list[str]
    rows: list[list[str]]
    caption: str = ""

    def to_markdown(self) -> str:
        if not self.headers and not self.rows:
            return ""
        cols = max(len(self.headers), max((len(r) for r in self.rows), default=0))
        if cols == 0:
            return ""
        hdr = (self.headers + [""] * (cols - len(self.headers)))[:cols] if self.headers else [
            f"ستون {i + 1}" for i in range(cols)
        ]
        sep = ["---"] * cols
        lines = [
            f"| {' | '.join(h.replace('|', ' / ') for h in hdr)} |",
            f"| {' | '.join(sep)} |",
        ]
        for row in self.rows:
            padded = (row + [""] * (cols - len(row)))[:cols]
            lines.append(f"| {' | '.join(c.replace('|', ' / ') for c in padded)} |")
        prefix = f"**جدول: {self.caption}**\n" if self.caption else ""
        return prefix + "\n".join(lines)

    def to_dict(self) -> dict:
        return {"caption": self.caption, "headers": self.headers, "rows": self.rows}


@dataclass
class ParsedArticleHTML:
    markdown: str
    plain_text: str
    tables: list[ParsedTable] = field(default_factory=list)
    headings: list[dict[str, str]] = field(default_factory=list)
    internal_links: list[dict[str, str]] = field(default_factory=list)


_DROP_EXACT = {"فهرست مطالب", "Toggle", "بیشتر بخوانید:"}


def _clean_cell(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").replace("\xa0", " ")).strip()


def _parse_table(tag: Tag) -> ParsedTable:
    caption_el = tag.find("caption")
    caption = _clean_cell(caption_el.get_text(" ", strip=True)) if caption_el else ""
    headers: list[str] = []
    rows: list[list[str]] = []

    thead = tag.find("thead")
    if thead:
        tr = thead.find("tr")
        if tr:
            headers = [_clean_cell(c.get_text(" ", strip=True)) for c in tr.find_all(["th", "td"])]

    body_trs = tag.find("tbody").find_all("tr") if tag.find("tbody") else tag.find_all("tr")
    for idx, tr in enumerate(body_trs):
        cells = [_clean_cell(c.get_text(" ", strip=True)) for c in tr.find_all(["th", "td"])]
        if not any(cells):
            continue
        if not headers and idx == 0 and (tr.find("th") or len(body_trs) > 1):
            headers = cells
            continue
        rows.append(cells)

    return ParsedTable(headers=headers, rows=rows, caption=caption)


def parse_article_html(html: str, *, base_domain: str = "bimeh.com") -> ParsedArticleHTML:
    """Converts WordPress HTML to structure-preserving Markdown while capturing tables, headings, and links."""
    soup = BeautifulSoup(html or "", "lxml")
    for bad in soup.find_all(["script", "style", "noscript", "svg", "iframe"]):
        bad.decompose()

    # Remove TOC widgets that create noisy chunks
    for toc in soup.select(".lwptoc, .ez-toc-container, #ez-toc-container, .table-of-contents"):
        toc.decompose()

    headings: list[dict[str, str]] = []
    for h in soup.find_all(["h1", "h2", "h3", "h4"]):
        txt = _clean_cell(h.get_text(" ", strip=True))
        if txt and txt not in _DROP_EXACT:
            headings.append({"level": h.name, "text": txt})

    internal_links: list[dict[str, str]] = []
    seen_hrefs: set[str] = set()
    for a in soup.find_all("a", href=True):
        href = str(a["href"]).strip()
        if base_domain in href and href.startswith("http") and href not in seen_hrefs:
            seen_hrefs.add(href)
            internal_links.append({"url": href, "anchor": _clean_cell(a.get_text(" ", strip=True))[:120]})

    tables: list[ParsedTable] = []
    parts: list[str] = []

    def _walk(node: Tag | NavigableString) -> None:
        if isinstance(node, NavigableString):
            txt = _clean_cell(str(node))
            if txt and txt not in _DROP_EXACT:
                parts.append(txt)
            return
        if not isinstance(node, Tag):
            return
        name = node.name.lower()
        if name == "table":
            tbl = _parse_table(node)
            md = tbl.to_markdown()
            if md:
                tables.append(tbl)
                parts.append("\n" + md + "\n")
            return
        if name in ("h1", "h2", "h3", "h4"):
            txt = _clean_cell(node.get_text(" ", strip=True))
            if txt and txt not in _DROP_EXACT:
                level_num = int(name[1])
                parts.append(f"\n{'#' * level_num} {txt}\n")
            return
        if name == "li":
            txt = _clean_cell(node.get_text(" ", strip=True))
            if txt and txt not in _DROP_EXACT:
                parts.append(f"- {txt}")
            return
        if name == "p":
            txt = _clean_cell(node.get_text(" ", strip=True))
            if txt and txt not in _DROP_EXACT:
                parts.append(txt)
            return
        if name in ("ul", "ol", "div", "section", "article", "main", "body", "blockquote"):
            for child in node.children:
                _walk(child)
            return
        txt = _clean_cell(node.get_text(" ", strip=True))
        if txt and txt not in _DROP_EXACT:
            parts.append(txt)

    root = soup.body if soup.body else soup
    _walk(root)

    markdown = re.sub(r"\n{3,}", "\n\n", "\n".join(parts)).strip()
    plain_text = re.sub(r"\s+", " ", soup.get_text(" ", strip=True)).strip()
    return ParsedArticleHTML(
        markdown=markdown,
        plain_text=plain_text,
        tables=tables,
        headings=headings,
        internal_links=internal_links[:80],
    )


def chunk_markdown(
    markdown: str,
    *,
    max_chars: int = 950,
    overlap_lines: int = 2,
    article_title: str = "",
    split_on_headings: bool = False,
) -> list[str]:
    """Chunks Markdown with heading-path inheritance, atomic tables, and per-section splits for mega-directories."""
    # Group blocks with their active (h2/h3) heading context so buried bullets & tables keep semantic identity
    blocks: list[tuple[str, str, bool]] = []  # (heading_path, text, is_table)
    h_stack: dict[int, str] = {}
    cur_table: list[str] = []
    in_table = False

    def _current_heading_path() -> str:
        parts = [article_title.strip()] if article_title.strip() else []
        for lvl in sorted(h_stack.keys()):
            val = h_stack[lvl].strip()
            if val and val not in parts:
                parts.append(val)
        return " > ".join(parts)

    def _flush_table() -> None:
        nonlocal cur_table, in_table
        if cur_table:
            blocks.append((_current_heading_path(), "\n".join(cur_table), True))
            cur_table = []
        in_table = False

    for line in (markdown or "").splitlines():
        stripped = line.strip()
        if not stripped:
            if in_table:
                _flush_table()
            continue
        is_table_line = stripped.startswith("|") and stripped.endswith("|")
        if is_table_line:
            in_table = True
            cur_table.append(stripped)
            continue
        if in_table:
            _flush_table()

        h_m = re.match(r"^(#{1,4})\s+(.+)$", stripped)
        if h_m:
            lvl = len(h_m.group(1))
            h_txt = h_m.group(2).strip()
            for deeper in [k for k in list(h_stack.keys()) if k >= lvl]:
                del h_stack[deeper]
            h_stack[lvl] = h_txt
            blocks.append((_current_heading_path(), f"__HEADING_SPLIT__|{stripped}" if (split_on_headings and lvl in (2, 3)) else stripped, False))
        else:
            blocks.append((_current_heading_path(), stripped, False))
    if cur_table:
        _flush_table()

    chunks: list[str] = []
    buf: list[str] = []
    buf_heading = ""
    buf_len = 0

    def _emit_chunk(lines_in: list[str], h_path: str) -> None:
        body = "\n".join(lines_in).strip()
        if len(body) < 40:
            return
        prefix = f"[{h_path}]\n" if h_path and not body.startswith(f"[{h_path}]") else ""
        chunks.append(prefix + body)

    for h_path, blk, is_atomic_table in blocks:
        if blk.startswith("__HEADING_SPLIT__|"):
            if buf:
                _emit_chunk(buf, buf_heading)
                buf, buf_len = [], 0
            real_h = blk.split("|", 1)[1]
            buf_heading = h_path
            buf = [real_h]
            buf_len = len(real_h)
            continue
        if is_atomic_table:
            if buf:
                _emit_chunk(buf, buf_heading)
                buf, buf_len = [], 0
            if len(blk) <= 2600:
                _emit_chunk([blk], h_path)
            else:
                # Split oversized tables strictly at row boundaries while repeating header + separator!
                t_lines = blk.splitlines()
                has_hdr = len(t_lines) >= 2 and "---" in t_lines[1]
                hdr_lines = t_lines[:2] if has_hdr else []
                data_rows = t_lines[2:] if has_hdr else t_lines
                hdr_len = sum(len(x) + 1 for x in hdr_lines)
                row_buf: list[str] = list(hdr_lines)
                row_len = hdr_len
                for r_ln in data_rows:
                    if row_len + len(r_ln) + 1 > max(max_chars, 1400) and len(row_buf) > len(hdr_lines):
                        _emit_chunk(row_buf, h_path)
                        row_buf = list(hdr_lines)
                        row_len = hdr_len
                    row_buf.append(r_ln)
                    row_len += len(r_ln) + 1
                if len(row_buf) > len(hdr_lines):
                    _emit_chunk(row_buf, h_path)
            buf_heading = h_path
            continue
        if buf_len + len(blk) > max_chars and buf:
            _emit_chunk(buf, buf_heading)
            tail = [ln for ln in buf[-overlap_lines:] if not ln.startswith("|")] if overlap_lines > 0 else []
            buf = list(tail)
            buf_len = sum(len(x) for x in buf)
        if not buf:
            buf_heading = h_path
        elif h_path and not buf_heading:
            buf_heading = h_path
        buf.append(blk)
        buf_len += len(blk)
    if buf:
        _emit_chunk(buf, buf_heading)
    return chunks
