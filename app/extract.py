"""Turn a file into plain text sections.

Every section keeps a reference that the UI shows next to a citation
(page number, sheet name, audio timestamp).
"""

from __future__ import annotations

import io
import os
import re
import unicodedata
import zipfile
from dataclasses import dataclass

TEXT_EXT = {".txt", ".md", ".markdown", ".csv", ".tsv", ".log", ".srt", ".vtt"}
IMAGE_EXT = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}
AUDIO_EXT = {".wav", ".mp3", ".m4a", ".ogg", ".opus", ".flac", ".aac", ".wma"}
ALL_EXT = TEXT_EXT | IMAGE_EXT | AUDIO_EXT | {".pdf", ".docx", ".xlsx", ".xlsm", ".html", ".htm"}

_W_NS = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"

# Scanned PDFs and some fonts give Arabic presentation forms (U+FB50-U+FEFF)
# instead of normal letters. NFKC turns them back into readable text.
_PRESENTATION_FORMS = re.compile(r"[\ufb50-\ufdff\ufe70-\ufeff]")


def repair_arabic_forms(text: str) -> str:
    if _PRESENTATION_FORMS.search(text):
        return unicodedata.normalize("NFKC", text)
    return text


@dataclass
class Section:
    text: str
    ref: str = ""


class ExtractError(Exception):
    pass


def _decode(data: bytes) -> str:
    for enc in ("utf-8-sig", "utf-8", "cp1256", "cp1252", "latin-1"):
        try:
            return data.decode(enc)
        except UnicodeDecodeError:
            continue
    return data.decode("utf-8", errors="replace")


SCANNED_MIN_CHARS = 24
PDF_OCR = os.environ.get("RAG_PDF_OCR", "1") != "0"


def _ocr_page(page) -> str:
    """Read a page with no text layer (a scan) through the Windows OCR engine."""
    try:
        from .ocr import ocr_image

        png = page.get_pixmap(dpi=250).tobytes("png")
        return ocr_image(png)
    except Exception:
        return ""


def _pdf(data: bytes) -> list[Section]:
    try:
        import fitz  # PyMuPDF
    except ImportError:
        fitz = None
    if fitz is None:
        from pypdf import PdfReader

        reader = PdfReader(io.BytesIO(data))
        return [Section(page.extract_text() or "", f"p.{i}") for i, page in enumerate(reader.pages, 1)]

    out: list[Section] = []
    with fitz.open(stream=data, filetype="pdf") as doc:
        for index, page in enumerate(doc, 1):
            text = page.get_text("text")
            ref = f"p.{index}"
            # A page with almost no text and at least one image is a scan.
            if PDF_OCR and len(text.strip()) < SCANNED_MIN_CHARS and page.get_images():
                recognised = _ocr_page(page)
                if recognised.strip():
                    text = recognised
                    ref = f"p.{index} (OCR)"
            out.append(Section(text, ref))
    return out


def _docx(data: bytes) -> list[Section]:
    import xml.etree.ElementTree as ET

    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        try:
            xml = archive.read("word/document.xml")
        except KeyError as exc:
            raise ExtractError("This .docx file has no word/document.xml") from exc
    root = ET.fromstring(xml)
    body = root.find(f"{_W_NS}body")
    if body is None:
        return []

    parts: list[str] = []

    def para_text(node) -> str:
        return "".join(t.text or "" for t in node.iter(f"{_W_NS}t")).strip()

    def is_heading(node) -> bool:
        style = node.find(f"{_W_NS}pPr/{_W_NS}pStyle")
        if style is None:
            return False
        value = (style.get(f"{_W_NS}val") or "").lower()
        return value.startswith("heading") or value.startswith("title")

    def walk(node) -> None:
        for child in node:
            if child.tag == f"{_W_NS}p":
                text = para_text(child)
                if not text:
                    continue
                parts.append(("## " if is_heading(child) else "") + text)
            elif child.tag == f"{_W_NS}tbl":
                for row in child.iter(f"{_W_NS}tr"):
                    cells = []
                    for cell in row.findall(f"{_W_NS}tc"):
                        cells.append(" ".join(para_text(p) for p in cell.findall(f"{_W_NS}p")).strip())
                    line = " | ".join(c for c in cells if c)
                    if line:
                        parts.append(line)

    walk(body)
    return [Section("\n".join(parts), "doc")]


def _xlsx(data: bytes) -> list[Section]:
    import openpyxl

    workbook = openpyxl.load_workbook(io.BytesIO(data), read_only=True, data_only=True)
    out: list[Section] = []
    try:
        for sheet in workbook.worksheets:
            lines = [f"## {sheet.title}"]
            for row_index, row in enumerate(sheet.iter_rows(values_only=True), 1):
                if row_index > 5000:
                    lines.append("... (rest of the sheet is skipped)")
                    break
                cells = [str(c).strip() for c in row if c is not None and str(c).strip()]
                if cells:
                    lines.append(" | ".join(cells))
            if len(lines) > 1:
                out.append(Section("\n".join(lines), f"sheet:{sheet.title}"))
    finally:
        workbook.close()
    return out


def _html(data: bytes) -> list[Section]:
    from bs4 import BeautifulSoup

    soup = BeautifulSoup(_decode(data), "html.parser")
    for tag in soup(["script", "style", "noscript", "nav", "footer"]):
        tag.decompose()
    lines: list[str] = []
    for node in soup.find_all(["h1", "h2", "h3", "h4", "h5", "h6", "p", "li", "td", "th"]):
        text = node.get_text(" ", strip=True)
        if not text:
            continue
        lines.append("## " + text if node.name.startswith("h") else text)
    return [Section("\n".join(lines), "html")]


def _csv(data: bytes) -> list[Section]:
    text = _decode(data)
    rows = [line for line in text.splitlines() if line.strip()]
    return [Section("\n".join(rows), "table")]


def _image(data: bytes, filename: str) -> list[Section]:
    from .ocr import ocr_image

    text = ocr_image(data)
    if not text.strip():
        raise ExtractError(
            "No text found in the image. Make sure the scan is sharp, and that the "
            "Arabic OCR language pack is installed in Windows settings."
        )
    return [Section(text, "image")]


def _audio(data: bytes, filename: str) -> list[Section]:
    from .stt import transcribe

    return transcribe(data, filename)


def extract(data: bytes, filename: str) -> list[Section]:
    """Extract sections from a file. Raises ExtractError with a readable reason."""
    name = (filename or "file").lower()
    ext = "." + name.rsplit(".", 1)[-1] if "." in name else ""
    if not data:
        raise ExtractError("The file is empty.")
    try:
        if ext == ".pdf":
            sections = _pdf(data)
        elif ext == ".docx":
            sections = _docx(data)
        elif ext in {".xlsx", ".xlsm"}:
            sections = _xlsx(data)
        elif ext in {".html", ".htm"}:
            sections = _html(data)
        elif ext in {".csv", ".tsv"}:
            sections = _csv(data)
        elif ext in IMAGE_EXT:
            sections = _image(data, filename)
        elif ext in AUDIO_EXT:
            sections = _audio(data, filename)
        elif ext in TEXT_EXT:
            sections = [Section(_decode(data), "text")]
        elif ext == ".doc":
            raise ExtractError("Old .doc files are not supported. Save the file as .docx and try again.")
        else:
            raise ExtractError(
                f"Unsupported file type '{ext}'. Supported: PDF, DOCX, XLSX, TXT, MD, CSV, HTML, images, audio."
            )
    except ExtractError:
        raise
    except Exception as exc:  # libraries raise many different types
        raise ExtractError(f"Could not read {filename}: {type(exc).__name__}: {exc}") from exc

    cleaned = [Section(s.text, s.ref) for s in sections if s.text and s.text.strip()]
    for section in cleaned:
        section.text = repair_arabic_forms(re.sub(r"[ \t]+\n", "\n", section.text)).strip()
    return [s for s in cleaned if s.text]
