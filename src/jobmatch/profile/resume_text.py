"""Get plain text out of an uploaded resume (PDF or DOCX).

Uploads are untrusted input, so every step has a limit:
  - file size (checked before parsing),
  - for DOCX (a zip file): the total UNcompressed size, against zip bombs,
  - for PDF: page count, and each page's content-stream size before text
    extraction (pypdf's docs warn extraction parses the whole stream and a
    huge one can need gigabytes of RAM),
  - the length of the text we keep.

Libraries (docs read for the installed versions):
  pypdf 7.x       https://pypdf.readthedocs.io/en/stable/user/extract-text.html
                  https://pypdf.readthedocs.io/en/stable/user/security.html
  python-docx 1.x https://python-docx.readthedocs.io/en/latest/

Scanned resumes (images only) yield no text: pypdf is not OCR. We report
that clearly instead of sending an empty resume to the LLM.
"""

import io
import zipfile

MAX_FILE_BYTES = 5 * 1024 * 1024  # 5 MB: generous for a resume
MAX_UNZIPPED_BYTES = 50 * 1024 * 1024
MAX_PDF_PAGES = 10
MAX_PAGE_STREAM_BYTES = 5 * 1024 * 1024
MAX_TEXT_CHARS = 20_000  # ~5k tokens: a long resume, and a bounded LLM cost

PDF_TYPES = {"application/pdf"}
DOCX_TYPES = {"application/vnd.openxmlformats-officedocument.wordprocessingml.document"}


class ResumeError(ValueError):
    """The file can't be used. The message is safe to show to the user."""


def extract_text(data: bytes, filename: str, content_type: str | None) -> str:
    if len(data) > MAX_FILE_BYTES:
        raise ResumeError(f"File is too large (max {MAX_FILE_BYTES // (1024 * 1024)} MB).")
    kind = _file_kind(data, filename, content_type)
    text = _pdf_text(data) if kind == "pdf" else _docx_text(data)
    text = "\n".join(line.strip() for line in text.splitlines() if line.strip())
    if len(text) < 50:
        raise ResumeError(
            "Couldn't find text in this file. If it's a scanned image, "
            "please upload a PDF or DOCX with selectable text."
        )
    return text[:MAX_TEXT_CHARS]


def _file_kind(data: bytes, filename: str, content_type: str | None) -> str:
    """Decide by the file's first bytes ("magic number"), not just its name.

    A PDF starts with "%PDF-"; a DOCX is a zip file, starting with "PK".
    The name and declared type are only cross-checked: both come from the client.
    """
    name = filename.lower()
    if data.startswith(b"%PDF-") and (name.endswith(".pdf") or content_type in PDF_TYPES):
        return "pdf"
    if data.startswith(b"PK") and (name.endswith(".docx") or content_type in DOCX_TYPES):
        return "docx"
    raise ResumeError("Please upload a PDF or a DOCX file.")


def _pdf_text(data: bytes) -> str:
    from pypdf import PdfReader
    from pypdf.errors import PyPdfError

    try:
        reader = PdfReader(io.BytesIO(data))
        if reader.is_encrypted:
            raise ResumeError("This PDF is password-protected. Please upload an unlocked copy.")
        if len(reader.pages) > MAX_PDF_PAGES:
            raise ResumeError(f"Resume is too long (max {MAX_PDF_PAGES} pages).")
        pages = []
        for page in reader.pages:
            contents = page.get_contents()
            if contents is not None and len(contents.get_data()) > MAX_PAGE_STREAM_BYTES:
                raise ResumeError("This PDF has an unusually large page and can't be read.")
            pages.append(page.extract_text())
        return "\n".join(pages)
    except PyPdfError as exc:  # pypdf's base exception: malformed or hostile file
        raise ResumeError("This PDF couldn't be read. Is the file damaged?") from exc


def _docx_text(data: bytes) -> str:
    from docx import Document
    from docx.opc.exceptions import PackageNotFoundError

    try:
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            # file_size is the uncompressed size each entry declares. If an entry
            # lies, reading it fails a size/CRC check (BadZipFile), caught below.
            unzipped = sum(info.file_size for info in archive.infolist())
    except zipfile.BadZipFile as exc:
        raise ResumeError("This DOCX file couldn't be read. Is the file damaged?") from exc
    if unzipped > MAX_UNZIPPED_BYTES:
        raise ResumeError("This DOCX file is too large once unpacked.")

    try:
        document = Document(io.BytesIO(data))
    except (PackageNotFoundError, zipfile.BadZipFile, KeyError, ValueError) as exc:
        # ValueError: a zip that isn't a Word document (e.g. a renamed .xlsx).
        raise ResumeError("This DOCX file couldn't be read. Is the file damaged?") from exc

    lines = [paragraph.text for paragraph in document.paragraphs]
    # Many resume templates put everything in tables; read their cells too.
    for table in document.tables:
        for row in table.rows:
            lines.append(" | ".join(cell.text for cell in row.cells))
    return "\n".join(lines)
