"""One loader per input type. All return LangChain Documents
with metadata: source, location, url."""
import io
import ipaddress
import socket
from urllib.parse import urljoin, urlparse

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.config import MAX_BYTES

splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)


class IngestError(ValueError):
    pass


def _chunks(text, source, location, url=""):
    meta = {"source": source, "location": location, "url": url}
    return [Document(page_content=t, metadata=dict(meta)) for t in splitter.split_text(text)]


def load_pdf(data: bytes, name: str) -> list[Document]:
    from pypdf import PdfReader
    out = []
    for number, page in enumerate(PdfReader(io.BytesIO(data)).pages, 1):
        out += _chunks(page.extract_text() or "", name, f"page {number}")
    return out


def load_docx(data: bytes, name: str) -> list[Document]:
    """Word has no real pages, so we cite the heading. Tables are kept in order."""
    from docx import Document as WordFile
    from docx.table import Table
    out, heading, buffer = [], "Introduction", []

    def flush():
        out.extend(_chunks("\n".join(buffer), name, f"section: {heading}"))
        buffer.clear()

    for block in WordFile(io.BytesIO(data)).iter_inner_content():
        if isinstance(block, Table):
            buffer += [" | ".join(c.text for c in row.cells) for row in block.rows]
        elif block.style.name.startswith(("Heading", "Title")) and block.text.strip():
            flush()
            heading = block.text.strip()
            buffer.append(heading)
        else:
            buffer.append(block.text)
    flush()
    return out


def load_file(data: bytes, name: str) -> list[Document]:
    if len(data) > MAX_BYTES:
        raise IngestError(f"File is larger than {MAX_BYTES // (1024 * 1024)} MB.")
    kind = name.lower().rsplit(".", 1)[-1]
    loaders = {"pdf": load_pdf, "docx": load_docx}
    if kind not in loaders:
        raise IngestError("Only .pdf and .docx files are supported.")
    try:
        chunks = loaders[kind](data, name)
    except Exception as exc:
        raise IngestError(f"Could not read this {kind.upper()} file.") from exc
    if not chunks:
        raise IngestError("No text found. Is it a scanned image?")
    return chunks


def check_url(url: str) -> None:
    """Block non-web and private addresses (stops server-side request forgery)."""
    parts = urlparse(url)
    if parts.scheme not in ("http", "https") or not parts.hostname:
        raise IngestError("Enter a full http or https URL.")
    try:
        addresses = socket.getaddrinfo(parts.hostname, None)
    except socket.gaierror as exc:
        raise IngestError("That website address could not be found.") from exc
    if any(not ipaddress.ip_address(a[4][0]).is_global for a in addresses):
        raise IngestError("Private or local addresses are not allowed.")


def fetch(url: str) -> str:
    import requests
    for _ in range(4):  # follow redirects by hand so each hop is checked
        check_url(url)
        try:
            with requests.get(url, timeout=15, stream=True, allow_redirects=False,
                              headers={"User-Agent": "DocuMind/1.0"}) as r:
                if r.is_redirect:
                    url = urljoin(url, r.headers["Location"])
                    continue
                r.raise_for_status()
                if "html" not in r.headers.get("Content-Type", ""):
                    raise IngestError("The URL is not a web page.")
                body = b""
                for piece in r.iter_content(65536):
                    body += piece
                    if len(body) > MAX_BYTES:
                        raise IngestError("The web page is too large.")
                return body
        except requests.RequestException as exc:
            raise IngestError("Could not download that page.") from exc
    raise IngestError("Too many redirects.")


def load_url(url: str) -> list[Document]:
    import trafilatura
    html = fetch(url)
    text = trafilatura.extract(html, include_tables=True, favor_recall=True)
    if not text:
        raise IngestError("No article text found on that page.")
    meta = trafilatura.extract_metadata(html)
    title = (meta.title if meta else None) or url
    author = (meta.author if meta else None) or "unknown"
    header = f"Web page: {title}. Author: {author}. Site: {urlparse(url).hostname}."
    chunks = _chunks(text, url, title, url)
    for chunk in chunks:  # so every chunk can be found by title, author or site
        chunk.page_content = f"{header}\n{chunk.page_content}"
    return chunks
