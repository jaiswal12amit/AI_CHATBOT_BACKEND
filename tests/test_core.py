import io
import unittest
from types import SimpleNamespace

from docx import Document as WordFile
from langchain_core.documents import Document
from reportlab.pdfgen import canvas

from app import rag
from app.ingest import loaders
from app.retrieval.fusion import rrf
from app.retrieval.search import search


class FakeLLM:
    def __init__(self, reply="Ten days [1]."):
        self.reply = reply

    def invoke(self, messages):
        return SimpleNamespace(text=self.reply)


class FakeStore:
    """No network: vector search returns the first k, so keywords must do the work."""
    def __init__(self, chunks):
        for i, c in enumerate(chunks):
            c.metadata["id"] = str(i)
        self.chunks = chunks

    def get(self, sources=None):
        return self.chunks

    def similar(self, query, k, sources=None):
        return self.chunks[:k]


def chunk(text):
    meta = {"source": "a.pdf", "location": "page 1", "url": ""}
    return Document(page_content=text, metadata=meta)


class CoreTests(unittest.TestCase):
    def test_pdf_cites_page(self):
        buf = io.BytesIO()
        pdf = canvas.Canvas(buf)
        for text in ("first page", "notice period"):
            pdf.drawString(50, 700, text)
            pdf.showPage()
        pdf.save()
        chunks = loaders.load_file(buf.getvalue(), "x.pdf")
        self.assertEqual(chunks[1].metadata["location"], "page 2")

    def test_docx_cites_heading_and_reads_tables(self):
        doc, buf = WordFile(), io.BytesIO()
        doc.add_heading("Leave Policy", 1)
        doc.add_paragraph("Casual leave is 10 days.")
        table = doc.add_table(rows=1, cols=2)
        table.rows[0].cells[0].text, table.rows[0].cells[1].text = "Earned", "15"
        doc.save(buf)
        chunks = loaders.load_file(buf.getvalue(), "x.docx")
        self.assertEqual(chunks[0].metadata["location"], "section: Leave Policy")
        self.assertIn("Earned | 15", chunks[0].page_content)

    def test_bad_files_rejected(self):
        for data, name in ((b"x", "a.exe"), (b"junk", "a.pdf"),
                           (b"x" * (loaders.MAX_BYTES + 1), "a.pdf")):
            with self.assertRaises(loaders.IngestError):
                loaders.load_file(data, name)

    def test_private_urls_blocked(self):
        for url in ("file:///etc/passwd", "http://127.0.0.1", "http://169.254.169.254"):
            with self.assertRaises(loaders.IngestError):
                loaders.check_url(url)

    def test_rrf_rewards_agreement(self):
        self.assertEqual(rrf([[1, 2], [2, 3]])[0], 2)

    def test_hybrid_finds_exact_code(self):
        chunks = [chunk("general leave rules") for _ in range(30)] + [chunk("Clause HR-204: travel")]
        found = search("HR-204", FakeStore(chunks))
        self.assertIn("HR-204", " ".join(d.page_content for d in found))

    def test_only_cited_sources_returned(self):
        result = rag.answer("leave?", [], FakeStore([chunk("leave"), chunk("pay")]), FakeLLM())
        self.assertEqual([s["number"] for s in result["sources"]], [1])

    def test_no_sources_when_not_found(self):
        result = rag.answer("x?", [], FakeStore([chunk("leave")]), FakeLLM(rag.NOT_FOUND))
        self.assertEqual(result["sources"], [])

    def test_new_topic_is_not_rewritten(self):
        history = [{"role": "user", "content": "What projects are listed?"}]
        self.assertEqual(rag.standalone("What are lists", history, None), "What are lists")

    def test_follow_up_is_rewritten(self):
        history = [{"role": "user", "content": "Tell me about lists"}]
        llm = FakeLLM("How do I sort a list?")
        self.assertEqual(rag.standalone("How do I sort them?", history, llm),
                         "How do I sort a list?")

    def test_same_page_is_one_source_and_renumbered(self):
        other = chunk("tutorial")
        other.metadata["source"] = "web"
        groups = rag.group_by_place([other, chunk("a"), chunk("b")])
        text, sources = rag.renumber("Projects [2].", groups)
        self.assertEqual((len(groups), text, len(sources)), (2, "Projects [1].", 1))

    def test_code_indexes_are_not_removed(self):
        text = "Starts at [0]. Use `x[1]` and\n```\nprint(a[1])\n```\nSee [1]."
        result, sources = rag.renumber(text, [[chunk("a")]])
        self.assertEqual(result, text)
        self.assertEqual(len(sources), 1)

    def test_snippet_shows_the_supporting_text(self):
        page = chunk("Name and phone number\n" + "filler line\n" * 40 +
                     "Technical Skills: SQL, Python, React")
        _, sources = rag.renumber("Skills: SQL, Python, React [1]", [[page]])
        self.assertIn("Technical Skills", sources[0]["snippet"])


if __name__ == "__main__":
    unittest.main()
