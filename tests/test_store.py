"""Real Chroma with fake embeddings: needs the packages, not an API key."""
import tempfile
import unittest

from langchain_core.documents import Document
from langchain_core.embeddings import DeterministicFakeEmbedding

from app.store import VectorStore


class StoreTests(unittest.TestCase):
    def test_replace_filter_and_delete(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
            store = VectorStore(folder, DeterministicFakeEmbedding(size=16))
            for _ in range(2):
                store.add([Document(page_content="hi", metadata={
                    "source": "a.pdf", "location": "page 1", "url": ""})])
            self.assertEqual(store.documents(), [{"source": "a.pdf", "chunks": 1}])
            self.assertEqual(len(store.similar("hi", 5, ["a.pdf"])), 1)
            self.assertTrue(store.delete("a.pdf"))
            self.assertEqual(store.get(), [])
