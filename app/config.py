"""All settings come from environment variables. No keys in code."""
import os

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY", "")
CHAT_MODEL = os.getenv("CHAT_MODEL", "gemini-3.5-flash-lite")
EMBED_MODEL = os.getenv("EMBED_MODEL", "gemini-embedding-2")
CHROMA_DIR = os.getenv("CHROMA_DIR", "data/chroma")
MAX_BYTES = int(os.getenv("MAX_MB", "10")) * 1024 * 1024
USE_RERANKER = os.getenv("USE_RERANKER", "true").lower() == "true"
