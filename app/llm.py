"""Gemini through LangChain, plus one retry helper for rate limits."""
import time

from app import config

BUSY = ("429", "500", "502", "503", "504", "RESOURCE_EXHAUSTED", "UNAVAILABLE")


class LLMError(RuntimeError):
    pass


def with_retry(call, waits=(5, 10, 20, 40)):
    for wait in (*waits, None):
        try:
            return call()
        except Exception as exc:
            busy = any(code in str(exc) for code in BUSY)
            if not busy:
                raise LLMError("Gemini request failed. Check the key and model names.") from exc
            if wait is None:
                raise LLMError("Gemini is busy or rate limited. Try again shortly.") from exc
            time.sleep(wait)


def chat_model():
    from langchain_google_genai import ChatGoogleGenerativeAI
    return ChatGoogleGenerativeAI(model=config.CHAT_MODEL, timeout=60, max_retries=1,
                                  google_api_key=config.GOOGLE_API_KEY)


def embeddings():
    from langchain_google_genai import GoogleGenerativeAIEmbeddings
    return GoogleGenerativeAIEmbeddings(model=config.EMBED_MODEL,
                                        google_api_key=config.GOOGLE_API_KEY)
