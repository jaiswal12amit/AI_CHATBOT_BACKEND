from typing import Literal

from pydantic import BaseModel, Field


class Message(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(max_length=8000)


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    history: list[Message] = Field(default=[], max_length=20)
    sources: list[str] = []


class SearchRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    mode: Literal["hybrid", "vector", "keyword"] = "hybrid"
    rerank: bool = True


class UrlRequest(BaseModel):
    url: str = Field(max_length=2000)


class Source(BaseModel):
    number: int
    source: str
    location: str
    url: str
    snippet: str


class ChatResponse(BaseModel):
    answer: str
    sources: list[Source]
