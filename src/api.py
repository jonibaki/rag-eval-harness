"""FastAPI surface. POST /query -> {answer, citations, grounded}."""
from __future__ import annotations
from fastapi import FastAPI
from pydantic import BaseModel
from .retrieval import get_retriever
from .generate import answer as generate_answer
from .config import settings

app = FastAPI(title="natipost-docs-rag")


class QueryIn(BaseModel):
    question: str
    config: str = "naive"   # "naive" | "hybrid"
    k: int | None = None


class QueryOut(BaseModel):
    answer: str
    citations: list[int]
    grounded: bool


@app.post("/query", response_model=QueryOut)
def query(q: QueryIn) -> QueryOut:
    retriever = get_retriever(q.config)
    chunks = retriever.retrieve(q.question, q.k or settings.top_k)
    a = generate_answer(q.question, chunks)
    return QueryOut(answer=a.answer, citations=a.citations, grounded=a.grounded)


@app.get("/health")
def health() -> dict:
    return {"ok": True}
