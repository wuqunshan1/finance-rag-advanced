import hashlib
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from backend.agent import FinanceAgent
from backend.chunker import chunk_pages
from backend.company import company_names
from backend.config import PDF_DIR
from backend.embeddings import EmbeddingClient
from backend.index_store import add_chunks, list_indexes, load_chunks, reset_collection, save_chunks
from backend.pdf_loader import load_pdf_pages
from backend.rag import AnswerGenerator
from backend.retrieval import hybrid_retrieve
from backend.rewrite import QuestionRewriter
from backend.source_check import report_year
from backend.tools import Toolbox


app = FastAPI(title="Finance RAG Advanced API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class AskRequest(BaseModel):
    collection_name: str
    question: str
    top_k: int = Field(default=5, ge=1, le=10)
    candidate_k: int = Field(default=12, ge=5, le=30)
    history: list[dict[str, Any]] = Field(default_factory=list)


class AgentRequest(BaseModel):
    question: str
    collection_names: list[str] = Field(default_factory=list, description="留空表示全部已上传的文档")
    top_k: int = Field(default=5, ge=1, le=10)
    candidate_k: int = Field(default=12, ge=5, le=30)
    history: list[dict[str, Any]] = Field(default_factory=list)


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.get("/documents")
def documents() -> dict:
    return {"documents": list_indexes()}


@app.post("/documents")
async def upload_document(
    file: UploadFile = File(...),
    chunk_size: int = Form(default=800),
    overlap: int = Form(default=120),
) -> dict:
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported")

    file_bytes = await file.read()
    collection_name = make_collection_name(file_bytes)
    pdf_path = PDF_DIR / file.filename
    pdf_path.write_bytes(file_bytes)

    pages = load_pdf_pages(pdf_path)
    chunks = chunk_pages(pages, chunk_size=chunk_size, overlap=overlap)

    reset_collection(collection_name)
    save_chunks(collection_name, chunks)

    embedding_client = EmbeddingClient()
    batch_size = 64
    for start in range(0, len(chunks), batch_size):
        batch = chunks[start : start + batch_size]
        embeddings = embedding_client.embed_texts([chunk["text"] for chunk in batch])
        add_chunks(collection_name, batch, embeddings)

    return {
        "collection_name": collection_name,
        "filename": file.filename,
        "page_count": len(pages),
        "chunk_count": len(chunks),
    }


@app.post("/ask")
def ask(request: AskRequest) -> dict:
    # 只用改写后的问题做检索；生成答案仍用原问题加历史
    search_question = QuestionRewriter().rewrite(request.question, request.history)
    contexts = hybrid_retrieve(
        collection_name=request.collection_name,
        question=search_question,
        top_k=request.top_k,
        candidate_k=request.candidate_k,
    )
    answer = AnswerGenerator().answer(request.question, contexts, request.history)
    return {
        "answer": answer,
        "contexts": contexts,
        "search_question": search_question,
    }


@app.post("/agent/ask")
def agent_ask(request: AgentRequest) -> dict:
    available = list_indexes()
    names = request.collection_names or available
    if missing := [name for name in names if name not in available]:
        raise HTTPException(status_code=404, detail=f"找不到文档：{missing}")
    indexes = {name: chunks for name in names if (chunks := load_chunks(name))}
    documents = {name: chunks[0]["source"] for name, chunks in indexes.items()}
    companies = {name: company_names([c["text"] for c in chunks]) for name, chunks in indexes.items()}
    report_years = {name: report_year([c["text"] for c in chunks]) for name, chunks in indexes.items()}
    if not documents:
        raise HTTPException(status_code=400, detail="请先上传文档")

    def search(collection_name: str, query: str) -> list[dict]:
        return hybrid_retrieve(collection_name, query, top_k=request.top_k, candidate_k=request.candidate_k)

    return FinanceAgent(Toolbox(documents, search, companies, report_years)).ask(request.question, request.history)


def make_collection_name(file_bytes: bytes) -> str:
    digest = hashlib.md5(file_bytes).hexdigest()[:12]
    return f"doc_{digest}"
