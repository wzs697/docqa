"""DocQA API 层：把 rag.py 的 RAGPipeline 暴露成 HTTP 接口。"""

from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from agent import chat_with_tools
from rag import RAGPipeline

app = FastAPI(title="DocQA API", version="0.1.0")
pipeline = RAGPipeline()
WEB_DIST = Path(__file__).resolve().parent / "web" / "dist"


class IngestRequest(BaseModel):
    text: str
    source: str = "uploaded.md"


class IngestResponse(BaseModel):
    chunks: int
    source: str


class DocumentItem(BaseModel):
    source: str
    chunks: int


class ClearResponse(BaseModel):
    deleted: bool


class AskRequest(BaseModel):
    question: str
    top_k: int = Field(default=3, ge=1, le=10)


class SourceItem(BaseModel):
    text: str
    score: float
    source: str
    chunk_index: int


class AskResponse(BaseModel):
    question: str
    answer: str
    mode: str
    sources: list[SourceItem]
    prompt: str


class ChatRequest(BaseModel):
    question: str


class ChatResponse(BaseModel):
    answer: str
    tool_calls: list[str]
    tool_results: list[str]


@app.post("/ingest", response_model=IngestResponse)
def ingest(payload: IngestRequest) -> IngestResponse:
    chunk_count = pipeline.ingest(payload.text, source=payload.source)
    return {"chunks": chunk_count, "source": payload.source}


@app.post("/ask", response_model=AskResponse)
def ask(payload: AskRequest) -> AskResponse:
    result = pipeline.ask(payload.question, top_k=payload.top_k)
    return {
        "question": result["question"],
        "answer": result["answer"],
        "mode": result["mode"],
        "sources": [
            {
                "text": item.text,
                "score": item.score,
                "source": item.source,
                "chunk_index": item.chunk_index,
            }
            for item in result["sources"]
        ],
        "prompt": result["prompt"],
    }


@app.get("/documents", response_model=list[DocumentItem])
def documents() -> list[DocumentItem]:
    return pipeline.list_documents()


@app.delete("/documents", response_model=ClearResponse)
def clear_documents() -> ClearResponse:
    pipeline.clear()
    return {"deleted": True}


@app.post("/chat", response_model=ChatResponse)
def chat(payload: ChatRequest) -> ChatResponse:
    return chat_with_tools(payload.question, pipeline)


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


if (WEB_DIST / "assets").exists():
    app.mount("/assets", StaticFiles(directory=WEB_DIST / "assets"), name="assets")


@app.get("/{full_path:path}", include_in_schema=False, response_model=None)
def frontend(full_path: str) -> FileResponse | dict:
    index = WEB_DIST / "index.html"
    if index.exists():
        return FileResponse(index)
    return {"detail": "前端未构建"}
