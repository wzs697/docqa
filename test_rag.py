"""第一步的自检：确认切分、检索、Prompt、持久化链路都没断。"""

import tempfile
import uuid

import pytest

from rag import RAGPipeline, SearchResult, build_prompt, embed_texts, split_text


@pytest.fixture
def pipeline():
    with tempfile.TemporaryDirectory() as tmp:
        instance = RAGPipeline(
            collection_name=f"test-{uuid.uuid4().hex[:8]}",
            persist_path=tmp,
        )
        try:
            yield instance
        finally:
            instance.close()


def test_split_text_has_overlap() -> None:
    chunks = split_text("0123456789", chunk_size=4, overlap=1)
    assert chunks[0] == "0123"
    assert chunks[1] == "3456"


def test_embed_texts_is_normalized() -> None:
    vectors = embed_texts(["Redis 缓存", "React 组件"])
    assert len(vectors) == 2
    assert len(vectors[0]) == len(vectors[1])
    assert 0.99 <= sum(v * v for v in vectors[0]) <= 1.01


def test_vector_store_retrieves_relevant_chunk(pipeline) -> None:
    pipeline.ingest(
        "Redis 是内存数据库，常用于缓存。React 是用于构建界面的前端库。",
        source="notes.md",
    )
    results = pipeline.ask("Redis 用来做什么？")["sources"]
    assert results
    assert "Redis" in results[0].text


def test_prompt_contains_citations() -> None:
    results = [SearchResult("支持 JWT 鉴权。", 0.9, "auth.md", 0)]
    prompt = build_prompt("支持什么鉴权？", results)
    assert "[1]" in prompt
    assert "auth.md" in prompt


def test_pipeline_returns_answer_and_sources(pipeline) -> None:
    chunk_count = pipeline.ingest("DocQA 使用 ChromaDB 存向量。", source="intro.md")
    result = pipeline.ask("用什么存向量？")
    assert chunk_count == 1
    assert result["sources"]
    assert result["answer"]
    assert result["mode"] in {"mock", "deepseek"}


def test_list_and_clear_documents(pipeline) -> None:
    pipeline.ingest("Redis 缓存。", source="a.md")
    pipeline.ingest("React 组件。", source="b.md")
    docs = pipeline.list_documents()
    assert {item["source"] for item in docs} == {"a.md", "b.md"}
    pipeline.clear()
    assert pipeline.list_documents() == []
