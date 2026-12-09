"""DocQA 第一步：手写 RAG 最小链路。

数据流：文档 -> 切分 -> 向量化 -> ChromaDB -> 检索 -> Prompt -> LLM/Mock 回答。

当前 embedding 是本地确定性哈希向量，只用来把链路跑通；
接入真实 Embedding API 时，只需要替换 embed_texts() 一个函数。
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import urllib.error
import urllib.request
import uuid
from dataclasses import dataclass
from typing import Sequence

import chromadb

DEEPSEEK_CHAT_URL = "https://api.deepseek.com/v1/chat/completions"
DEFAULT_MODEL = "deepseek-chat"
EMBEDDING_DIM = 256
DEFAULT_COLLECTION = "docqa"
DEFAULT_PERSIST_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "chroma_data"
)
SILICONFLOW_EMBEDDINGS_URL = "https://api.siliconflow.cn/v1/embeddings"
SILICONFLOW_EMBEDDING_MODEL = "BAAI/bge-m3"
EMBEDDING_BATCH_SIZE = 32


@dataclass
class SearchResult:
    """一条检索命中，带着来源信息，后面前端要展示引用。"""

    text: str
    score: float
    source: str
    chunk_index: int


def split_text(text: str, chunk_size: int = 500, overlap: int = 80) -> list[str]:
    """把长文档切成小块；overlap 让相邻块有重叠，避免答案被切断。"""
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    if not text:
        return []
    if chunk_size <= 0:
        raise ValueError("chunk_size 必须大于 0")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap 必须 >= 0 且 < chunk_size")

    chunks: list[str] = []
    start = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end == len(text):
            break
        start = end - overlap
    return chunks


def _hash_embed_texts(texts: Sequence[str], dim: int = EMBEDDING_DIM) -> list[list[float]]:
    """本地字符二元组哈希占位向量：无 API 依赖，结果稳定。"""
    vectors: list[list[float]] = []
    for text in texts:
        counts = [0.0] * dim
        normalized = re.sub(r"\s+", "", text.lower())
        if normalized:
            for i in range(len(normalized) - 1):
                gram = normalized[i : i + 2]
                digest = hashlib.md5(gram.encode("utf-8")).digest()
                bucket = int.from_bytes(digest[:4], "big") % dim
                counts[bucket] += 1.0
        norm = sum(value * value for value in counts) ** 0.5
        vectors.append([value / norm for value in counts] if norm else counts)
    return vectors


def _siliconflow_embed_texts(texts: Sequence[str]) -> list[list[float]]:
    """调用硅基流动 Embedding API，把文本转成语义向量。"""
    api_key = os.getenv("SILICONFLOW_API_KEY")
    if not api_key:
        raise RuntimeError("没有配置 SILICONFLOW_API_KEY")

    model = os.getenv("SILICONFLOW_EMBEDDING_MODEL", SILICONFLOW_EMBEDDING_MODEL)
    vectors: list[list[float]] = []
    for start in range(0, len(texts), EMBEDDING_BATCH_SIZE):
        batch = [
            text if text.strip() else " "
            for text in texts[start : start + EMBEDDING_BATCH_SIZE]
        ]
        payload = json.dumps(
            {"model": model, "input": batch, "encoding_format": "float"}
        ).encode("utf-8")
        request = urllib.request.Request(
            SILICONFLOW_EMBEDDINGS_URL,
            data=payload,
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=30) as response:
                body = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"SiliconFlow Embedding HTTP {exc.code}: {detail}") from exc

        items = sorted(body["data"], key=lambda item: item["index"])
        vectors.extend([item["embedding"] for item in items])
    return vectors


def embed_texts(texts: Sequence[str], dim: int = EMBEDDING_DIM) -> list[list[float]]:
    """把文本变成向量：有 Key 走语义向量，没 Key 走本地哈希占位。"""
    if not texts:
        return []
    if os.getenv("SILICONFLOW_API_KEY"):
        return _siliconflow_embed_texts(texts)
    return _hash_embed_texts(texts, dim=dim)


class VectorStore:
    """用 ChromaDB 存向量、查相似片段；默认持久化到本地目录。"""

    def __init__(
        self,
        collection_name: str = DEFAULT_COLLECTION,
        persist_path: str = DEFAULT_PERSIST_PATH,
    ):
        self._client = chromadb.PersistentClient(path=persist_path)
        self._name = collection_name
        self._collection = self._client.get_or_create_collection(
            name=self._name,
            metadata={"hnsw:space": "cosine"},
        )

    def add(self, chunks: Sequence[str], source: str) -> None:
        if not chunks:
            return
        prefix = f"{source}-{uuid.uuid4().hex[:6]}"
        self._collection.add(
            ids=[f"{prefix}-{i}" for i in range(len(chunks))],
            documents=list(chunks),
            embeddings=embed_texts(chunks),
            metadatas=[
                {"source": source, "chunk_index": i} for i in range(len(chunks))
            ],
        )

    def search(self, question: str, top_k: int = 3) -> list[SearchResult]:
        count = self._collection.count()
        if count == 0 or top_k <= 0:
            return []
        result = self._collection.query(
            query_embeddings=embed_texts([question]),
            n_results=min(top_k, count),
            include=["documents", "distances", "metadatas"],
        )
        documents = result["documents"][0]
        distances = result["distances"][0]
        metadatas = result["metadatas"][0]
        return [
            SearchResult(
                text=document,
                score=1.0 - float(distance),  # cosine distance 越小越相似
                source=metadata["source"],
                chunk_index=int(metadata["chunk_index"]),
            )
            for document, distance, metadata in zip(documents, distances, metadatas)
        ]

    def list_documents(self) -> list[dict]:
        data = self._collection.get(include=["metadatas"])
        counts: dict[str, int] = {}
        for metadata in data["metadatas"]:
            source = metadata["source"]
            counts[source] = counts.get(source, 0) + 1
        return [
            {"source": source, "chunks": chunks}
            for source, chunks in sorted(counts.items())
        ]

    def clear(self) -> None:
        self._client.delete_collection(self._name)
        self._collection = self._client.get_or_create_collection(
            name=self._name,
            metadata={"hnsw:space": "cosine"},
        )

    def close(self) -> None:
        self._client.close()


def build_prompt(question: str, results: Sequence[SearchResult]) -> str:
    """把检索结果拼成结构化 Prompt，并要求模型按引用编号回答。"""
    if results:
        context = "\n\n".join(
            f"[{i}] 来源：{item.source}（第 {item.chunk_index + 1} 块）\n{item.text}"
            for i, item in enumerate(results, 1)
        )
    else:
        context = "（没有检索到相关资料）"

    return f"""你是一个技术文档问答助手。请只根据下面的“参考资料”回答问题。

参考资料：
{context}

用户问题：
{question}

回答要求：
1. 只使用参考资料中的信息，不要编造。
2. 每个结论后面用 [编号] 标注来源，例如：支持 JWT 鉴权 [1]。
3. 如果资料不足以回答，直接说“文档中没有足够信息”。
4. 用中文，简洁分点。"""


def call_deepseek(prompt: str, api_key: str | None = None, model: str | None = None) -> str:
    """调用 DeepSeek Chat Completions；只用标准库，不额外装 SDK。"""
    key = api_key or os.getenv("DEEPSEEK_API_KEY")
    if not key:
        raise RuntimeError("没有配置 DEEPSEEK_API_KEY")

    payload = json.dumps(
        {
            "model": model or os.getenv("DEEPSEEK_MODEL", DEFAULT_MODEL),
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.2,
            "stream": False,
        }
    ).encode("utf-8")
    request = urllib.request.Request(
        DEEPSEEK_CHAT_URL,
        data=payload,
        headers={
            "Authorization": f"Bearer {key}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            body = json.loads(response.read().decode("utf-8"))
        return body["choices"][0]["message"]["content"].strip()
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"DeepSeek 返回 HTTP {exc.code}: {detail}") from exc


def mock_answer(results: Sequence[SearchResult]) -> str:
    """没配 API Key 时的本地兜底答复，只用于验证链路。"""
    if not results:
        return "文档中没有足够信息。"
    lines = ["【Mock 回答】本地兜底输出，配置 DEEPSEEK_API_KEY 后会换成真实模型。"]
    for i, item in enumerate(results, 1):
        snippet = item.text[:120].replace("\n", " ")
        lines.append(f"[{i}] {snippet}...")
    lines.append("结论：以上片段与问题相关，请人工核对。")
    return "\n".join(lines)


class RAGPipeline:
    """把五步串成一个对象，后面 FastAPI 直接调用 ingest() 和 ask()。"""

    def __init__(
        self,
        collection_name: str = DEFAULT_COLLECTION,
        persist_path: str = DEFAULT_PERSIST_PATH,
    ):
        self.store = VectorStore(
            collection_name=collection_name,
            persist_path=persist_path,
        )
        self.chunks: list[str] = []

    def ingest(self, text: str, source: str) -> int:
        self.chunks = split_text(text)
        self.store.add(self.chunks, source=source)
        return len(self.chunks)

    def list_documents(self) -> list[dict]:
        return self.store.list_documents()

    def clear(self) -> None:
        self.store.clear()
        self.chunks = []

    def close(self) -> None:
        self.store.close()

    def ask(self, question: str, top_k: int = 3) -> dict:
        results = self.store.search(question, top_k=top_k)
        prompt = build_prompt(question, results)

        if os.getenv("DEEPSEEK_API_KEY"):
            answer = call_deepseek(prompt)
            mode = "deepseek"
        else:
            answer = mock_answer(results)
            mode = "mock"

        return {
            "question": question,
            "sources": results,
            "prompt": prompt,
            "answer": answer,
            "mode": mode,
        }
