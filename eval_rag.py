"""最小检索评测：检查 Top-3 结果是否命中预期文档片段。"""

import os
import tempfile

from rag import RAGPipeline, embed_texts

CORPUS = [
    (
        "redis.md",
        "Redis 是内存数据库，常用于缓存。Redis 支持字符串、哈希、列表等数据结构。",
    ),
    (
        "react.md",
        "React 是用于构建用户界面的前端库。React 组件可以用函数或类定义。",
    ),
    (
        "fastapi.md",
        "FastAPI 是基于 Python 的 Web 框架，适合构建 REST API。FastAPI 使用 Pydantic 做数据校验。",
    ),
    (
        "chroma.md",
        "ChromaDB 是向量数据库，用于存储 embedding 和原始文档片段。查询时返回最相似的片段。",
    ),
    (
        "vue.md",
        "Vue 是用于构建用户界面的前端框架，组件可以用单文件组件定义。",
    ),
    (
        "mysql.md",
        "MySQL 是关系型数据库，常用于存储业务数据和索引。",
    ),
    (
        "jwt.md",
        "JWT 鉴权用于接口校验，常配合 token 使用。",
    ),
]

CASES = [
    {"question": "Redis 用来做什么？", "source": "redis.md", "keyword": "缓存"},
    {"question": "React 组件怎么定义？", "source": "react.md", "keyword": "函数"},
    {"question": "FastAPI 用什么做数据校验？", "source": "fastapi.md", "keyword": "Pydantic"},
    {"question": "ChromaDB 存什么？", "source": "chroma.md", "keyword": "embedding"},
    {"question": "哪个数据库存向量？", "source": "chroma.md", "keyword": "向量数据库"},
    {"question": "哪个前端库用函数或类定义组件？", "source": "react.md", "keyword": "函数", "top_k": 1},
    {"question": "Python 的 Web 框架用什么做数据校验？", "source": "fastapi.md", "keyword": "Pydantic", "top_k": 1},
    {"question": "存文档片段的那个库叫什么？", "source": "chroma.md", "keyword": "ChromaDB", "top_k": 1},
    {"question": "哪个数据库存向量？", "source": "chroma.md", "keyword": "ChromaDB", "top_k": 1},
]


def main() -> None:
    mode = "siliconflow/bge-m3" if os.getenv("SILICONFLOW_API_KEY") else "hash（本地占位）"
    sample_dim = len(embed_texts(["维度检查"])[0])

    with tempfile.TemporaryDirectory() as tmp:
        pipeline = RAGPipeline(collection_name="eval-demo", persist_path=tmp)
        try:
            for source, text in CORPUS:
                pipeline.ingest(text, source=source)

            hits = 0
            print(f"Embedding: {mode}，维度：{sample_dim}")
            print("检索评测（Top-3）")
            print("=" * 60)
            for case in CASES:
                top_k = case.get("top_k", 3)
                results = pipeline.store.search(case["question"], top_k=top_k)
                matched = any(
                    result.source == case["source"] and case["keyword"] in result.text
                    for result in results
                )
                hits += int(matched)
                top = " > ".join(
                    f"{result.source}({result.score:.2f})" for result in results
                )
                status = "HIT " if matched else "MISS"
                print(f"{status} [Top-{top_k}] {case['question']}")
                print(f"      top: {top}")

            print("=" * 60)
            print(f"命中率：{hits}/{len(CASES)}")
        finally:
            pipeline.close()


if __name__ == "__main__":
    main()
