"""第一步演示：直接运行 `python main.py`，观察 RAG 每一步的输出。"""

from rag import RAGPipeline

SAMPLE_DOC = """DocQA 项目说明
DocQA 是一个基于 RAG 的技术文档问答助手。
上传文档后，系统会先把长文档切成 500 字左右的小块，相邻块保留 80 字重叠。
切分后的每一块会被转换成向量，并存入 ChromaDB 向量数据库。
用户提问时，系统把问题也转换成向量，在 ChromaDB 中检索最相似的 3 个片段。
检索到的片段会和用户问题一起拼成结构化 Prompt，再交给大模型生成回答。
回答会标注引用来源，例如 [1] 表示来自第一个命中的文档片段。
如果文档中没有足够信息，模型应该回答“文档中没有足够信息”，而不是编造答案。
第一步不接入真实 Embedding，只用本地哈希向量把完整链路跑通。
配置 DEEPSEEK_API_KEY 后，Mock 回答会自动切换成 DeepSeek 真实回答。
"""


def main() -> None:
    pipeline = RAGPipeline(collection_name="docqa-demo")
    pipeline.clear()
    chunk_count = pipeline.ingest(SAMPLE_DOC, source="docqa-intro.md")
    print(f"文档切分完成：{chunk_count} 块\n")

    questions = [
        "文档是怎么切成小块的？重叠多少？",
        "回答里为什么要标注 [1] 这样的编号？",
        "第一步为什么先用本地哈希向量？",
    ]
    for question in questions:
        result = pipeline.ask(question)
        print("=" * 70)
        print("问题：", question)
        print("回答模式：", result["mode"])
        print("命中片段：")
        for i, item in enumerate(result["sources"], 1):
            print(f"  [{i}] score={item.score:.3f} 来源={item.source} 第{item.chunk_index + 1}块")
            print("      ", item.text[:90].replace("\n", " "))
        print("Prompt 预览：", result["prompt"][:180].replace("\n", " "))
        print("回答：\n", result["answer"])


if __name__ == "__main__":
    main()
