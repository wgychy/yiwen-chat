"""RAG 核心逻辑：文档切分、向量化、检索、生成。

被 rag_build.py（建索引）和 api.py（在线问答）共同复用。
"""

import os
from pathlib import Path

import numpy as np
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

BASE_DIR = Path(__file__).parent
INDEX_FILE = BASE_DIR / "rag_index.npz"
DOC_FILE = BASE_DIR / "docs" / "knowledge.md"

EMBED_MODEL = "qwen3.7-text-embedding-flash"  # 百炼嵌入模型

api_key = os.getenv("OPENAI_API_KEY")
if not api_key or api_key.startswith("sk-your-key"):
    raise SystemExit("请先在 .env 填入真实 API Key")

client = OpenAI(
    api_key=api_key,
    base_url=os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1"),
)
model = os.getenv("MODEL_NAME", "qwen-plus")


def split_document(text: str, chunk_size: int = 360, overlap: int = 80) -> list[str]:
    """按字符把长文档切成重叠的小块，保证跨块的语义不断裂。"""
    text = text.strip()
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        if end >= len(text):
            break
        start = end - overlap  # 下一块回退 overlap 个字符，形成重叠
    return chunks


def embed_texts(texts: list[str]) -> np.ndarray:
    """调用嵌入接口，把文本转成向量矩阵 (n, dim)。"""
    resp = client.embeddings.create(model=EMBED_MODEL, input=texts)
    vectors = [item.embedding for item in resp.data]
    return np.array(vectors, dtype=np.float32)


def build_index(doc_path: Path = DOC_FILE, index_path: Path = INDEX_FILE) -> int:
    """读取文档 → 切块 → 向量化 → 保存索引，返回切块数量。"""
    text = doc_path.read_text(encoding="utf-8")
    chunks = split_document(text)
    print(f"文档共 {len(text)} 字，切成 {len(chunks)} 块，正在生成向量...")

    vectors = embed_texts(chunks)

    # 归一化向量，之后检索可直接用点积当余弦相似度
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    vectors = vectors / norms

    np.savez_compressed(index_path, vectors=vectors, chunks=np.array(chunks))
    print(f"索引已保存到 {index_path.name}，向量维度 {vectors.shape[1]}")
    return len(chunks)


def load_index(index_path: Path = INDEX_FILE):
    if not index_path.exists():
        raise FileNotFoundError("索引不存在，请先运行 rag_build.py 建立索引")
    data = np.load(index_path, allow_pickle=True)
    return data["vectors"], data["chunks"]


def retrieve(question: str, top_k: int = 3):
    """检索与问题最相关的 top_k 个片段，返回 (片段, 相似度) 列表。"""
    vectors, chunks = load_index()
    q_vec = embed_texts([question])[0]
    q_vec = q_vec / np.linalg.norm(q_vec)  # 归一化

    scores = vectors @ q_vec  # 归一化后的点积 = 余弦相似度
    top_idx = np.argsort(scores)[::-1][:top_k]
    return [(chunks[i], float(scores[i])) for i in top_idx], chunks


def answer_question(question: str, top_k: int = 3) -> dict:
    """RAG 完整流程：检索 → 拼装上下文 → 让模型基于资料回答。"""
    hits, _ = retrieve(question, top_k)

    # 把检索到的片段拼成上下文
    context = "\n\n---\n\n".join(
        f"[片段 {i + 1}]（相关度 {score:.2f}）\n{chunk}"
        for i, (chunk, score) in enumerate(hits)
    )

    messages = [
        {
            "role": "system",
            "content": (
                "你是一个文档问答助手。请严格依据提供的参考资料回答问题，"
                "如果资料中没有答案，就明确说'资料中未提及'，不要编造。"
            ),
        },
        {
            "role": "user",
            "content": f"参考资料：\n{context}\n\n问题：{question}",
        },
    ]

    resp = client.chat.completions.create(model=model, messages=messages)
    return {
        "question": question,
        "answer": resp.choices[0].message.content,
        "sources": [
            {"text": chunk, "score": round(score, 3)} for chunk, score in hits
        ],
    }
