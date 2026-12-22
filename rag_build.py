"""建索引脚本：把 docs/knowledge.md 转成向量索引。

文档更新后重新运行一次即可：
    .venv\\Scripts\\python.exe rag_build.py
"""

from rag_core import build_index

if __name__ == "__main__":
    count = build_index()
    print(f"完成，共 {count} 个片段可检索。")
