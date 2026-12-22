"""阶段 2：用 FastAPI 把多轮对话封装成 Web 接口。

启动服务（在项目根目录 ai-starter 下执行）：
    .venv\\Scripts\\python.exe -m uvicorn api:app --reload --port 8000

然后打开交互式文档：http://127.0.0.1:8000/docs

接口一览：
    GET  /             聊天网页（作品集前端）
    GET  /health       健康检查
    POST /chat         非流式对话（先理解这个流程）
    POST /chat/stream  流式对话（SSE，逐字返回）
    POST /rag/ask      RAG 文档问答（基于 docs/knowledge.md）
    POST /rag/rebuild  重建向量索引（文档更新后调用）
"""

import json
import os
from pathlib import Path
from typing import List

from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from openai import OpenAI
from pydantic import BaseModel, Field

from rag_core import answer_question, build_index

load_dotenv()

api_key = os.getenv("OPENAI_API_KEY")
if not api_key or api_key.startswith("sk-your-key"):
    raise SystemExit("请先在 .env 填入真实 API Key")

client = OpenAI(
    api_key=api_key,
    base_url=os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1"),
)
model = os.getenv("MODEL_NAME", "qwen-plus")

# system 消息：设定角色与风格，改这里就能改变助手的"人设"
SYSTEM_PROMPT = {
    "role": "system",
    "content": "你是一个简洁、友好的 Python 学习助手，回答控制在两句话以内。",
}

app = FastAPI(title="AI 对话 API", version="1.0")

# 允许跨域：这样网页即使用 file:// 或预览面板地址打开，也能调用本服务
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

WEB_INDEX = Path(__file__).parent / "web" / "index.html"


# ---------- 数据模型：定义请求和响应的 JSON 结构 ----------
class Message(BaseModel):
    role: str = Field(..., description="角色：user 或 assistant")
    content: str = Field(..., description="消息内容")


class ChatRequest(BaseModel):
    message: str = Field(..., description="用户本轮输入")
    history: List[Message] = Field(default_factory=list, description="之前的对话历史")


class ChatResponse(BaseModel):
    reply: str = Field(..., description="模型回复")
    history: List[Message] = Field(..., description="拼接后的完整历史，供下一轮带回")


class RagRequest(BaseModel):
    question: str = Field(..., description="要问的问题")
    top_k: int = Field(default=3, description="检索的片段数量，默认 3")


class RagResponse(BaseModel):
    question: str
    answer: str = Field(..., description="基于文档生成的答案")
    sources: List[dict] = Field(..., description="命中的原文片段及相似度")


def build_messages(req: ChatRequest) -> list:
    """把 system + 历史 + 本轮输入拼成 OpenAI 格式的 messages。"""
    messages = [SYSTEM_PROMPT]
    messages.extend({"role": m.role, "content": m.content} for m in req.history)
    messages.append({"role": "user", "content": req.message})
    return messages


# ---------- 接口 ----------
@app.get("/")
def index():
    """聊天网页：作品集的前端入口。"""
    return FileResponse(WEB_INDEX)


@app.get("/health")
def health():
    return {
        "message": "AI 对话 API 已运行",
        "docs": "/docs",
        "web": "/",
        "endpoints": ["/chat", "/chat/stream", "/rag/ask", "/rag/rebuild"],
        "model": model,
    }


@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest):
    """非流式对话：一次性返回完整回复。"""
    resp = client.chat.completions.create(
        model=model,
        messages=build_messages(req),
    )
    reply = resp.choices[0].message.content

    # 把本轮问答追加进历史，客户端下一轮把它原样传回来即可实现多轮
    new_history = [
        *req.history,
        Message(role="user", content=req.message),
        Message(role="assistant", content=reply),
    ]
    return ChatResponse(reply=reply, history=new_history)


@app.post("/chat/stream")
def chat_stream(req: ChatRequest):
    """流式对话：以 SSE（Server-Sent Events）逐字返回。"""
    def generate():
        stream = client.chat.completions.create(
            model=model,
            messages=build_messages(req),
            stream=True,
        )
        for chunk in stream:
            if chunk.choices and chunk.choices[0].delta.content:
                piece = chunk.choices[0].delta.content
                # SSE 每条消息格式：data: <内容>\n\n
                yield "data: " + json.dumps({"content": piece}, ensure_ascii=False) + "\n\n"
        yield "data: [DONE]\n\n"

    return StreamingResponse(generate(), media_type="text/event-stream")


@app.post("/rag/ask", response_model=RagResponse)
def rag_ask(req: RagRequest):
    """RAG 文档问答：先从文档检索相关片段，再让模型基于片段回答。"""
    return answer_question(req.question, req.top_k)


@app.post("/rag/rebuild")
def rag_rebuild():
    """重建向量索引：修改 docs/knowledge.md 后调用一次。"""
    count = build_index()
    return {"message": "索引已重建", "chunks": count}
