# 一问（YiWen）

> 基于 FastAPI 与大模型的智能对话与 RAG 文档问答系统，支持 SSE 流式输出、多轮上下文记忆与私有知识库问答，并提供零依赖的单页 Web 聊天界面。

本项目是一个完整的 AI 应用开发实践：从调用大模型 API 开始，逐步实现多轮对话、流式输出、检索增强生成（RAG），最终封装为 Web 服务并配上前端界面。所有代码可直接运行，适合作为 AI 应用开发的入门与作品集项目。

## 功能特性

- **流式对话**：基于 SSE 逐字输出模型回复，带打字机效果
- **多轮上下文**：维护会话历史，模型能记住前文对话
- **RAG 文档问答**：文档切块 → 云端 Embedding → 向量检索 → 约束式生成，答案附带原文来源，对文档外问题如实拒答
- **Web 聊天界面**：单文件原生实现，支持深浅双主题、Markdown 渲染、代码块高亮与复制、移动端适配
- **完整 API**：提供健康检查、非流式/流式对话、RAG 问答、索引重建等接口，附带 Swagger 交互文档

## 技术栈

| 类别 | 技术 |
| --- | --- |
| 后端 | Python 3.12 / FastAPI / uvicorn |
| 大模型 | 通义千问 qwen-flash（OpenAI 兼容接口） |
| 检索 | 云端 Embedding + NumPy 余弦相似度 |
| 前端 | 原生 HTML / CSS / JavaScript（无框架、无外部依赖） |
| 工具 | Git / python-dotenv / httpx |

## 快速开始

### 环境要求

- Python 3.12
- 一个大模型 API Key（本项目使用阿里云百炼的通义千问，也可替换为其他 OpenAI 兼容服务）

### 运行步骤

```bash
# 1. 进入项目目录
cd ai-starter

# 2. 创建并激活虚拟环境
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate

# 3. 安装依赖
pip install -r requirements.txt

# 4. 配置 API Key：复制示例文件后编辑，填入你自己的 Key
copy .env.example .env        # macOS/Linux 用: cp .env.example .env
```

编辑 `.env`，按你使用的服务填写：

```env
OPENAI_API_KEY=你的APIKey
OPENAI_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1
MODEL_NAME=qwen-flash
```

```bash
# 5. 构建知识库索引（RAG 问答需要）
python rag_build.py

# 6. 启动服务
uvicorn api:app --reload --port 8000
```

启动后访问：

```
http://127.0.0.1:8000/          聊天界面
http://127.0.0.1:8000/docs      Swagger 接口文档
```

> 如需精确复现依赖版本，可改用 `pip install -r requirements.lock.txt`（版本已锁定）。

## API 接口

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| GET | `/` | Web 聊天界面 |
| GET | `/health` | 健康检查 |
| POST | `/chat` | 非流式对话，请求 `{"message", "history"}` |
| POST | `/chat/stream` | SSE 流式对话，逐字返回 |
| POST | `/rag/ask` | RAG 文档问答，请求 `{"question", "top_k"}` |
| POST | `/rag/rebuild` | 重建向量索引（文档更新后调用） |

### 调用示例

```bash
curl -X POST http://127.0.0.1:8000/rag/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "RAG 的原理是什么？", "top_k": 3}'
```

## 项目结构

```
ai-starter/
├── api.py                  FastAPI 服务与全部接口
├── rag_core.py             RAG 核心：文档切块、向量化、检索、生成
├── rag_build.py            构建向量索引，生成 rag_index.npz
├── docs/knowledge.md       知识库文档（替换为你自己的资料）
├── rag_index.npz           生成的向量索引文件
├── chat.py                 命令行多轮对话示例
├── hello_ai.py             单轮调用大模型的最小示例
├── call_api.py             HTTP 接口调用示例
├── web/index.html          单文件 Web 聊天界面
├── .env.example            配置模板（真实 .env 请勿提交）
├── requirements.txt        依赖声明
└── requirements.lock.txt   锁定的精确依赖版本
```

## 在线演示

纯展示版（访客体验界面与内置演示回复，不调用 API、不产生费用）：

https://yiwen-chat-demo.app.workbuddy.host/?sharecode=3WES35E4IR

## 常见问题

**Q: 打不开 `127.0.0.1:8000`？**
A: 服务未启动或已关闭，回到运行步骤第 6 步重新启动。

**Q: 报 `401 invalid_api_key`？**
A: API Key 无效或已失效，检查 `.env` 中的 `OPENAI_API_KEY`。

**Q: 报 `404 model not found`？**
A: 模型名不存在，可用 `client.models.list()` 查询可用模型后修改 `MODEL_NAME`。

**Q: 改了知识库文档，答案还是旧的？**
A: 索引未重建，运行 `python rag_build.py` 后重试。

**Q: 提示"索引不存在"？**
A: 先运行 `python rag_build.py` 生成索引。

## 说明

本项目仅用于学习与展示。API Key 存放于 `.env`（已加入 `.gitignore`，不会被提交），请勿将密钥写入代码或上传仓库。
