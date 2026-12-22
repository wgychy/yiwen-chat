# AI 应用开发学习笔记（个人知识库）

这是我学习 AI 应用开发过程中整理的实际经验，涵盖环境搭建、API 调用、FastAPI 接口和 RAG。所有内容都来自真实踩过的坑，可直接提问。

## 电脑环境与 Python 版本

本机装了 Python 3.12.10，安装在 `D:\Python312`，`py` 命令默认指向它。此前的 3.15.3 已卸载（备份在 `D:\py_3.15.3_backup_20261218`）。WorkBuddy 自带 Python 3.13.14，在终端直接输 `python` 可能解析到它，要用 3.12 请用 `py` 或全路径 `D:\Python312\python.exe`。VS Code 版本 1.150.0，Git 版本 2.55.0.windows.3。

## 虚拟环境

每个项目用独立虚拟环境避免依赖冲突。创建命令是 `python -m venv .venv`，解释器路径是 `.venv\Scripts\python.exe`。在 VS Code 里装 Python 扩展后，工作区配置 `.vscode/settings.json` 指定 `python.defaultInterpreterPath` 就能自动选中 `.venv` 解释器，不用每次手动选。右下角状态栏显示 `3.12.10 ('.venv')` 说明选对了。

## API Key 配置

用阿里云百炼的通义千问，走 OpenAI 兼容模式。`.env` 里三行关键配置：`OPENAI_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1`、`MODEL_NAME=qwen-flash`、`OPENAI_API_KEY=自己的Key`。Key 只允许放在 `.env`，`.gitignore` 已排除它，绝不写进代码或上传仓库。Key 曾因明文出现在对话里而失效（报 401），所以调试完要去百炼控制台重置。

## 模型名踩坑

模型名不能随便写。裸的 `qwen-turbo` 在百炼账号里不存在，会报 404 model_not_found。可用的是 `qwen-flash`（快且便宜，推荐）、`qwen-plus`（更强）、`qwen-turbo-2024-11-01`（带日期后缀）。要查当前账号所有可用模型，运行 `client.models.list()`，会返回一个列表。

## hello_ai.py 单轮调用

最小闭环示例：用 `OpenAI(api_key=..., base_url=...)` 创建客户端，调用 `client.chat.completions.create(model=model, messages=[{"role":"user","content":"..."}])`，取 `resp.choices[0].message.content` 得到回答。跑通这一步说明 Python、虚拟环境、API 链路全通。

## chat.py 多轮对话

多轮对话靠 messages 列表保存上下文：每轮把用户输入以 `{"role":"user","content":...}` 追加进去，模型回答后把回答以 `{"role":"assistant","content":...}` 也追加进去，下一轮模型就"记得"之前说过什么。system 消息 `{"role":"system","content":"..."}` 设定人设和风格。加 `stream=True` 可让回答逐字输出，遍历 `stream` 里每个 chunk 的 `chunk.choices[0].delta.content` 拼起来。

## FastAPI 接口封装

启动服务的命令是 `.venv\Scripts\python.exe -m uvicorn api:app --reload --port 8000`，`--reload` 表示改代码自动重启。交互式文档在 `http://127.0.0.1:8000/docs`，可直接在页面填 JSON 调用接口。做接口用 Pydantic 的 `BaseModel` 定义请求和响应的 JSON 结构，FastAPI 自动生成文档和校验。三个接口：`GET /` 健康检查、`POST /chat` 非流式、`POST /chat/stream` 流式（用 `StreamingResponse` + SSE，格式是 `data: <内容>\n\n`，以 `data: [DONE]` 结束）。

## 多轮对话的无状态设计

HTTP 接口是无状态的，`/chat` 请求体带 `message` 和 `history` 两个字段。客户端每轮把上一轮返回的 `history` 原样传回来，服务端把它拼进 messages 前面，就实现了多轮。这个设计的优点是无状态、易扩展，缺点是历史由客户端维护。

## RAG 原理与实现

RAG 分建库和问答两步。建库：读文档 → 切成小块 → 每块调嵌入接口转向量 → 归一化后存成 `rag_index.npz`。问答：问题也转成向量 → 和所有块向量算余弦相似度（归一化后点积就是余弦）→ 取最相似的 top_k 个块 → 把它们拼成参考资料，让模型严格依据资料回答，资料里没有就说"资料中未提及"。用的嵌入模型是百炼 `qwen3.7-text-embedding-flash`，向量维度 1024。这套方案用云端 embedding + 本地 numpy 检索，不需要下载本地大模型。

## RAG 切块大小的坑

切块参数在 `rag_core.py` 的 `split_document`，默认 `chunk_size=360`、`overlap=80`。曾经用 200 字切块，把"第4周 RAG…第5周 Agent"这种带编号的连续列表从中间切断，导致问"RAG 是第几周"时答错成第5周。经验：切块太小会切断连续事实或编号列表，调大块或按段落切能避免。文档更新后必须重新运行 `rag_build.py` 重建索引，否则问的还是旧内容。

## RAG 相关接口

`POST /rag/ask` 请求体是 `{"question":"问题","top_k":3}`，返回 `answer`（答案）和 `sources`（命中的原文片段及相似度）。`POST /rag/rebuild` 用于重建索引，返回切块数量。文档在 `docs/knowledge.md`，改成自己的资料后调用 rebuild 或运行 `rag_build.py` 即可。

## 学习路线六阶段

完整路线是：阶段1 LLM 入门（API 调用、多轮对话、流式输出）、阶段2 后端 API（FastAPI 封装）、阶段3 RAG 文档问答、阶段4 Agent 与工具调用（Function Calling）、阶段5 前端界面（网页聊天框）、阶段6 工程化（部署、鉴权、向量库）。目前已完成阶段1到3。

## 常见问题速查

报 401 invalid_api_key 是 Key 失效或被吊销，去百炼控制台重置。报 404 model_not_found 是模型名写错，用 `client.models.list()` 查可用名。浏览器打不开 `127.0.0.1:8000` 是服务没启动或已关闭。提示"索引不存在"是没建索引，运行 `rag_build.py`。端口 8000 被占用就换个端口如 `--port 8001`，浏览器地址也要跟着改。
