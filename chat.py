"""阶段 1 练手：多轮对话 + 流式输出。

在 hello_ai.py 的基础上增加三件事：
1. messages 列表保存上下文，实现多轮对话
2. stream=True 让回答逐字输出
3. system 消息设定角色和回答风格
"""

import os

from dotenv import load_dotenv
from openai import OpenAI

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
messages = [
    {
        "role": "system",
        "content": "你是一个简洁、友好的 Python 学习助手，回答控制在两句话以内。",
    }
]

print("多轮对话已启动，输入 exit 或 退出 结束。\n")

while True:
    user_input = input("你: ").strip()
    if not user_input:
        continue
    if user_input.lower() in ("exit", "quit", "退出"):
        print("再见！")
        break

    messages.append({"role": "user", "content": user_input})

    print("助手: ", end="", flush=True)
    reply = ""
    stream = client.chat.completions.create(
        model=model,
        messages=messages,
        stream=True,
    )
    for chunk in stream:
        if chunk.choices and chunk.choices[0].delta.content:
            piece = chunk.choices[0].delta.content
            reply += piece
            print(piece, end="", flush=True)
    print("\n")

    # 把助手的回答也存进上下文，下一轮模型就能"记住"
    messages.append({"role": "assistant", "content": reply})
