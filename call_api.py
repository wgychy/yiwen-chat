"""客户端调用示例：演示如何调用本地 FastAPI 服务。

先另开一个终端启动服务：
    .venv\\Scripts\\python.exe -m uvicorn api:app --reload --port 8000

再运行本脚本：
    .venv\\Scripts\\python.exe call_api.py
"""

import httpx

BASE_URL = "http://127.0.0.1:8000"


def main():
    # 1. 健康检查
    r = httpx.get(BASE_URL + "/health")
    print("健康检查:", r.json())

    # 2. 非流式对话：维护 history 实现多轮
    history = []
    for question in ["你好", "记住我的名字叫小明", "我叫什么名字？"]:
        resp = httpx.post(
            BASE_URL + "/chat",
            json={"message": question, "history": history},
            timeout=60,
        ).json()
        print(f"你: {question}")
        print(f"助手: {resp['reply']}")
        history = resp["history"]  # 把历史带回下一轮

    # 3. 流式对话：逐块读取 SSE
    print("\n--- 流式对话 ---")
    with httpx.stream(
        "POST",
        BASE_URL + "/chat/stream",
        json={"message": "用一句话解释什么是 API"},
        timeout=60,
    ) as resp:
        for line in resp.iter_lines():
            if line.startswith("data: "):
                data = line[6:]
                if data == "[DONE]":
                    break
                import json
                print(json.loads(data)["content"], end="", flush=True)
    print()


if __name__ == "__main__":
    main()
