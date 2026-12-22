import os

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

api_key = os.getenv("OPENAI_API_KEY")
if not api_key or api_key.startswith("sk-your-key"):
    raise SystemExit(
        "请先把 .env.example 复制为 .env，并填入真实 API Key 后再运行。"
    )

client = OpenAI(
    api_key=api_key,
    base_url=os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1"),
)

response = client.chat.completions.create(
    model=os.getenv("MODEL_NAME", "gpt-4o-mini"),
    messages=[{"role": "user", "content": "用一句话说明什么是 RAG。"}],
)

print(response.choices[0].message.content)
