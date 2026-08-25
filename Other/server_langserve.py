from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from langchain_openai import ChatOpenAI
import os
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langserve import add_routes

app = FastAPI(title="Langchain Server", description="A server for Langchain agents", version="1.0.0")


api_key = os.getenv("DEEPSEEK_API_KEY")
ChatModel = ChatOpenAI(
            model="deepseek-v4-flash",  # 或具体的v4模型名，如 deepseek-v4-pro
            openai_api_key=api_key,
            openai_api_base=os.getenv("DEEPSEEK_API_BASE", "https://api.deepseek.com"),
            temperature=0.5,
            streaming=True,
            max_tokens=1024,
        )
prompt = ChatPromptTemplate.from_messages([
    ("system", "你是一个乐于助人的助手。"),
    ("human", "给我讲一个有关{topic}的笑话")
])
add_routes(
    app,
    ChatModel,
    path="/deepseek"
)
add_routes(
    app,
    prompt | ChatModel,
    path="/joke"
)
if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8000)
