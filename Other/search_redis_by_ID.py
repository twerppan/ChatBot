from langgraph.checkpoint.redis import RedisSaver

REDIS_URI = "redis://localhost:6379/0"

# 连接 Redis
checkpointer = RedisSaver.from_conn_string(REDIS_URI).__enter__()

# 指定 thread_id 读取状态
thread_id = "123"  # 例如 "default_thread" 或具体的 session_id

config = {"configurable": {"thread_id": thread_id}}

# 获取最新状态
state = checkpointer.get(config)

# 提取消息
if state and "channel_values" in state:
    messages = state["channel_values"].get("messages", [])
    for msg in messages:
        role = "用户" if msg.type == "human" else "AI" if msg.type == "ai" else "工具"
        print(f"[{role}] {msg.content}")