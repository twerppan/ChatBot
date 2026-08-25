# 服务器端：接口 -》langchain -》openai(DeepSeek)
# 客户端：电报机器人、微信机器人、website
# 接口：http，https，websocket

# 服务器端：
1. 接口访问，python选型 fastapi
2. /chat 接口，post 请求，接收用户输入，返回模型输出（文本 + 语音路径）
3. /add_urls 从 url 中学习知识
4. /add_pdfs 从 pdf 中学习知识
5. /add_texts 从文本中学习知识

# 人性化
1. 用户输入 -》AI 判断当前问题的情绪倾向 -》判断 -》反馈 -》 agent 判断
2. 工具调用：用户发送请求 -》agent 判断 -》带着参数进行工具调用 -》工具返回结果 -》agent 判断 -》反馈用户

# 当前技术
1. 核心架构
    FastAPI 网关 — 提供 HTTP/WebSocket 双协议接入服务
    情绪感知引擎 — 实时识别用户情绪，动态切换人格模式
    Redis 记忆库（可选）— 持久化多轮对话，跨会话保持上下文；无 Redis 时自动降级为内存记忆
    双模型分工 — 轻量模型判情绪/做摘要，主模型负责深度对话
2. 角色扮演
   陈玉楼人设 — 卸岭魁首盲眼算命先生，繁体中文回应
   六态人格切换 — 沮丧/友好/中性/愤怒/兴奋/开心六档适配
   江湖切口风格 — 湘阴口音、口头禅、第一人称沉浸交互
3. 工具生态
   本地星座智库 — Chroma 向量库检索星座性格与配对知识
   实时搜索补盲 — SerpAPI 兜底未知信息（未配置则友好降级），扩展知识边界
   八字排盘工具 — 调用缘分居 API，解析生辰命理
   周公解梦模块 — 提取梦境关键词，返回传统解梦释义
   每日运势占卜 — 单次调用返回当日运程指引
4. 工程特性
   情绪缓存复用 — 同情绪 Agent 实例复用，避免重复构建（带锁保护）
   摘要中间件 — 超长对话自动压缩历史，控制 Token 消耗

# 运行方式
```bash
# 1. 安装依赖（建议使用虚拟环境）
pip install -r requirements.txt

# 2. 配置环境变量（可选，config.py 已内置默认值）
cp .env.example .env   # 然后填入你的 DEEPSEEK_API_KEY 等

# 3. 启动服务
python server.py
# 或：uvicorn server:app --host 0.0.0.0 --port 8000
```

# 学习能力，从 url、pdf、文本中学习知识
1. 输入 URL
2. 地址的 html 变成文本
3. 向量化
4. 紧缩-》相关文本块
5. LLM 回答问题

# 模型说明
- 原代码中的 deepseek-v4-pro / deepseek-v4-flash 为占位符。
- DeepSeek 官方可用模型名为 `deepseek-chat`（对话）与 `deepseek-reasoner`（推理）。
- 通过环境变量 `DEEPSEEK_CHAT_MODEL` / `DEEPSEEK_SUMMARY_MODEL` 可切换。
