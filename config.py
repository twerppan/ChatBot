import os
from dotenv import load_dotenv

load_dotenv()

# ===== Redis 记忆持久化 =====
REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6379/0")
# 没有 Redis 时设为 false，会自动降级为内存记忆（InMemorySaver），方便本地直接跑
REDIS_ENABLED = os.getenv("REDIS_ENABLED", "true").strip().lower() in ("1", "true", "yes", "on")

# ===== DeepSeek 模型配置 =====
# 注意：DeepSeek 官方可用模型名为 deepseek-chat / deepseek-reasoner
# 原代码中的 deepseek-v4-pro / deepseek-v4-flash 为占位符，这里统一改为真实模型名
DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY")
DEEPSEEK_API_BASE = os.getenv("DEEPSEEK_API_BASE", "https://api.deepseek.com")
DEEPSEEK_CHAT_MODEL = os.getenv("DEEPSEEK_CHAT_MODEL", "deepseek-chat")        # 主力对话模型
DEEPSEEK_SUMMARY_MODEL = os.getenv("DEEPSEEK_SUMMARY_MODEL", "deepseek-chat")  # 摘要/情绪判定等轻量模型

# ===== 缘分居 API（八字/解梦/每日运势）=====
YUANFENJU_API_KEY = os.getenv("YUANFENJU_API_KEY")

# ===== 豆包（火山引擎）语音合成配置 =====
BYTEDANCE_TTS_APPID = os.getenv("BYTEDANCE_TTS_APPID", "4134721566")
BYTEDANCE_TTS_ACCESS_TOKEN = os.getenv("BYTEDANCE_TTS_ACCESS_TOKEN")
BYTEDANCE_TTS_CLUSTER = os.getenv("BYTEDANCE_TTS_CLUSTER", "volcano_tts")

# 豆包 TTS 音色（支持 emotion 参数的情感音色）
TTS_VOICE_TYPE = os.getenv("TTS_VOICE_TYPE", "zh_male_yuanboxiaoshu_uranus_bigtts")
