import os
import json
import threading
import traceback
from contextlib import asynccontextmanager

from fastapi import FastAPI, WebSocket, WebSocketDisconnect, UploadFile, File
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from fastapi.concurrency import run_in_threadpool
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain.agents import create_agent
from langchain.agents.middleware import SummarizationMiddleware
from langgraph.checkpoint.memory import InMemorySaver

from MyTools import (
    search, test, get_info_from_local_db, Bazi_analysis, DreamSolve, meiriyizhan,
)
from chroma_db_save import create_vector_db
from prompts import SYSTEMPLATE, MOODS, EMOTION_PROMPT, SUMMARY_PROMPT
from config import (
    REDIS_URL, REDIS_ENABLED, DEEPSEEK_API_KEY, DEEPSEEK_API_BASE,
    DEEPSEEK_CHAT_MODEL, DEEPSEEK_SUMMARY_MODEL,
)
from voice_utils import text_to_speech, VOICE_DIR

# 分句正则：用于把流式文本切成句子，逐句合成音频（降低朗读延迟）
import re as _re
_SENT_RE = _re.compile(r"[。！？!?；;…\n]")

# ===== 历史会话存储（含音频，供刷新/切换后重听）=====
# 走 Redis 列表 tgenie:history:{session_id}，每条消息携带 audio_chunks；
# 无 Redis 时降级为进程内字典（重启即丢，仅用于本地兜底）。
try:
    import redis.asyncio as _aioredis
except Exception:
    _aioredis = None
_hist_client = None
_mem_hist = {}


def _get_hist_client():
    global _hist_client
    if _hist_client is None and _aioredis is not None and REDIS_ENABLED:
        try:
            _hist_client = _aioredis.from_url(REDIS_URL, decode_responses=True)
        except Exception:
            _hist_client = None
    return _hist_client


async def hist_append(session_id: str, entry: dict):
    c = _get_hist_client()
    try:
        if c is not None:
            await c.rpush(f"tgenie:history:{session_id}", json.dumps(entry, ensure_ascii=False))
            return
    except Exception:
        pass
    _mem_hist.setdefault(session_id, []).append(entry)


async def hist_read(session_id: str):
    c = _get_hist_client()
    try:
        if c is not None:
            items = await c.lrange(f"tgenie:history:{session_id}", 0, -1)
            return [json.loads(x) for x in items]
    except Exception:
        pass
    return _mem_hist.get(session_id, [])


async def hist_delete(session_id: str):
    """删除某会话的历史消息（Redis 列表或内存字典）。"""
    c = _get_hist_client()
    try:
        if c is not None:
            await c.delete(f"tgenie:history:{session_id}")
            return
    except Exception:
        pass
    _mem_hist.pop(session_id, None)


@asynccontextmanager
async def lifespan(app: FastAPI):
    # 异步 Redis 检查点需要在事件循环里 setup 一次（建索引），
    # 之后同步 get_tuple（前端 /history 恢复历史用到）才能正常工作。
    cp = getattr(master, "checkpointer", None)
    if cp is not None and hasattr(cp, "asetup"):
        try:
            await cp.asetup()
            print("[checkpointer] asetup 完成（Redis 索引就绪）")
        except Exception as e:
            print(f"[checkpointer] asetup 失败（不影响流式回答，仅 /history 历史接口可能受限）: {e}")
    yield

app = FastAPI(title="陈玉楼 AI 算命大师", version="1.0.0", lifespan=lifespan)

# 允许跨域（方便把前端放到别的端口/域名，或直接用 file:// 打开）
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

_BASE_DIR = os.path.dirname(os.path.abspath(__file__))
WEB_DIR = os.path.join(_BASE_DIR, "web")
os.makedirs(VOICE_DIR, exist_ok=True)


def _build_chat_model(model_name, *, temperature, max_tokens, streaming=True, disable_thinking=False, max_input_tokens=None):
    """统一构造 DeepSeek ChatOpenAI 实例。

    参数:
        max_input_tokens: 模型上下文窗口总长度。若提供，会写入 model.profile，
                         供 SummarizationMiddleware 按 fraction（比例）触发压缩。
    """
    kwargs = dict(
        model=model_name,
        openai_api_key=DEEPSEEK_API_KEY,
        openai_api_base=DEEPSEEK_API_BASE,
        temperature=temperature,
        streaming=streaming,
        max_tokens=max_tokens,
    )
    # 仅 deepseek-reasoner 需要关闭思考；chat 模型无需该参数
    if disable_thinking or "reasoner" in model_name.lower():
        kwargs["extra_body"] = {"thinking": {"type": "disabled"}}
    model = ChatOpenAI(**kwargs)
    # 为支持基于 token 比例（fraction）的压缩，给模型挂上 profile；
    # 这是 SummarizationMiddleware 读取 max_input_tokens 的唯一入口。
    if max_input_tokens is not None:
        model.profile = {"max_input_tokens": max_input_tokens}
    return model


class CompactionMiddleware(SummarizationMiddleware):
    """DeepSeek Harness 风格的会话压缩中间件。

    继承自 langchain.agents.middleware.SummarizationMiddleware，保持原有
    "token 阈值触发 → LLM 摘要 → 移除旧消息 → 保留后缀" 的核心逻辑，
    同时增加 compaction/start / compaction/summary / compaction/end 阶段日志，
    对应图中：历史涨到 80% → 加锁 → LLM 总结旧范围 → 记录 summary →
    user/message + replace(旧消息被 shadow) → 解锁 的完整生命周期。
    """

    def _print_start(self, messages, total_tokens):
        max_input = self._get_profile_limits()
        ratio = total_tokens / max_input if max_input else 0
        print(f"[compaction/start] token_usage={total_tokens}/{max_input} ({ratio:.0%})")

    def _print_end(self, old_messages, new_messages):
        summary_msg = next(
            (m for m in new_messages
             if getattr(m, "additional_kwargs", {}).get("lc_source") == "summarization"),
            None,
        )
        if summary_msg:
            print(f"[compaction/summary] length={len(summary_msg.content)} chars")
        print(f"[compaction/end] messages={len(old_messages)} -> {len(new_messages)}")

    def before_model(self, state, runtime):
        messages = state["messages"]
        total_tokens = self.token_counter(messages)
        if not self._should_summarize(messages, total_tokens):
            return super().before_model(state, runtime)

        self._print_start(messages, total_tokens)
        result = super().before_model(state, runtime)
        if result and "messages" in result:
            self._print_end(messages, result["messages"])
        return result

    async def abefore_model(self, state, runtime):
        messages = state["messages"]
        total_tokens = self.token_counter(messages)
        if not self._should_summarize(messages, total_tokens):
            return await super().abefore_model(state, runtime)

        self._print_start(messages, total_tokens)
        result = await super().abefore_model(state, runtime)
        if result and "messages" in result:
            self._print_end(messages, result["messages"])
        return result


class Master:
    def __init__(self):
        self.checkpointer = self._build_checkpointer()
        # DeepSeek-chat 官方上下文窗口为 64K；该值会写入 model.profile，
        # 供 CompactionMiddleware 按 fraction（比例）触发压缩。
        CONTEXT_WINDOW = 64000
        # 摘要模型：轻量、非流式，用于长对话压缩
        self.SummaryModel = _build_chat_model(
            DEEPSEEK_SUMMARY_MODEL, temperature=0.5, max_tokens=500, streaming=False,
            max_input_tokens=CONTEXT_WINDOW,
        )
        # 主力对话模型
        self.ChatModel = _build_chat_model(
            DEEPSEEK_CHAT_MODEL, temperature=0.2, max_tokens=1000,
            max_input_tokens=CONTEXT_WINDOW,
        )
        # 情绪判定模型：非流式、低温度，快速分类
        self.EmotionModel = _build_chat_model(
            DEEPSEEK_SUMMARY_MODEL, temperature=0.0, max_tokens=10, streaming=False,
            max_input_tokens=CONTEXT_WINDOW,
        )
        self.Emotion = "default"
        self.MEMORY_KEY = "chat_history"
        self.SYSTEMPLATE = SYSTEMPLATE
        self.MOODS = MOODS
        self._agent_cache = {}            # 缓存不同情绪对应的 agent
        self._agent_lock = threading.Lock()  # 并发创建缓存互斥保护

    @staticmethod
    def _build_checkpointer():
        """构建对话记忆。优先用 Redis（异步 Saver），连不上则降级为内存记忆。

        注意：流式接口走 agent.astream_events（异步链），会调用
        checkpointer.aget_tuple()。同步版 RedisSaver 未实现该方法（抛
        NotImplementedError），因此这里必须用 AsyncRedisSaver —— 它同时
        实现了同步 get_tuple（/history 历史恢复）与异步 aget_tuple（流式）。
        """
        if REDIS_ENABLED:
            try:
                from langgraph.checkpoint.redis.aio import AsyncRedisSaver
                saver = AsyncRedisSaver(redis_url=REDIS_URL)
                print(f"[checkpointer] 使用 Redis 持久化(异步): {REDIS_URL}")
                return saver
            except Exception as e:
                print(f"[checkpointer] Redis 连接失败，降级为内存记忆: {e}")
        else:
            print("[checkpointer] REDIS_ENABLED=false，使用内存记忆（重启后丢失）")
        return InMemorySaver()

    def Emotion_chain(self, query):
        '''根据用户的输入判断用户的情绪'''
        prompt = EMOTION_PROMPT
        chain = ChatPromptTemplate.from_template(prompt) | self.EmotionModel | StrOutputParser()
        result = chain.invoke({"query": query}).strip().lower()
        print("情绪判定原始输出：", result)
        # 在输出中匹配到第一个合法情绪词
        for mood in self.MOODS:
            if mood in result:
                self.Emotion = mood
                return mood
        self.Emotion = "neutral"
        return "neutral"

    def get_history(self, thread_id: str):
        """从 checkpointer 读取某会话已持久化的消息（用于刷新后恢复历史）。"""
        cfg = {"configurable": {"thread_id": thread_id}}
        try:
            tu = self.checkpointer.get_tuple(cfg)
        except Exception:
            traceback.print_exc()
            return []
        if not tu or not getattr(tu, "checkpoint", None):
            return []
        cv = tu.checkpoint.get("channel_values", {})
        msgs = cv.get("messages", []) or []
        out = []
        for m in msgs:
            role = getattr(m, "type", None)
            content = getattr(m, "content", None)
            if isinstance(content, list):
                # 多模态/工具类内容，仅取其中的文本片段
                content = " ".join(str(x) for x in content if isinstance(x, str))
            if role in ("human", "ai") and isinstance(content, str) and content.strip():
                out.append({"role": role, "content": content})
        return out

    def adaptive_agent(self, emotion):
        """根据情绪动态创建 agent（带缓存 + 锁，避免并发重复构建）。

        会话压缩采用 DeepSeek Harness 机制：
        - trigger=("fraction", 0.8)：历史 token 占上下文窗口 80% 时触发压缩；
        - keep=("fraction", 0.16)：保留最近约 16% token 的消息作为"新消息"；
        - 旧消息由 LLM 生成摘要（summary）替代，被 RemoveMessage shadow。
        """
        with self._agent_lock:
            if emotion not in self._agent_cache:
                system_prompt = self.SYSTEMPLATE.format(who_you_are=self.MOODS[emotion]["roleSet"])
                compaction_middleware = CompactionMiddleware(
                    model=self.SummaryModel,  # 用于生成摘要的模型（速度快）
                    trigger=("fraction", 0.8),  # 历史涨到 80% 触发压缩
                    keep=("fraction", 0.16),    # 保留最近 16% 新消息
                    summary_prompt=SUMMARY_PROMPT,
                )
                self._agent_cache[emotion] = create_agent(
                    model=self.ChatModel,
                    tools=[search, test, get_info_from_local_db, Bazi_analysis, DreamSolve, meiriyizhan],
                    system_prompt=system_prompt,
                    middleware=[compaction_middleware],
                    checkpointer=self.checkpointer,
                    debug=False,
                )
        return self._agent_cache[emotion]

    def run(self, query: str, thread_id: str = "default_thread"):
        try:
            emotion = self.Emotion_chain(query)
        except Exception as e:
            traceback.print_exc()
            emotion = "neutral"
        if emotion not in self.MOODS:
            emotion = "neutral"
        print("当前用户的情绪是：", emotion)

        agent = self.adaptive_agent(emotion)
        config = {"configurable": {"thread_id": thread_id}}
        try:
            result = agent.invoke(
                {"messages": [{"role": "user", "content": query}]},
                config=config,
            )
        except Exception as e:
            traceback.print_exc()
            return {"text": f"调用模型失败：{e}", "audio_path": "", "emotion": emotion}

        # 提取回复文本
        if isinstance(result, dict) and "messages" in result:
            last_msg = result["messages"][-1]
            content = last_msg.content if hasattr(last_msg, "content") else str(last_msg)
        elif hasattr(result, "content"):
            content = result.content
        else:
            content = str(result)
        if not isinstance(content, str):
            content = str(content)

        # 生成语音文件 + 口型时间轴
        tts = text_to_speech(content, emotion)
        audio_path = tts.get("path", "")
        timing_path = tts.get("timing", "")
        if not audio_path:
            print(f"[server] 警告：TTS 语音生成失败，emotion={emotion}, text_len={len(content)}")
            audio_url = ""
            audio_timing = ""
        else:
            print(f"[server] 语音已生成: {audio_path}")
            # 转为前端可播放的 URL（voice/ 目录已通过 StaticFiles 挂载）
            audio_url = "/voice/" + os.path.basename(audio_path)
            audio_timing = "/voice/" + os.path.basename(timing_path) if timing_path else ""

        return {"text": content, "audio_path": audio_url, "audio_url": audio_url,
                "audio_timing": audio_timing, "emotion": emotion}


master = Master()


@app.get("/")
def read_root():
    '''测试接口，返回一个简单的 JSON 响应，确认服务器正常运行。'''
    return {"hello": "world", "service": "陈玉楼 AI 算命大师"}


@app.post("/chat")
def chat(query: str, session_id: str = "default_thread"):
    '''聊天接口，接受用户的查询和会话 ID，返回 AI 的响应内容和对应的语音文件路径。AI是一个多工具的算命大师。'''
    return master.run(query, thread_id=session_id)


@app.get("/history")
async def history(session_id: str):
    '''读取某会话的历史消息（含音频分片），供前端刷新后恢复与重听。'''
    msgs = await hist_read(session_id)
    return {"session_id": session_id, "messages": msgs}


@app.delete("/history")
async def delete_history(session_id: str):
    '''删除某会话：清空历史消息列表，并尝试清理 langgraph 检查点中的会话状态。'''
    await hist_delete(session_id)
    # 同时清掉 checkpointer 里该 thread 的记忆状态，避免删完再问又被旧记忆污染
    try:
        cfg = {"configurable": {"thread_id": session_id}}
        cp = getattr(master, "checkpointer", None)
        if cp is not None:
            if hasattr(cp, "adelete_tuple"):
                await cp.adelete_tuple(cfg)
            elif hasattr(cp, "delete_tuple"):
                cp.delete_tuple(cfg)
    except Exception:
        pass
    return {"ok": True, "session_id": session_id}


def _sse(event: str, data: dict) -> str:
    """构造单个 SSE 事件块。"""
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


async def _stream_run(query: str, session_id: str):
    """流式回答生成器：先判定情绪，再逐步推送 token；同时按句切分、逐句合成音频，
    通过 audio_chunk 事件即时下发，让朗读紧跟文字，最后 done 携带完整 audio_chunks。"""
    # 1) 情绪判定（同步调用放到线程池，避免阻塞事件循环）
    try:
        emotion = await run_in_threadpool(master.Emotion_chain, query)
    except Exception:
        traceback.print_exc()
        emotion = "neutral"
    if emotion not in master.MOODS:
        emotion = "neutral"
    yield _sse("meta", {"emotion": emotion})

    # 记录用户输入到历史（供刷新后恢复 + 重听）
    try:
        await hist_append(session_id, {"role": "user", "content": query})
    except Exception:
        pass

    # 累计分句缓冲与音频分片
    seg_buf = ""
    audio_chunks = []   # 用于 done 与历史存储
    chunk_index = 0

    async def flush_segment(text: str):
        """合成单句音频并下发 audio_chunk 事件。"""
        nonlocal chunk_index
        if not text or not text.strip():
            return
        try:
            tts = await run_in_threadpool(text_to_speech, text, emotion)
            ap = tts.get("path", "")
            tp = tts.get("timing", "")
            if ap:
                url = "/voice/" + os.path.basename(ap)
                turl = "/voice/" + os.path.basename(tp) if tp else ""
                idx = chunk_index
                chunk_index += 1
                audio_chunks.append({"text": text, "audio_url": url, "audio_timing": turl})
                yield _sse("audio_chunk", {"index": idx, "audio_url": url, "audio_timing": turl})
        except Exception as e:
            print("[stream] 分句 TTS 失败:", e)

    # 2) 流式输出 token，并即时按句合成音频
    agent = master.adaptive_agent(emotion)
    config = {"configurable": {"thread_id": session_id}}
    parts = []
    try:
        async for evt in agent.astream_events(
            {"messages": [{"role": "user", "content": query}]},
            config=config, version="v2",
        ):
            if evt.get("event") == "on_chat_model_stream":
                chunk = evt["data"].get("chunk")
                content = getattr(chunk, "content", None)
                if isinstance(content, str) and content:
                    parts.append(content)
                    yield _sse("token", {"text": content})
                    # —— 分句：把已完成的句子送去合成，剩余留在缓冲 ——
                    seg_buf += content
                    while True:
                        m = _SENT_RE.search(seg_buf)
                        if not m:
                            break
                        end = m.end()
                        sentence = seg_buf[:end]
                        seg_buf = seg_buf[end:]
                        async for ev in flush_segment(sentence):
                            yield ev
                    # 缓冲过长（无标点长句）也强制切一段，避免整段等待
                    if len(seg_buf) >= 80:
                        async for ev in flush_segment(seg_buf):
                            yield ev
                        seg_buf = ""
        full = "".join(parts)
    except Exception as e:
        traceback.print_exc()
        yield _sse("error", {"message": str(e)})
        return

    # 3) 流结束，flush 残余句子
    async for ev in flush_segment(seg_buf):
        yield ev

    # 4) 记录 AI 回复（含音频分片）到历史
    try:
        await hist_append(session_id, {
            "role": "ai", "content": full,
            "emotion": emotion, "audio_chunks": audio_chunks,
        })
    except Exception:
        pass

    yield _sse("done", {
        "text": full,
        "audio_chunks": audio_chunks,
        "emotion": emotion,
    })


@app.get("/chat/stream")
async def chat_stream(query: str, session_id: str = "default_thread"):
    """SSE 流式聊天接口：逐步返回 token，结尾返回 audio_url。前端用 EventSource 消费。"""
    return StreamingResponse(
        _stream_run(query, session_id),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.post("/add_urls")
def add_urls(URL: str):
    from langchain_community.document_loaders import WebBaseLoader
    loader = WebBaseLoader(URL)
    docs = loader.load()
    create_vector_db(docs, collection_name="langchain")
    return {"ok": f"web_info添加链接{URL}成功！"}


@app.post("/add_pdfs")
async def add_pdfs(file: UploadFile = File(...)):
    """
    上传 PDF 文件并入库
    :param file: PDF 文件对象
    """
    os.makedirs("doc", exist_ok=True)
    file_path = f"./doc/{file.filename}"
    with open(file_path, "wb") as buffer:
        buffer.write(await file.read())
    from langchain_community.document_loaders import PyPDFLoader
    loader = PyPDFLoader(file_path)
    docs = loader.load()
    if not docs:
        return {"error": "PDF解析为空或文件损坏"}
    create_vector_db(docs, collection_name="langchain")
    return {"ok": f"PDF {file.filename} 添加成功！"}


@app.post("/add_texts")
def add_texts(text: str):
    """
    直接传入文本字符串并入库
    :param text: 需要处理的纯文本内容
    """
    from langchain_core.documents import Document
    doc = Document(page_content=text, metadata={"source": "manual_input"})
    create_vector_db([doc], collection_name="langchain")
    return {"ok": "文本内容添加成功！"}


@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    try:
        while True:
            data = await websocket.receive_text()
            await websocket.send_text(f"Message received: {data}")
    except WebSocketDisconnect:
        print("Client disconnected")
        await websocket.close()


# ===== 静态资源：语音文件 & 前端页面 =====
# /voice/<filename> 提供 TTS 生成的 mp3
app.mount("/voice", StaticFiles(directory=VOICE_DIR), name="voice")
# /ui/ 提供前端聊天页面（web/index.html）
if os.path.isdir(WEB_DIR):
    app.mount("/ui", StaticFiles(directory=WEB_DIR, html=True), name="ui")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
