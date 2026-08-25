import os
import json
import requests

from langchain_core.tools import tool
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import JsonOutputParser
from langchain_openai import ChatOpenAI

from config import YUANFENJU_API_KEY, DEEPSEEK_API_KEY, DEEPSEEK_API_BASE, DEEPSEEK_CHAT_MODEL

# 懒加载单例：避免没有安装 sentence-transformers / chromadb 时整体崩溃
_vectorstore = None
_embeddings = None

_BASE_DIR = os.path.dirname(os.path.abspath(__file__))
_EMBEDDING_MODEL_PATH = os.path.join(_BASE_DIR, "..", "Langchain", "bge-small-zh-v1.5")
_PERSIST_DIR = os.path.join(_BASE_DIR, "chroma_db")


def _chat_model(**overrides):
    """构造一个 DeepSeek ChatOpenAI 实例（默认关闭流式，便于工具内部同步调用）。"""
    kwargs = dict(
        model=DEEPSEEK_CHAT_MODEL,
        openai_api_key=DEEPSEEK_API_KEY,
        openai_api_base=DEEPSEEK_API_BASE,
        temperature=0.5,
        streaming=False,
        max_tokens=1024,
    )
    kwargs.update(overrides)
    return ChatOpenAI(**kwargs)


def _extract_json_chain(template: str, query: str, max_tokens: int = 1024):
    """把用户query交给模型，按 JsonOutputParser 解析出结构化参数。

    模板中必须包含 {format_instructions} 和 {query} 两个占位符。
    """
    prompt = ChatPromptTemplate.from_template(template)
    parser = JsonOutputParser()
    prompt = prompt.partial(format_instructions=parser.get_format_instructions())
    chain = prompt | _chat_model(max_tokens=max_tokens) | parser
    return chain.invoke({"query": query})


@tool
def test(input: str) -> str:
    '''这是一个测试工具，输入什么就返回什么'''
    return input


@tool
def search(query: str) -> str:
    '''这是一个搜索工具，输入一个搜索查询，返回搜索结果的摘要。只有需要了解实时信息或者不知道的事情的时候才会使用这个工具'''
    try:
        from langchain_community.utilities import SerpAPIWrapper
    except ImportError:
        return "搜索工具不可用：未安装 serpapi 依赖或未配置 SERPAPI_API_KEY。"
    try:
        serp = SerpAPIWrapper()  # 自动读取环境变量 SERPAPI_API_KEY
        result = serp.run(query)
        print(f'搜索工具的输入是：{query}，输出是：{result}')
        return result
    except Exception as e:
        return f"搜索失败：{e}"


def _get_vectorstore():
    """懒加载向量数据库（单例模式）"""
    global _vectorstore, _embeddings
    if _vectorstore is None:
        from langchain_huggingface import HuggingFaceEmbeddings
        from langchain_community.vectorstores import Chroma

        # 1. 加载 embedding 模型（与持久化时完全一致）
        _embeddings = HuggingFaceEmbeddings(
            model_name=_EMBEDDING_MODEL_PATH,
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": False},
        )
        # 2. 加载 Chroma 数据库（持久化目录）
        _vectorstore = Chroma(
            collection_name="langchain",
            persist_directory=_PERSIST_DIR,
            embedding_function=_embeddings,
        )
    return _vectorstore


@tool
def get_info_from_local_db(query: str) -> str:
    '''这是一个查询本地知识库的工具，输入一个查询，返回相关信息的摘要。只有需要了解用户的星座相关信息的时候才会使用这个工具'''
    try:
        vectorstore = _get_vectorstore()
    except Exception as e:
        return f"本地知识库尚未就绪（可能缺少 embedding 依赖或向量库未初始化）：{e}"

    try:
        results = vectorstore.similarity_search(query, k=3)
        if not results:
            return f"未找到与“{query}”相关的星座信息。"

        output_parts = []
        for i, doc in enumerate(results, 1):
            content = doc.page_content.strip()
            source = doc.metadata.get("source", "未知来源")
            output_parts.append(f"【片段{i}】(来源：{source})\n{content}")

        return "\n\n".join(output_parts)
    except Exception as e:
        return f"查询本地知识库时发生错误：{e}"


@tool
def Bazi_analysis(bazi: str) -> str:
    '''这是一个八字分析工具，需要用户输入姓名和出生年月日时，返回八字分析的结果。如果用户输入的八字信息不完整或者有误，你需要提示用户重新输入正确的八字信息。只有需要了解用户的八字排盘使用这个工具。'''
    template = """你是一个参数查询助手，根据用户输入内容找出相关的参数并按json格式返回。
    {format_instructions}
    JSON字段如下：
    - "api_key": "__YUANFENJU_API_KEY__",
    - "name": "姓名",
    - "sex": "性别", 0表示男，1表示女,根据姓名判断，
    - "type": "日历类型",0表示农历，1表示公历，默认为1，
    - "year": "出生年份"，例：1998，
    - "month": "出生月份",例：12，
    - "day": "出生日期",例：18，
    - "hours": "出生小时"，例：21，
    - "minute": "出生分钟",例：55，
    如果没有找到相关参数，则需要提醒用户告诉你这些内容，只返回数据结构，不要有其他的评论，用户输入：{query}
    """
    template = template.replace("__YUANFENJU_API_KEY__", YUANFENJU_API_KEY)
    try:
        data = _extract_json_chain(template, bazi)
    except Exception as e:
        return f"参数解析失败，请确认已提供姓名与完整出生时间（格式：姓名+出生年月日时）：{e}"

    url = "https://api.yuanfenju.com/index.php/v1/Bazi/cesuan"
    try:
        result = requests.post(url=url, data=data, timeout=15)
        if result.status_code == 200:
            resp_json = result.json()
            bazi_str = resp_json.get("data", {}).get("bazi_info", {}).get("bazi")
            if bazi_str:
                print("八字分析工具的输出是：", bazi_str)
                return f"八字为：{bazi_str}"
            return "八字查询失败，可能是你忘记询问用户的姓名和出生日期了，请重新输入完整的八字信息，格式为：姓名+出生年月日时，例如：张三1998年12月18日21点55分"
        return f"八字查询失败，接口返回 {result.status_code}，请稍后再试。"
    except Exception as e:
        return f"八字查询失败：{e}"


@tool
def DreamSolve(query: str) -> str:
    '''这是一个解梦工具，只有用户跟你说他做了什么梦，需要解梦才会使用这个工具'''
    template = """你是一个梦内容关键词提取工具，根据用户输入内容找出相关的参数并按json格式返回。
    {format_instructions}
    JSON字段如下：
    - "api_key": "__YUANFENJU_API_KEY__",
    - "title_zhougong": "梦的内容的关键词，可以是多个。"，例如：蛇，掉牙，海啸、吵架等
    如果没有找到相关参数，则需要提醒用户告诉你梦的内容，只返回数据结构，不要有其他的评论，用户输入：{query}
    """
    template = template.replace("__YUANFENJU_API_KEY__", YUANFENJU_API_KEY)
    try:
        data = _extract_json_chain(template, query, max_tokens=200)
    except Exception as e:
        return f"解梦参数解析失败：{e}"

    url = "https://api.yuanfenju.com/index.php/v1/Gongju/zhougong"
    try:
        result = requests.post(url=url, data=data, timeout=15)
        if result.status_code == 200:
            print("解梦工具的输出是：", result.json())
            return json.dumps(result.json().get("data", ""), ensure_ascii=False)
        return f"查询失败，接口返回 {result.status_code}，请稍后再试。"
    except Exception as e:
        return f"查询失败：{e}"


@tool
def meiriyizhan() -> str:
    '''这是一个每日一占工具，每天使用一次，返回当天的运势信息。只有当用户想要了解当天的运势信息的时候才会使用这个工具'''
    url = "https://api.yuanfenju.com/index.php/v1/Zhanbu/meiri"
    try:
        result = requests.post(url=url, data={"api_key": YUANFENJU_API_KEY}, timeout=15)
        if result.status_code == 200:
            print("每日一占工具的输出是：", result.json())
            return json.dumps(result.json().get("data", ""), ensure_ascii=False)
        return f"查询失败，接口返回 {result.status_code}，请稍后再试。"
    except Exception as e:
        return f"查询失败：{e}"
