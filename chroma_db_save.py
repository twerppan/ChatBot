import os
from langchain_text_splitters import RecursiveCharacterTextSplitter

# 基于当前文件位置计算绝对路径，避免依赖运行目录（working directory）
_BASE_DIR = os.path.dirname(os.path.abspath(__file__))
_EMBEDDING_MODEL_PATH = os.path.join(_BASE_DIR, "..", "Langchain", "bge-small-zh-v1.5")
_PERSIST_DIR = os.path.join(_BASE_DIR, "chroma_db")


# 本地星座集合名称: langchain
def create_vector_db(input_data, collection_name="default_collection", persist_dir=_PERSIST_DIR):
    """
    智能创建向量数据库。
    参数 input_data 可以是：
    1. 文档名称（str）：如 "星座.txt"，默认在 "doc/" 目录下查找。
    2. 已经加载好的 documents 列表：如 WebBaseLoader 读取的网页结果。
    """
    # 重型依赖（sentence-transformers / chromadb）延迟到真正使用时再导入，
    # 这样即使没装这些依赖，server.py 也能正常启动。
    from langchain_huggingface import HuggingFaceEmbeddings
    from langchain_community.vectorstores import Chroma
    from langchain_community.document_loaders import TextLoader

    # 1. 加载本地模型
    # 保持你原有的配置：CPU运行，不进行向量归一化
    embedding = HuggingFaceEmbeddings(
        model_name=_EMBEDDING_MODEL_PATH,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": False},
    )
    # 2. 智能判断传入的数据类型
    if isinstance(input_data, str):
        # 如果传入的是字符串，就按原来的逻辑去加载本地文件
        doc_path = os.path.join("doc", input_data)
        loader = TextLoader(doc_path, encoding="utf-8")
        documents = loader.load()
    else:
        # 如果传入的不是字符串（比如 WebBaseLoader 读出来的列表），就直接使用
        documents = input_data

    # 3. 中文分块
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=10,
        separators=["\n\n", "\n", " ", "。"]
    )
    splits = text_splitter.split_documents(documents)

    # 4. 创建向量数据库并持久化到本地
    # Chroma 0.4+ 在指定 persist_directory 时会自动持久化，无需再手动调用 persist()
    db = Chroma.from_documents(
        documents=splits,
        embedding=embedding,
        persist_directory=persist_dir,
        collection_name=collection_name,
    )
    print("向量数据库创建并保存完成！")

    try:
        client = db._client  # 获取底层的 Chroma 客户端
        collections = client.list_collections()
        print("当前数据库中包含以下集合：")
        for collection in collections:
            print(f"- 集合名称: {collection.name}")
            print(f"  数据条数: {collection.count()}")
    except Exception as e:
        print(f"[warn] 读取集合信息失败（不影响入库）: {e}")
    return db


# --- 测试运行 ---
if __name__ == "__main__":
    # 直接传入文档名称即可
    create_vector_db("星座.txt")
