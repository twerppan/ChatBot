# 使用官方的 Python 基础镜像
FROM python:3.11-slim

# 避免缓冲、避免写 .pyc，加速 pip 并走国内镜像
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple

# 设置工作目录
WORKDIR /aiserver

# 先装依赖（利用层缓存，仅 requirements 变动时才重装）
COPY requirements.txt .
RUN pip install -r requirements.txt

# 拷贝项目文件到容器中
COPY . .

# 运行时需要可写目录（语音、向量库），docker-compose 已挂载卷做持久化
RUN mkdir -p /aiserver/voice /aiserver/chroma_db

# 暴露端口
EXPOSE 8000

# 启动健康检查
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
    CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://localhost:8000/').status==200 else 1)"

# 启动命令（server.py 内部通过 uvicorn 监听 0.0.0.0:8000）
CMD ["python", "server.py"]
