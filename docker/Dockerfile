# 目标检测 API 部署镜像
FROM python:3.11-slim

WORKDIR /app

# 安装系统依赖 (OpenCV 需要的库)
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1-mesa-glx \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# 复制依赖文件
COPY requirements.txt .

# 安装 Python 依赖
RUN pip install --no-cache-dir -r requirements.txt

# 复制项目代码
COPY . .

# 创建必要目录
RUN mkdir -p snapshots outputs/exports

# 暴露 API 端口
EXPOSE 8000

# 启动 API 服务
CMD ["uvicorn", "api.app:app", "--host", "0.0.0.0", "--port", "8000"]
