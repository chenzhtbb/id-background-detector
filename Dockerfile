# ============================================================
# 证件照背景检测服务 Docker 镜像
# 目标平台: NVIDIA DGX Spark (aarch64 / arm64, Blackwell GPU)
# 构建:     docker build -t id-background-detector .
# 运行:     docker run --gpus all -p 8300:8300 id-background-detector
# ============================================================
FROM nvcr.io/nvidia/pytorch:26.06-py3

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HOST=0.0.0.0 \
    PORT=8300

WORKDIR /app

# 1) 安装 OpenCV headless 运行依赖 (仅需 libGL/glib, 无需 X11 库)
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# 2) 安装项目依赖 (基础镜像已带 torch/opencv, pip 跳过已装包, 不重复下载)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# 3) 复制项目代码
COPY . .

EXPOSE 8300

# 默认生产模式: uvicorn 单进程 (MTCNN 人脸检测, 并发由进程池承担)
CMD ["python", "main.py"]
