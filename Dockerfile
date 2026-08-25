# 证件照背景检测服务
# 目标平台：NVIDIA DGX Spark（aarch64 / ARM64）
# 基础镜像：NVCR 官方 PyTorch 镜像（arm64，自带 CUDA/OpenCV 生态）

FROM nvcr.io/nvidia/pytorch:26.06-py3

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HOST=0.0.0.0 \
    PORT=8300

WORKDIR /app

COPY requirements.txt .
RUN pip install -r requirements.txt

COPY . .

# 使用非 root 用户运行（MTCNN 权重随包内置，无需联网下载）
RUN useradd -m -u 1000 appuser && chown -R appuser:appuser /app
USER appuser

EXPOSE 8300

HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8300/', timeout=3)" || exit 1

CMD ["python", "main.py"]
