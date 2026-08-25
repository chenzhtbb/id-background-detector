import base64
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from service.background_detector import Detector


@asynccontextmanager
async def lifespan(app: FastAPI):
    # 服务事件循环启动后再预热进程池，避免顶层导入时 spawn 进程导致崩溃
    detector.prewarm()
    yield
    detector.shutdown()


app = FastAPI(title="证件照背景检测服务", lifespan=lifespan)
detector = Detector()


class DetectRequest(BaseModel):
    image_base64: str


@app.get("/")
def index():
    return {"message": "证件照背景检测服务已启动"}


@app.post("/detect")
def detect(req: DetectRequest):
    t0 = time.perf_counter()
    b64 = req.image_base64.strip()
    if ',' in b64 and b64.startswith('data:'):
        b64 = b64.split(',', 1)[1]

    try:
        image_bytes = base64.b64decode(b64)
    except Exception:
        raise HTTPException(status_code=400, detail="base64 解码失败")

    if not image_bytes:
        raise HTTPException(status_code=400, detail="图片数据为空")

    t1 = time.perf_counter()
    # 直接传原始图片字节：进程池传输体积比 base64 字符串小 33%，
    # 且子进程内省去一次 base64 解码
    result = detector.fit(image_bytes)
    t2 = time.perf_counter()

    print(f'[耗时] 图片 {len(image_bytes) / 1024:.0f}KB | '
          f'base64解码 {(t1 - t0) * 1000:.1f}ms | '
          f'fit检测 {(t2 - t1) * 1000:.1f}ms | '
          f'总计 {(t2 - t0) * 1000:.1f}ms')
    return result
