import base64

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from service.background_detector import Detector

app = FastAPI(title="证件照背景检测服务")
detector = Detector()


class DetectRequest(BaseModel):
    image_base64: str


@app.get("/")
def index():
    return {"message": "证件照背景检测服务已启动"}


@app.post("/detect")
def detect(req: DetectRequest):
    b64 = req.image_base64.strip()
    if ',' in b64 and b64.startswith('data:'):
        b64 = b64.split(',', 1)[1]

    try:
        image_bytes = base64.b64decode(b64)
    except Exception:
        raise HTTPException(status_code=400, detail="base64 解码失败")

    if not image_bytes:
        raise HTTPException(status_code=400, detail="图片数据为空")

    result = detector.fit(b64)
    return result
