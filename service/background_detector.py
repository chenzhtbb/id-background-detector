import base64
import binascii
import faulthandler
import multiprocessing
import traceback

import cv2
import numpy as np
from mtcnn_cv2 import MTCNN


def _detect(b64_image, detector, white_saturation, white_value,
            white_ratio, face_margin):
    """核心检测逻辑：解码 -> 人脸检测 -> 扣除人脸 -> HSV 白色判定。"""
    result = {'face': False, 'white': False}
    img = Detector._decode_base64(b64_image)
    img = Detector._normalize_image(img)
    if img is None:
        return result

    h, w = img.shape[:2]
    faces = detector.detect_faces(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    if not faces:
        return result
    result['face'] = True

    mask = np.zeros((h, w), dtype=np.uint8)
    for face in faces:
        x, y, fw, fh = face['box']
        m = face_margin
        x0 = max(0, int(x - fw * m))
        y0 = max(0, int(y - fh * m))
        x1 = min(w, int(x + fw * (1 + 2 * m)))
        y1 = min(h, int(y + fh * (1 + 2 * m)))
        mask[y0:y1, x0:x1] = 255

    bg_mask = mask == 0
    bg_count = int(np.count_nonzero(bg_mask))
    if bg_count > 0:
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        bg_s = hsv[:, :, 1][bg_mask]
        bg_v = hsv[:, :, 2][bg_mask]
        is_white = (bg_s < white_saturation) & (bg_v > white_value)
        ratio = float(np.count_nonzero(is_white)) / bg_count
        result['white'] = ratio >= white_ratio
    return result


def _run_detection(b64_image, white_saturation, white_value, white_ratio,
                   face_margin, result_queue):
    """子进程入口：即使 MTCNN/OpenCV 原生崩溃也只影响本进程。"""
    faulthandler.enable()
    result = {'face': False, 'white': False}
    try:
        detector = MTCNN()
        result = _detect(b64_image, detector, white_saturation, white_value,
                         white_ratio, face_margin)
    except Exception:
        traceback.print_exc()
    finally:
        result_queue.put(result)


class Detector(object):
    """证件照白色背景检测器。

    流程：
    1. 使用 MTCNN 对输入照片做人脸检测；
    2. 扣除人脸区域后，在 HSV 颜色空间判断剩余背景是否为白色
       （低饱和度 + 高亮度）；
    3. 若白色背景占比达到阈值，white 返回 True。

    检测默认在独立子进程中执行（use_subprocess=True），
    即使遇到异常图片导致原生代码崩溃，也不会拖垮服务进程；
    崩溃/超时/异常均打印到控制台并返回 {'face': False, 'white': False}。
    """

    def __init__(self, white_saturation=40, white_value=200, white_ratio=0.3,
                 face_margin=0.2, use_subprocess=True, timeout=30):
        # HSV 中白色的判定：饱和度上限（低于该值视为无色/白色）
        self.white_saturation = white_saturation
        # HSV 中白色的判定：亮度下限（高于该值视为明亮/白色）
        self.white_value = white_value
        # 白色背景像素占整个背景区域的比例阈值
        self.white_ratio = white_ratio
        # 人脸框外扩比例（MTCNN 框偏紧，外扩可更好覆盖头发/皮肤边缘）
        self.face_margin = face_margin
        # 是否在子进程中执行检测（默认开启，防止原生崩溃拖垮主进程）
        self.use_subprocess = use_subprocess
        # 子进程检测超时时间（秒）
        self.timeout = timeout
        # 仅非子进程模式下才会在主进程加载 MTCNN 模型
        self.detector = None
        if not use_subprocess:
            self._init_detector()

    def _init_detector(self):
        try:
            self.detector = MTCNN()
        except Exception as e:
            print(f'[MTCNN 初始化失败] {e}')
            self.detector = None

    def fit(self, image):
        """检测输入照片中的人脸及背景是否为白色。

        :param image: base64 编码的图片字符串（可含 data URI 前缀），
                      也兼容图片路径（str / os.PathLike）或 numpy 数组（BGR）
        :return: dict，包含：
                 - face: 是否检测到人脸
                 - white: 背景是否为白色
                 任何异常都不会抛出，而是打印到控制台并返回全 False。
        """
        try:
            b64 = self._to_base64(image)
            if b64 is None:
                print('[背景检测] 图片输入无法解析')
                return {'face': False, 'white': False}
            if self.use_subprocess:
                return self._fit_subprocess(b64)
            return self._fit_inline(b64)
        except Exception:
            traceback.print_exc()
            return {'face': False, 'white': False}

    def _fit_subprocess(self, b64):
        ctx = multiprocessing.get_context('spawn')
        queue = ctx.Queue()
        p = ctx.Process(
            target=_run_detection,
            args=(b64, self.white_saturation, self.white_value,
                  self.white_ratio, self.face_margin, queue),
        )
        p.start()
        p.join(self.timeout)
        if p.is_alive():
            print('[背景检测] 子进程超时，已强制终止')
            p.terminate()
            p.join()
            return {'face': False, 'white': False}
        if queue.empty():
            print('[背景检测] 子进程异常退出（疑似原生崩溃），已返回 False')
            return {'face': False, 'white': False}
        return queue.get()

    def _fit_inline(self, b64):
        if self.detector is None:
            self._init_detector()
            if self.detector is None:
                print('[MTCNN 未初始化] 跳过人脸检测')
                return {'face': False, 'white': False}
        return _detect(b64, self.detector, self.white_saturation,
                       self.white_value, self.white_ratio, self.face_margin)

    @staticmethod
    def _to_base64(image):
        """将各种输入统一转换为 base64 字符串。"""
        if isinstance(image, np.ndarray):
            ok, buf = cv2.imencode('.jpg', image)
            if not ok:
                return None
            return base64.b64encode(buf.tobytes()).decode('utf-8')
        if isinstance(image, bytes):
            image = image.decode('utf-8', errors='ignore').strip()
        if isinstance(image, str):
            b64 = image.strip()
            if ',' in b64 and b64.startswith('data:'):
                b64 = b64.split(',', 1)[1]
            try:
                base64.b64decode(b64)
                return b64
            except (ValueError, binascii.Error):
                # 不是合法 base64，按文件路径处理
                img = cv2.imread(b64)
                if img is None:
                    return None
                ok, buf = cv2.imencode('.jpg', img)
                if not ok:
                    return None
                return base64.b64encode(buf.tobytes()).decode('utf-8')
        return None

    @staticmethod
    def _decode_base64(b64):
        b64 = b64.strip()
        if ',' in b64 and b64.startswith('data:'):
            b64 = b64.split(',', 1)[1]
        try:
            data = base64.b64decode(b64)
        except (ValueError, binascii.Error):
            return None
        # IMREAD_UNCHANGED 保留原始通道，交由 _normalize_image 统一处理
        return cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED)

    @staticmethod
    def _normalize_image(img):
        """统一为 3 通道 BGR，并过滤易触发原生崩溃的异常尺寸。"""
        if img is None:
            return None
        if img.ndim == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        elif img.ndim == 3 and img.shape[2] == 4:
            img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
        elif img.ndim != 3 or img.shape[2] != 3:
            return None
        h, w = img.shape[:2]
        if min(h, w) < 32:
            print(f'[背景检测] 图片过小 {w}x{h}，跳过')
            return None
        return img
