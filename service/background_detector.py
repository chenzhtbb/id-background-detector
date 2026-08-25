import atexit
import base64
import binascii
import multiprocessing
import os
import threading
import traceback
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeoutError
# BrokenProcessPool 定义在 process 子模块；顶层包在某些 Python 发行版中
# 未 re-export 该名称，因此直接从定义处导入
try:
    from concurrent.futures.process import BrokenProcessPool
except ImportError:  # pragma: no cover - 兼容异常环境
    class BrokenProcessPool(RuntimeError):
        pass

import cv2
import numpy as np
from mtcnn_cv2 import MTCNN

# 每个 worker 进程的全局上下文（由 _init_worker 初始化）
_WORKER_CTX = None


def _init_worker(white_saturation, white_value, white_ratio, face_margin,
                 max_side, num_threads):
    """worker 进程启动时执行一次：加载 MTCNN 模型到进程全局变量。

    模型常驻 worker 进程，避免每次请求重复加载。
    """
    global _WORKER_CTX
    try:
        detector = MTCNN()
        # 开启 OpenCV DNN 多线程推理，用满多核
        cv2.setNumThreads(num_threads)
    except Exception:
        traceback.print_exc()
        detector = None
    _WORKER_CTX = {
        'detector': detector,
        'white_saturation': white_saturation,
        'white_value': white_value,
        'white_ratio': white_ratio,
        'face_margin': face_margin,
        'max_side': max_side,
    }


def _warmup():
    """预热任务：确保 worker 完成 initializer 初始化。"""
    return True


def _worker_detect(b64_image):
    """worker 进程内执行检测（MTCNN 已在 initializer 中加载）。"""
    ctx = _WORKER_CTX
    if ctx is None or ctx['detector'] is None:
        return {'face': False, 'white': False}
    return _detect(b64_image, ctx['detector'], ctx['white_saturation'],
                   ctx['white_value'], ctx['white_ratio'], ctx['face_margin'],
                   ctx['max_side'])


def _detect(b64_image, detector, white_saturation, white_value, white_ratio,
            face_margin, max_side):
    """核心检测逻辑：解码 -> 缩放 -> 人脸检测 -> 扣除人脸 -> HSV 白色判定。"""
    result = {'face': False, 'white': False}
    img = Detector._decode_base64(b64_image)
    img = Detector._normalize_image(img, max_side)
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


class Detector(object):
    """证件照白色背景检测器。

    流程：
    1. 使用 MTCNN 对输入照片做人脸检测（进程池常驻模型）；
    2. 扣除人脸区域后，在 HSV 颜色空间判断剩余背景是否为白色；
    3. 若白色背景占比达到阈值，white 返回 True。

    架构：默认使用常驻 worker 进程池（use_pool=True）。
    - 启动时预热 pool_size 个 worker，每个 worker 加载一份 MTCNN 模型；
    - 请求提交到进程池执行，无 spawn / 模型重载开销，并行利用多核 CPU；
    - 图片最长边超过 max_side 会等比缩放，显著降低 MTCNN 推理耗时；
    - worker 原生崩溃不会拖垮主进程，进程池自动重建；
    - 任何异常/超时均打印到控制台并返回 {'face': False, 'white': False}。
    """

    def __init__(self, white_saturation=40, white_value=180, white_ratio=0.2,
                 face_margin=0.1, pool_size=None, max_side=1024,
                 num_threads=None, timeout=30, use_pool=True):
        # HSV 中白色的判定：饱和度上限（低于该值视为无色/白色）
        self.white_saturation = white_saturation
        # HSV 中白色的判定：亮度下限（高于该值视为明亮/白色）
        self.white_value = white_value
        # 白色背景像素占整个背景区域的比例阈值
        self.white_ratio = white_ratio
        # 人脸框外扩比例（MTCNN 框偏紧，外扩可更好覆盖头发/皮肤边缘）
        self.face_margin = face_margin
        # 检测前图片最长边限制（等比缩放，加速 MTCNN 推理）
        self.max_side = max_side
        # 单次检测超时时间（秒）
        self.timeout = timeout
        self.use_pool = use_pool
        self._pool = None
        self._pool_size = pool_size or 10
        # OpenCV DNN 推理线程数：默认按核数均分给各 worker，
        # 避免多 worker 并发时线程超量订阅互相抢核（单请求 300ms、
        # 2 并发变 1.3s 的根因就是每个 worker 都想独占全部核）
        self.num_threads = num_threads or max(
            1, (os.cpu_count() or 4) // self._pool_size)
        self._lock = threading.Lock()
        self.detector = None
        # 惰性初始化：不在 __init__ 中创建进程池，
        # 避免 Windows spawn 下模块顶层实例化（如 app.py）导致递归创建进程崩溃。
        # 首次 fit() 调用时才真正创建进程池/加载模型。
        if not use_pool:
            self._init_detector()
        atexit.register(self.shutdown)

    # ---------- 初始化 ----------

    def prewarm(self):
        """预热：初始化进程池或模型（幂等，可重复调用）。"""
        try:
            if self.use_pool:
                self._ensure_pool()
            elif self.detector is None:
                self._init_detector()
        except Exception:
            traceback.print_exc()

    def _ensure_pool(self):
        """线程安全的惰性进程池初始化。"""
        if self._pool is None:
            with self._lock:
                if self._pool is None:
                    self._init_pool()

    def _init_pool(self):
        try:
            ctx = multiprocessing.get_context('spawn')
            self._pool = ProcessPoolExecutor(
                max_workers=self._pool_size,
                mp_context=ctx,
                initializer=_init_worker,
                initargs=(self.white_saturation, self.white_value,
                          self.white_ratio, self.face_margin,
                          self.max_side, self.num_threads),
            )
            # 预热：让所有 worker 完成模型加载
            futures = [self._pool.submit(_warmup)
                       for _ in range(self._pool_size)]
            for f in futures:
                f.result(timeout=self.timeout)
        except Exception:
            traceback.print_exc()
            print('[背景检测] worker 初始化失败，进程池不可用')
            self._pool = None

    def _init_detector(self):
        try:
            self.detector = MTCNN()
        except Exception as e:
            print(f'[MTCNN 初始化失败] {e}')
            self.detector = None

    # ---------- 对外接口 ----------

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
            if self.use_pool:
                return self._fit_pool(b64)
            return self._fit_inline(b64)
        except Exception:
            traceback.print_exc()
            return {'face': False, 'white': False}

    def shutdown(self):
        """关闭进程池，释放资源。"""
        with self._lock:
            if self._pool is not None:
                try:
                    self._pool.shutdown(wait=False, cancel_futures=True)
                except Exception:
                    pass
                self._pool = None

    # ---------- 内部实现 ----------

    def _fit_pool(self, b64):
        self._ensure_pool()
        if self._pool is None:
            return {'face': False, 'white': False}
        try:
            future = self._pool.submit(_worker_detect, b64)
            return future.result(timeout=self.timeout)
        except FutureTimeoutError:
            print(f'[背景检测] worker 执行超时（>{self.timeout}s），返回 False')
            return {'face': False, 'white': False}
        except BrokenProcessPool:
            print('[背景检测] worker 进程崩溃（疑似原生崩溃），重建进程池')
            traceback.print_exc()
            self._ensure_pool()
            return {'face': False, 'white': False}

    def _fit_inline(self, b64):
        if self.detector is None:
            self._init_detector()
            if self.detector is None:
                print('[MTCNN 未初始化] 跳过人脸检测')
                return {'face': False, 'white': False}
        return _detect(b64, self.detector, self.white_saturation,
                       self.white_value, self.white_ratio, self.face_margin,
                       self.max_side)

    # ---------- 工具方法 ----------

    @staticmethod
    def _to_base64(image):
        """将各种输入统一转换为 base64 字符串。

        - bytes: 视为图片原始字节（如 API 层已解码），直接复用
        - str:   base64 字符串（可含 data URI 前缀）或文件路径
        - ndarray: BGR 数组
        """
        if isinstance(image, bytes):
            # 原始图片字节：直接用（子进程内 imdecode），省去一次 base64 编解码
            return image
        if isinstance(image, np.ndarray):
            ok, buf = cv2.imencode('.jpg', image)
            if not ok:
                return None
            return buf.tobytes()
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
                return buf.tobytes()
        return None

    @staticmethod
    def _decode_base64(b64):
        """解码为图片数组。支持原始图片 bytes 或 base64 字符串。"""
        if isinstance(b64, bytes):
            # 原始图片字节（API 层已解码），直接 imdecode
            data = b64
        else:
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
    def _normalize_image(img, max_side=1024):
        """统一为 3 通道 BGR，等比缩放到最长边限制，并过滤异常尺寸。"""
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
        # 等比缩放：MTCNN 图像金字塔耗时随分辨率急剧增长
        longest = max(h, w)
        if longest > max_side:
            scale = max_side / longest
            img = cv2.resize(img, (int(w * scale), int(h * scale)),
                             interpolation=cv2.INTER_AREA)
        return img
