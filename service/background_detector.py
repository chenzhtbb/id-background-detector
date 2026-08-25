import base64
import binascii

import cv2
import numpy as np
from mtcnn_cv2 import MTCNN


class Detector(object):
    """证件照白色背景检测器。

    流程：
    1. 使用 MTCNN 对输入照片做人脸检测；
    2. 扣除人脸区域后，在 HSV 颜色空间判断剩余背景是否为白色
       （低饱和度 + 高亮度）；
    3. 若白色背景占比达到阈值，white 返回 True。
    """

    def __init__(self, white_saturation=40, white_value=200,
                 white_ratio=0.3, face_margin=0.2):
        self.detector = MTCNN()
        # HSV 中白色的判定：饱和度上限（低于该值视为无色/白色）
        self.white_saturation = white_saturation
        # HSV 中白色的判定：亮度下限（高于该值视为明亮/白色）
        self.white_value = white_value
        # 白色背景像素占整个背景区域的比例阈值
        self.white_ratio = white_ratio
        # 人脸框外扩比例（MTCNN 框偏紧，外扩可更好覆盖头发/皮肤边缘）
        self.face_margin = face_margin

    def fit(self, image):
        """检测输入照片中的人脸及背景是否为白色。

        :param image: base64 编码的图片字符串（可含 data URI 前缀），
                      也兼容图片路径（str / os.PathLike）或 numpy 数组（BGR）
        :return: dict，包含：
                 - face: 是否检测到人脸
                 - white: 背景是否为白色
        """
        result = {'face': False, 'white': False}
        img = self._load_image(image)
        if img is None:
            return result

        h, w = img.shape[:2]

        # 1. 人脸检测（MTCNN 期望 RGB 输入）
        faces = self.detector.detect_faces(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        if not faces:
            return result
        result['face'] = True

        # 2. 生成人脸区域掩码（255 表示人脸区域，检测时扣除）
        mask = np.zeros((h, w), dtype=np.uint8)
        for face in faces:
            x, y, fw, fh = face['box']
            m = self.face_margin
            x0 = max(0, int(x - fw * m))
            y0 = max(0, int(y - fh * m))
            x1 = min(w, int(x + fw * (1 + 2 * m)))
            y1 = min(h, int(y + fh * (1 + 2 * m)))
            mask[y0:y1, x0:x1] = 255

        # 3. 背景 = 非人脸区域
        bg_mask = mask == 0
        bg_count = int(np.count_nonzero(bg_mask))
        if bg_count == 0:
            return result

        # 4. 白色判定（HSV）：低饱和度（无色）且高亮度（明亮）
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        bg_saturation = hsv[:, :, 1][bg_mask]
        bg_value = hsv[:, :, 2][bg_mask]
        is_white = (bg_saturation < self.white_saturation) & \
                   (bg_value > self.white_value)
        ratio = float(np.count_nonzero(is_white)) / bg_count
        result['white'] = ratio >= self.white_ratio
        return result

    @staticmethod
    def _load_image(image):
        """支持 base64 字符串、图片路径或 numpy 数组（BGR）输入。"""
        if isinstance(image, np.ndarray):
            return image
        if isinstance(image, (str, bytes)):
            # 优先按 base64 解析
            try:
                return Detector._decode_base64(image)
            except (ValueError, binascii.Error):
                pass
            # 回退为文件路径
            img = cv2.imread(str(image))
            return img if img is not None else None
        return None

    @staticmethod
    def _decode_base64(image):
        b64 = image.decode('utf-8') if isinstance(image, bytes) else image
        b64 = b64.strip()
        if ',' in b64 and b64.startswith('data:'):
            b64 = b64.split(',', 1)[1]
        data = base64.b64decode(b64)
        img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError('base64 图片解码失败')
        return img
