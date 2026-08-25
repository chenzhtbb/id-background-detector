import base64
import os

from service.background_detector import Detector

IMAGE_EXTS = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}


def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    dataset_dir = os.path.join(base_dir, 'dataset')
    detector = Detector()

    for filename in sorted(os.listdir(dataset_dir)):
        if os.path.splitext(filename)[1].lower() not in IMAGE_EXTS:
            continue
        image_path = os.path.join(dataset_dir, filename)
        with open(image_path, 'rb') as f:
            image_base64 = base64.b64encode(f.read()).decode('utf-8')
        result = detector.fit(image_base64)
        face = '检测到人脸' if result['face'] else '未检测到人脸'
        white = '白色背景' if result['white'] else '非白色背景'
        print(f'{filename}: {face}, {white}')


if __name__ == '__main__':
    main()
