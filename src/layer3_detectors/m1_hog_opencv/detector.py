"""M1: HOG + SVM đã train sẵn của OpenCV (getDefaultPeopleDetector, train trên INRIA Person). Không train lại."""
import cv2
import numpy as np

from src.layer3_detectors.common import hog_detect, new_hog, shrink_boxes


class HogOpenCVDetector:
    name = "m1_hog_opencv"

    def __init__(self, model_cfg: dict):
        self.params = model_cfg["detect"]
        self.hog = new_hog()
        self.hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())

    def predict(self, img: np.ndarray) -> np.ndarray:
        # quét và NMS trên cửa sổ đầy đủ, chỉ thu box ở đầu ra (hard negative mining lúc train dùng cửa sổ đầy đủ)
        dets = hog_detect(self.hog, img, self.params)
        return shrink_boxes(dets, self.params["box_shrink_w"], self.params["box_shrink_h"])
