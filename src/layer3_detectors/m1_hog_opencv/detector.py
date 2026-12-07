"""M1: HOG + SVM đã train sẵn của OpenCV (getDefaultPeopleDetector, train trên INRIA Person). Không train lại."""
import cv2
import numpy as np

from src.layer3_detectors.common import hog_detect, new_hog


class HogOpenCVDetector:
    name = "m1_hog_opencv"

    def __init__(self, model_cfg: dict):
        self.params = model_cfg["detect"]
        self.hog = new_hog()
        self.hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())

    def predict(self, img: np.ndarray) -> np.ndarray:
        return hog_detect(self.hog, img, self.params)
