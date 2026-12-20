"""Détecteurs de visage : Haar (classique), YuNet et SCRFD (deep learning)."""
import cv2, numpy as np

class HaarDetector:
    """Classique : cascade de Haar (Viola-Jones)."""
    def __init__(self):
        self.det = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    def __call__(self, img):
        g = cv2.equalizeHist(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
        return [tuple(b) for b in self.det.detectMultiScale(g, 1.1, 5, minSize=(40, 40))]

class YuNetDetector:
    """Deep learning léger (OpenCV Zoo, Apache-2.0)."""
    def __init__(self, path, score=0.6):
        self.det = cv2.FaceDetectorYN.create(path, "", (320, 320), score, 0.3, 5000)
    def __call__(self, img):
        h, w = img.shape[:2]
        self.det.setInputSize((w, h))
        _, faces = self.det.detect(img)
        return [] if faces is None else [tuple(f[:4].astype(int)) for f in faces]

class SCRFDDetector:
    """Deep learning (InsightFace, détection seule)."""
    def __init__(self, app_det):
        self.app = app_det
    def __call__(self, img):
        return [tuple(np.r_[f.bbox[:2], f.bbox[2:] - f.bbox[:2]].astype(int)) for f in self.app.get(img)]
