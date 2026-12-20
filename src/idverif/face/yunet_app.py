"""Adaptateur OpenCV (YuNet + SFace) avec la même interface qu'InsightFace : app.get(img) → visages.
Utilisé sur Windows, où InsightFace demande une compilation C++. Modèles OpenCV Zoo, licence Apache-2.0."""
import cv2, numpy as np

class _Face:
    """Un visage : bbox (x1, y1, x2, y2), 5 points-clés, score, embedding SFace (calculé à la demande)."""
    def __init__(self, row, img, rec):
        self.row, self._img, self._rec, self._emb = row, img, rec, None
        x, y, w, h = row[:4]
        self.bbox = np.array([x, y, x + w, y + h], np.float32)
        self.kps = row[4:14].reshape(5, 2).astype(np.float32)   # 2 yeux, nez, 2 coins de la bouche
        self.det_score = float(row[14])

    @property
    def normed_embedding(self):
        if self._emb is None:                                     # calcul paresseux : seulement si nécessaire
            v = self._rec.feature(self._rec.alignCrop(self._img, self.row)).ravel()
            self._emb = v / np.linalg.norm(v)
        return self._emb

class FaceAppYuNet:
    """Remplace insightface.app.FaceAnalysis : détection YuNet + reconnaissance SFace."""
    def __init__(self, yunet_path, sface_path, score=0.6):
        self.det = cv2.FaceDetectorYN.create(yunet_path, "", (320, 320), score, 0.3, 5000)
        self.rec = cv2.FaceRecognizerSF.create(sface_path, "")

    def get(self, img):
        h, w = img.shape[:2]
        self.det.setInputSize((w, h))
        _, faces = self.det.detect(img)
        return [] if faces is None else [_Face(f, img, self.rec) for f in faces]

class SFaceEmbedderApp:
    """Embedder pour le Verifier : visage le plus proche du centre (leçon du diagnostic de la phase 4)."""
    name = "sface"
    def __init__(self, app):
        self.app = app

    def embed(self, img):
        faces = self.app.get(img)
        if not faces:
            return None
        h, w = img.shape[:2]; c = np.array([w / 2, h / 2])
        f = min(faces, key=lambda f: np.linalg.norm((f.bbox[:2] + f.bbox[2:]) / 2 - c))
        return f.normed_embedding

    @staticmethod
    def score(a, b):
        return float(np.dot(a, b))
