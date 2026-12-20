"""Sélection de la meilleure frame d'une vidéo selfie."""
import cv2, numpy as np
from idverif.face.extract import largest_face

def frame_quality(img, f):
    """Qualité d'une frame pour le visage f. Score dans [0, 1]."""
    h, w = img.shape[:2]
    x1, y1, x2, y2 = np.clip(f.bbox.astype(int), 0, [w, h, w, h])
    crop = cv2.cvtColor(img[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY) if x2 > x1 and y2 > y1 else np.zeros((1, 1), np.uint8)
    le, re, nose = f.kps[0], f.kps[1], f.kps[2]
    yaw = abs(nose[0] - (le[0] + re[0]) / 2) / max(np.linalg.norm(re - le), 1)   # 0 = parfaitement de face
    q = {"det": float(f.det_score), "nettete": float(cv2.Laplacian(crop, cv2.CV_64F).var()),
         "yaw": float(yaw), "taille": float(x2 - x1), "luminosite": float(crop.mean())}
    q["score"] = (q["det"]
                  * min(q["nettete"] / 100, 1)          # 100 : seuil de netteté (réglable)
                  * max(0.0, 1 - q["yaw"] / 0.5)        # pénalise les visages tournés
                  * min(q["taille"] / 112, 1)           # visage d'au moins 112 px
                  * min(q["luminosite"] / 80, 1))       # pénalise les frames sombres
    return q

def select_best_frame(frames, app):
    """Renvoie (index, frame, visage, qualité) de la meilleure frame, ou None."""
    best = None
    for i, fr in enumerate(frames):
        f = largest_face(app, fr)
        if f is None:
            continue
        q = frame_quality(fr, f)
        if best is None or q["score"] > best[3]["score"]:
            best = (i, fr, f, q)
    return best

def read_video(path, max_frames=30):
    """Lit une vidéo en échantillonnant au plus max_frames frames régulièrement espacées."""
    cap = cv2.VideoCapture(path)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
    idx = set(np.linspace(0, n - 1, min(max_frames, n)).astype(int))
    frames, i = [], 0
    while True:
        ok, fr = cap.read()
        if not ok: break
        if i in idx: frames.append(fr)
        i += 1
    cap.release()
    return frames
