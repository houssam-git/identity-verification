"""Détection de la carte : YOLO-pose (4 coins) + affinage classique des bords (approche hybride)."""
import numpy as np, cv2
from ultralytics import YOLO

class CardDetectorDL:
    """Deep learning : YOLO-pose prédit les 4 coins (TL, TR, BR, BL)."""
    def __init__(self, weights):
        self.model = YOLO(weights)
    def __call__(self, img, conf=0.25):
        r = self.model(img, conf=conf, verbose=False)[0]
        if r.keypoints is None or len(r.boxes) == 0:
            return None, None
        i = int(r.boxes.conf.argmax())                     # carte la plus sûre
        return r.keypoints.xy[i].cpu().numpy().astype(np.float32), None

def refine_quad(img, quad, search=40, n_samples=40):
    """Affine les 4 côtés : bord le plus à l'extérieur le long de la normale + ajustement de droite robuste."""
    gray = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (5, 5), 0).astype(np.float32)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    H, W = gray.shape
    center = quad.mean(0)
    offs = np.arange(-search, search + 1, dtype=np.float32)
    lines = []
    for k in range(4):
        p, q = quad[k], quad[(k + 1) % 4]
        d = (q - p) / np.linalg.norm(q - p)
        n = np.array([-d[1], d[0]], np.float32)
        if np.dot(n, (p + q) / 2 - center) < 0:
            n = -n                                          # normale orientée vers l'extérieur
        pts = []
        for t in np.linspace(0.15, 0.85, n_samples):       # on évite les coins
            xy = (p + t * (q - p))[None, :] + offs[:, None] * n[None, :]
            xi = np.clip(np.round(xy[:, 0]).astype(int), 0, W - 1)
            yi = np.clip(np.round(xy[:, 1]).astype(int), 0, H - 1)
            g = np.abs(gx[yi, xi] * n[0] + gy[yi, xi] * n[1])   # gradient dans la direction de la normale
            if g.max() < 2:
                continue
            pts.append(xy[np.nonzero(g >= 0.5 * g.max())[0].max()])   # bord le plus extérieur = contour de la carte
        if len(pts) < n_samples // 3:
            return quad                                     # pas assez de points : on garde YOLO
        vx, vy, x0, y0 = cv2.fitLine(np.array(pts, np.float32), cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
        lines.append((np.array([x0, y0], np.float32), np.array([vx, vy], np.float32)))
    corners = []
    for k in range(4):                                      # coin k = intersection des côtés k-1 et k
        (p1, d1), (p2, d2) = lines[k - 1], lines[k]
        A = np.array([d1, -d2]).T
        if abs(np.linalg.det(A)) < 1e-6:
            return quad
        s = np.linalg.solve(A, p2 - p1)
        corners.append(p1 + s[0] * d1)
    corners = np.array(corners, np.float32)
    return corners if np.linalg.norm(corners - quad, axis=1).max() < 2 * search else quad

class CardDetectorHybrid:
    """YOLO-pose (localisation) + affinage classique (précision)."""
    def __init__(self, dl_detector):
        self.dl = dl_detector
    def __call__(self, img):
        q, _ = self.dl(img)
        return (refine_quad(img, q) if q is not None else None), None
