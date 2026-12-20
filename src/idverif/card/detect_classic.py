"""Détection classique de la carte + redressement + IoU."""
import numpy as np, cv2
CARD_W, CARD_H = 856, 540
ID1_RATIO = 85.6 / 54.0   # 1,585 : rapport largeur/hauteur d'une carte ID-1

def order_corners(pts):
    """Ordonne 4 points : haut-gauche, haut-droit, bas-droit, bas-gauche."""
    pts = np.asarray(pts, np.float32).reshape(4, 2)
    s, d = pts.sum(1), np.diff(pts, axis=1).ravel()      # x+y et y-x
    return np.array([pts[np.argmin(s)], pts[np.argmin(d)], pts[np.argmax(s)], pts[np.argmax(d)]], np.float32)

def _score_quad(quad, area_contour):
    """Score = taille × remplissage × proximité du format ID-1."""
    qa = cv2.contourArea(quad)
    w, h = np.linalg.norm(quad[1] - quad[0]), np.linalg.norm(quad[3] - quad[0])
    ratio = max(w, h) / max(min(w, h), 1)
    return qa * min(area_contour / max(qa, 1), 1) * np.exp(-abs(ratio - ID1_RATIO))

def detect_card_classic(img, min_area_ratio=0.05):
    """v1 : Canny (seuils autour de la médiane) + contours externes. Renvoie (coins ou None, bords)."""
    gray = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (5, 5), 0)
    v = np.median(gray)
    edges = cv2.Canny(gray, int(max(0, 0.66 * v)), int(min(255, 1.33 * v)))
    edges = cv2.dilate(edges, np.ones((3, 3), np.uint8), iterations=2)
    cnts, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    H, W = gray.shape
    best, best_score = None, 0
    for c in sorted(cnts, key=cv2.contourArea, reverse=True)[:10]:
        area = cv2.contourArea(c)
        if area < min_area_ratio * H * W:
            break
        approx = cv2.approxPolyDP(c, 0.02 * cv2.arcLength(c, True), True)
        quad = order_corners(approx) if len(approx) == 4 and cv2.isContourConvex(approx) \
               else order_corners(cv2.boxPoints(cv2.minAreaRect(c)))
        sc = _score_quad(quad, area)
        if sc > best_score:
            best, best_score = quad, sc
    return best, edges

def detect_card_classic_v2(img, min_area_ratio=0.05, max_area_ratio=0.9, work_w=640):
    """v2 : réduction + filtre bilatéral + Canny/Otsu + fermeture + RETR_LIST."""
    s = work_w / img.shape[1]
    small = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)       # moins de bruit, plus rapide
    gray = cv2.bilateralFilter(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), 9, 75, 75)  # lisse en gardant les bords
    otsu, _ = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    edges = cv2.Canny(gray, 0.5 * otsu, otsu)                                       # seuils adaptés à l'image
    edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8), iterations=2)
    cnts, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    H, W = gray.shape
    best, best_score = None, 0
    for c in sorted(cnts, key=cv2.contourArea, reverse=True)[:20]:
        area = cv2.contourArea(c)
        if area > max_area_ratio * H * W: continue          # contour = toute l'image → ignoré
        if area < min_area_ratio * H * W: break
        hull = cv2.convexHull(c); peri = cv2.arcLength(hull, True)
        quad = None
        for eps in (0.02, 0.03, 0.04, 0.05):                 # cherche une approximation à 4 sommets
            approx = cv2.approxPolyDP(hull, eps * peri, True)
            if len(approx) == 4:
                quad = order_corners(approx); break
        if quad is None:
            quad = order_corners(cv2.boxPoints(cv2.minAreaRect(hull)))
        sc = _score_quad(quad, area)
        if sc > best_score:
            best, best_score = quad, sc
    return (best / s if best is not None else None), edges

def rectify(img, quad, size=(CARD_W, CARD_H)):
    """Homographie : projette la carte détectée sur un rectangle plat de taille fixe."""
    w, h = size
    dst = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], np.float32)
    return cv2.warpPerspective(img, cv2.getPerspectiveTransform(np.float32(quad), dst), (w, h))

def polygon_iou(a, b, shape):
    """IoU entre deux quadrilatères (calculé par masques)."""
    ma = np.zeros(shape[:2], np.uint8); mb = ma.copy()
    cv2.fillPoly(ma, [np.int32(a)], 1); cv2.fillPoly(mb, [np.int32(b)], 1)
    union = np.logical_or(ma, mb).sum()
    return np.logical_and(ma, mb).sum() / union if union else 0.0
