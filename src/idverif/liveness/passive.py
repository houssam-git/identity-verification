"""Liveness passif : vrai visage ou attaque (écran, impression), à partir de l'image."""
import cv2, numpy as np
from skimage.feature import local_binary_pattern

def crop_square(img, bbox, scale=1.8, size=128):
    """Carré centré sur le visage, scale × sa taille (inclut un peu de contexte)."""
    x1, y1, x2, y2 = bbox
    cx, cy, s = (x1 + x2) / 2, (y1 + y2) / 2, scale * max(x2 - x1, y2 - y1) / 2
    X1, Y1, X2, Y2 = int(cx - s), int(cy - s), int(cx + s), int(cy + s)
    h, w = img.shape[:2]
    pad = max(0, -X1, -Y1, X2 - w, Y2 - h)
    if pad:
        img = cv2.copyMakeBorder(img, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
        X1, Y1, X2, Y2 = X1 + pad, Y1 + pad, X2 + pad, Y2 + pad
    return cv2.resize(img[Y1:Y2, X1:X2], (size, size), interpolation=cv2.INTER_AREA)

def face_crop(img, app, scale=1.8, size=128):
    """Recadrage du plus grand visage, ou None."""
    faces = app.get(img)
    if not faces: return None
    f = max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
    return crop_square(img, f.bbox, scale, size)

def lbp_color_features(crop):
    """LBP couleur : 59 motifs × 6 canaux (YCrCb + HSV) = 354 valeurs."""
    feats = []
    for conv in (cv2.COLOR_BGR2YCrCb, cv2.COLOR_BGR2HSV):
        im = cv2.cvtColor(crop, conv)
        for c in range(3):
            lbp = local_binary_pattern(im[:, :, c], 8, 1, "nri_uniform")
            h, _ = np.histogram(lbp, bins=59, range=(0, 59))
            feats.append(h / (h.sum() + 1e-9))
    return np.concatenate(feats).astype(np.float32)

def build_cnn(pretrained=True):
    """MobileNetV3-small pré-entraîné (ImageNet), dernière couche : 2 classes (attaque, réel)."""
    import torch.nn as nn
    from torchvision.models import mobilenet_v3_small, MobileNet_V3_Small_Weights
    m = mobilenet_v3_small(weights=MobileNet_V3_Small_Weights.DEFAULT if pretrained else None)
    m.classifier[3] = nn.Linear(m.classifier[3].in_features, 2)
    return m

def pad_metrics(y_true, p_real, thr=0.5):
    """APCER : attaques acceptées ; BPCER : vrais visages refusés ; ACER : moyenne."""
    y, acc = np.asarray(y_true), np.asarray(p_real) >= thr
    apcer = acc[y == 0].mean() if (y == 0).any() else np.nan
    bpcer = (~acc[y == 1]).mean() if (y == 1).any() else np.nan
    return apcer, bpcer, (apcer + bpcer) / 2
