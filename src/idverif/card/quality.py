"""Indicateurs de qualité d'image (carte redressée)."""
import cv2

def quality_features(card):
    gray = cv2.cvtColor(card, cv2.COLOR_BGR2GRAY)
    return {"nettete": cv2.Laplacian(gray, cv2.CV_64F).var(),   # faible = flou
            "luminosite": gray.mean(),                          # faible = sombre, élevée = surexposé
            "contraste": gray.std(),
            "satures": (gray >= 254).mean()}                    # élevée = reflet ou surexposition
