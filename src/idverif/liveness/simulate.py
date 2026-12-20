"""Simulation d'attaques de présentation (écran, impression) à partir de vraies photos."""
import cv2, numpy as np

def _border(img, rng, color):
    """Bord d'écran ou de feuille sur 1 ou 2 côtés (5 à 15 % de la largeur)."""
    out = img.copy(); h, w = out.shape[:2]
    for side in rng.choice(4, size=rng.integers(1, 3), replace=False):
        t = int(rng.uniform(0.05, 0.15) * w)
        if side == 0: out[:t] = color
        elif side == 1: out[-t:] = color
        elif side == 2: out[:, :t] = color
        else: out[:, -t:] = color
    return out

def _alias_resize(big, w, h, rng):
    """Réduction à un facteur non entier puis retour à (w, h) : crée du repliement (moiré)."""
    k = rng.uniform(0.85, 1.15)
    small = cv2.resize(big, (int(w * k), int(h * k)), interpolation=cv2.INTER_LINEAR)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)

def capture(img, rng):
    """Chaîne « appareil photo » appliquée aux DEUX classes : luminosité, léger flou, bruit, JPEG.
    Ainsi le modèle ne peut pas tricher en reconnaissant juste la recompression."""
    out = img.astype(np.float32) * rng.uniform(0.8, 1.2) + rng.uniform(-15, 15)
    if rng.random() < 0.5:
        out = cv2.GaussianBlur(out, (3, 3), rng.uniform(0.3, 1.0))
    out = np.clip(out + rng.normal(0, rng.uniform(1, 4), out.shape), 0, 255).astype(np.uint8)
    _, buf = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(60, 95))])
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)

def simulate_screen(img, rng):
    """Photo affichée sur un écran puis refilmée : sous-pixels RGB, moiré, teinte bleutée, reflet, bord noir."""
    h, w = img.shape[:2]; S = 3
    big = cv2.resize(img, (w * S, h * S), interpolation=cv2.INTER_NEAREST).astype(np.float32)
    mask = np.zeros_like(big)
    for c in range(3):                                   # colonnes R, G, B (ordre BGR d'OpenCV)
        mask[:, c::3, 2 - c] = 1.0
    a = rng.uniform(0.15, 0.35)
    big = big * (1 - a + a * 3 * mask)                   # structure des sous-pixels
    yy, xx = np.mgrid[:h * S, :w * S].astype(np.float32)
    th, f = rng.uniform(0, np.pi), rng.uniform(0.05, 0.25)
    big += rng.uniform(4, 14) * np.sin(2 * np.pi * f * (xx * np.cos(th) + yy * np.sin(th)))[..., None]   # moiré
    big *= np.array([rng.uniform(1.0, 1.12), 1.0, rng.uniform(0.9, 1.0)], np.float32)                    # teinte bleutée
    cx, cy, r = rng.uniform(0, w * S), rng.uniform(0, h * S), rng.uniform(0.2, 0.5) * w * S
    big += rng.uniform(20, 60) * np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * r ** 2))[..., None]      # reflet
    out = _alias_resize(np.clip(big, 0, 255).astype(np.uint8), w, h, rng)
    return capture(_border(out, rng, (10, 10, 10)), rng)

def simulate_print(img, rng):
    """Photo imprimée puis refilmée : couleurs ternes, teinte papier, trame d'impression, texture, bord blanc."""
    h, w = img.shape[:2]; S = 3
    out = img.astype(np.float32)
    g = out.mean(2, keepdims=True)
    out = g + rng.uniform(0.55, 0.85) * (out - g)                          # saturation réduite
    out = 128 + rng.uniform(0.7, 0.9) * (out - 128) + rng.uniform(0, 15)   # contraste réduit
    out *= np.array([rng.uniform(0.85, 0.95), rng.uniform(0.95, 1.0), 1.0], np.float32)   # teinte chaude
    big = cv2.resize(out, (w * S, h * S), interpolation=cv2.INTER_LINEAR)
    yy, xx = np.mgrid[:h * S, :w * S].astype(np.float32)
    p, th = rng.uniform(3, 6), rng.uniform(0, np.pi / 2)
    u, v = xx * np.cos(th) + yy * np.sin(th), -xx * np.sin(th) + yy * np.cos(th)
    big += rng.uniform(6, 16) * (np.cos(2 * np.pi * u / p) * np.cos(2 * np.pi * v / p))[..., None]   # trame
    paper = cv2.GaussianBlur(rng.normal(0, 1, (h * S, w * S)).astype(np.float32), (0, 0), 3)
    big += rng.uniform(3, 8) * (paper / (paper.std() + 1e-6))[..., None]                            # texture papier
    out = _alias_resize(np.clip(big, 0, 255).astype(np.uint8), w, h, rng)
    return capture(_border(out, rng, (245, 245, 240)), rng)
