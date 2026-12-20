"""Synthèse de scènes : carte posée sur un fond + dégradations étiquetées."""
import numpy as np, cv2

def random_background(rng, w=1280, h=960):
    """Fond bruité + objets parasites (rectangles, lignes) qui piègent la détection."""
    npr = np.random.default_rng(rng.randint(0, 10**9))
    bg = np.clip(np.full((h, w, 3), npr.integers(30, 220, 3)) + npr.normal(0, 12, (h, w, 3)), 0, 255).astype(np.uint8)
    for _ in range(rng.randint(3, 10)):
        color = tuple(int(c) for c in npr.integers(0, 255, 3))
        x, y = rng.randint(0, w), rng.randint(0, h)
        if rng.random() < 0.5:
            cv2.rectangle(bg, (x, y), (x + rng.randint(50, 300), y + rng.randint(50, 300)), color, -1)
        else:
            cv2.line(bg, (x, y), (rng.randint(0, w), rng.randint(0, h)), color, rng.randint(1, 6))
    return bg

def place_card(card, bg, rng):
    """Projette la carte dans le fond par homographie. Renvoie (scène, coins TL-TR-BR-BL, masque)."""
    h, w = bg.shape[:2]; ch, cw = card.shape[:2]
    s = rng.uniform(0.40, 0.65) * w / cw                                    # échelle
    hw, hh = cw * s / 2, ch * s / 2
    a = np.deg2rad(rng.uniform(-25, 25))                                    # rotation
    R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]], np.float32)
    dst = np.array([[-hw, -hh], [hw, -hh], [hw, hh], [-hw, hh]], np.float32) @ R.T
    dst += [rng.uniform(0.35, 0.65) * w, rng.uniform(0.35, 0.65) * h]       # position
    dst += np.array([[rng.uniform(-.08, .08) * 2 * hw, rng.uniform(-.08, .08) * 2 * hh] for _ in range(4)])  # perspective
    dst = dst.astype(np.float32)
    src = np.array([[0, 0], [cw, 0], [cw, ch], [0, ch]], np.float32)
    H = cv2.getPerspectiveTransform(src, dst)
    warped = cv2.warpPerspective(card, H, (w, h))
    mask = cv2.warpPerspective(np.full((ch, cw), 255, np.uint8), H, (w, h))
    out = bg.copy(); out[mask > 0] = warped[mask > 0]
    return out, dst, mask

def degrade(img, mask, kind, rng):
    """Dégradation contrôlée : l'étiquette 'kind' sert de vérité terrain au contrôle qualité."""
    npr = np.random.default_rng(rng.randint(0, 10**9))
    out = img.astype(np.float32)
    if kind == "flou":
        k = rng.choice([15, 21, 27]); out = cv2.GaussianBlur(out, (k, k), 0)
    elif kind == "reflet":
        ys, xs = np.nonzero(mask); i = rng.randrange(len(xs)); r = rng.randint(60, 140)
        yy, xx = np.mgrid[:img.shape[0], :img.shape[1]]
        out += 255 * 1.2 * np.exp(-((xx - xs[i])**2 + (yy - ys[i])**2) / (2 * r**2))[..., None]
    elif kind == "sombre":
        out = out * rng.uniform(0.15, 0.3) + npr.normal(0, 4, out.shape)
    elif kind == "surexpose":
        out = out * rng.uniform(1.6, 2.0)
    return np.clip(out, 0, 255).astype(np.uint8)
