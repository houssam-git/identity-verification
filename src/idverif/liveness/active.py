"""Liveness actif : défi aléatoire (clignement + rotation de la tête) vérifié sur une vidéo."""
import random
import cv2, numpy as np

LEFT_EYE, RIGHT_EYE = list(range(36, 42)), list(range(42, 48))   # indices des yeux (modèle 68 points)
CHALLENGES = {"gauche": -1, "droite": +1}   # calibré sur une vraie vidéo (caméra frontale en miroir)

class LandmarkLBF:
    """68 points du visage : OpenCV Facemark LBF (méthode classique, forêts de régression)."""
    def __init__(self, model_path):
        self.fm = cv2.face.createFacemarkLBF()
        self.fm.loadModel(model_path)
    def __call__(self, img, box):
        """box = (x, y, w, h). Renvoie un tableau (68, 2) ou None."""
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        ok, lms = self.fm.fit(gray, np.array([box], dtype=np.int32))
        return np.asarray(lms[0], np.float32).reshape(-1, 2) if ok else None

def eye_aspect_ratio(p):
    """EAR = (hauteurs de l'œil) / (2 × largeur). Environ 0,3 œil ouvert, proche de 0 œil fermé."""
    return (np.linalg.norm(p[1] - p[5]) + np.linalg.norm(p[2] - p[4])) / (2 * np.linalg.norm(p[0] - p[3]) + 1e-9)

def signed_yaw(kps):
    """Décalage signé du nez par rapport au milieu des yeux (0 = de face)."""
    le, re, nose = kps[0], kps[1], kps[2]
    return float((nose[0] - (le[0] + re[0]) / 2) / max(np.linalg.norm(re - le), 1))

def read_frames(path, max_frames=120, width=640):
    """Lit une vidéo (au plus max_frames frames, redimensionnées). Renvoie (frames, fps effectif)."""
    cap = cv2.VideoCapture(path)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    step = max(1, int(np.ceil(n / max_frames)))
    frames, i = [], 0
    while True:
        ok, fr = cap.read()
        if not ok: break
        if i % step == 0:
            s = width / fr.shape[1]
            frames.append(cv2.resize(fr, None, fx=s, fy=s) if s < 1 else fr)
        i += 1
    cap.release()
    return frames, fps / step

def analyse_frames(frames, app, lbf):
    """Pour chaque frame : nombre de visages, EAR, rotation, embedding."""
    rows = []
    for i, fr in enumerate(frames):
        faces = app.get(fr)
        r = {"i": i, "nb_visages": len(faces), "ear": np.nan, "yaw": np.nan, "emb": None}
        if faces:
            f = max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
            x1, y1, x2, y2 = f.bbox.astype(int)
            lm = lbf(fr, (x1, y1, x2 - x1, y2 - y1))
            if lm is not None and len(lm) >= 48:
                r["ear"] = (eye_aspect_ratio(lm[LEFT_EYE]) + eye_aspect_ratio(lm[RIGHT_EYE])) / 2
            r["yaw"], r["emb"] = signed_yaw(f.kps), f.normed_embedding
        rows.append(r)
    return rows

def blink_events(ears, rel=0.75):
    """Début de chaque clignement : EAR < 75 % de la médiane (œil ouvert), puis réouverture."""
    ears = np.asarray(ears, float)
    closed = ears < rel * np.nanmedian(ears)
    starts = [i for i in range(1, len(ears)) if closed[i] and not closed[i - 1]]
    return [s for s in starts if np.any(~closed[s + 1:])]

def turn_events(yaws, side, thr=0.25):
    """Frames où la tête est tournée du côté demandé (side = +1 ou -1)."""
    y = np.asarray(yaws, float)
    return [i for i in range(len(y)) if not np.isnan(y[i]) and side * y[i] > thr]

def random_challenge(rng=None):
    """Défi aléatoire : clignement + rotation (gauche ou droite), dans un ordre aléatoire."""
    rng = rng or random.Random()
    steps = ["cligner", rng.choice(["gauche", "droite"])]
    rng.shuffle(steps)
    return steps

def verify_challenge(rows, challenge, id_thr=0.253):
    """Vérifie l'ordre du défi, la stabilité de l'identité et l'unicité du visage."""
    events = {"cligner": blink_events([r["ear"] for r in rows]),
              **{k: turn_events([r["yaw"] for r in rows], s) for k, s in CHALLENGES.items()}}
    t, done = 0, []
    for step in challenge:
        nxt = [i for i in events[step] if i >= t]
        if not nxt:
            return {"ok": False, "raison": f"étape « {step} » non réalisée ou pas dans l'ordre",
                    "etapes_ok": done, "events": events}
        done.append((step, nxt[0])); t = nxt[0] + 1
    embs = [r["emb"] for r in rows if r["emb"] is not None]
    sim_min = min(float(np.dot(embs[0], e)) for e in embs) if embs else -1.0
    multi = max(r["nb_visages"] for r in rows) > 1
    ok = sim_min >= id_thr and not multi
    raison = "OK" if ok else ("plusieurs visages" if multi else f"identité instable (similarité min {sim_min:.2f})")
    return {"ok": ok, "raison": raison, "etapes_ok": done, "sim_min": round(sim_min, 3), "events": events}
