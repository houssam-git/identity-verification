"""Décision finale : assemble tous les contrôles et rend un verdict expliqué."""
import numpy as np, pandas as pd
from idverif.card import detect_classic as dc
from idverif.card.quality import quality_features
from idverif.liveness import active as la
from idverif.liveness import passive as lp
from idverif.face.best_frame import select_best_frame

OK, ATTN, ECHEC, NA = "OK", "ATTENTION", "ECHEC", "NON ÉVALUÉ"
QUALITY_COLS = ["nettete", "luminosite", "contraste", "satures"]

class Verifier:
    """Pipeline complet : carte → selfie → liveness actif + passif → comparaison → verdict à 3 zones."""
    def __init__(self, card_detector, quality_tree, app, embedder, lbf, pad_predict,
                 thr_accept, thr_reject, pad_review=0.5, pad_reject=0.1):
        self.card_detector, self.quality_tree, self.app = card_detector, quality_tree, app
        self.embedder, self.lbf, self.pad_predict = embedder, lbf, pad_predict
        self.thr_accept, self.thr_reject = thr_accept, thr_reject      # seuils ArcFace (sécurité, équilibre)
        self.pad_review, self.pad_reject = pad_review, pad_reject      # seuils du liveness passif

    def run(self, scene, frames, challenge=None):
        """scene : photo de la carte ; frames : selfie (1 image) ou vidéo (liste d'images) ; challenge : défi actif."""
        rep, out = [], {"carte": None, "selfie": None, "score": None}

        # 1) Carte : détection, redressement, qualité, visage
        quad, _ = self.card_detector(scene)
        if quad is None:
            rep.append(("Carte détectée", ECHEC, "aucune carte trouvée"))
            return self._verdict(rep, out)
        card = dc.rectify(scene, quad); out["carte"] = card
        q = self.quality_tree.predict(pd.DataFrame([quality_features(card)])[QUALITY_COLS])[0]
        rep.append(("Carte détectée", OK, "détection hybride YOLO + affinage"))
        rep.append(("Qualité de la carte", OK if q == "normal" else ATTN,
                    "normale" if q == "normal" else f"{q} → reprendre la photo"))
        e_card = self.embedder.embed(card)
        rep.append(("Visage sur la carte", OK if e_card is not None else ATTN,
                    "trouvé" if e_card is not None else "introuvable (reflet ?) → reprendre la photo"))

        # 2) Liveness actif (vidéo + défi)
        if challenge is not None and len(frames) > 1:
            v = la.verify_challenge(la.analyse_frames(frames, self.app, self.lbf), challenge)
            st = OK if v["ok"] else (ATTN if v["raison"] == "plusieurs visages" else ECHEC)
            rep.append(("Liveness actif", st, f"défi {challenge} : {v['raison']}"))
        else:
            rep.append(("Liveness actif", NA, "image seule (pas de vidéo)"))

        # 3) Meilleure frame du selfie
        best = select_best_frame(frames, self.app)
        if best is None:
            rep.append(("Visage du selfie", ECHEC, "aucun visage détecté"))
            return self._verdict(rep, out)
        selfie = best[1]; out["selfie"] = selfie
        rep.append(("Visage du selfie", OK, f"meilleure frame {best[0] + 1}/{len(frames)}"))

        # 4) Liveness passif (CNN de texture) sur une dizaine de frames
        step = max(1, len(frames) // 10)
        crops = [c for c in (lp.face_crop(fr, self.app) for fr in frames[::step]) if c is not None]
        if crops:
            p = float(np.mean(self.pad_predict(np.stack(crops))))
            st = OK if p >= self.pad_review else (ATTN if p >= self.pad_reject else ECHEC)
            rep.append(("Liveness passif", st, f"probabilité visage réel = {p:.2f}"))

        # 5) Comparaison faciale carte / selfie (ArcFace, visage du centre)
        e_self = self.embedder.embed(selfie)
        if e_card is not None and e_self is not None:
            s = self.embedder.score(e_card, e_self); out["score"] = s
            st = OK if s >= self.thr_accept else (ECHEC if s < self.thr_reject else ATTN)
            rep.append(("Même personne", st,
                        f"similarité {s:.3f} (accepté ≥ {self.thr_accept:.3f}, refusé < {self.thr_reject:.3f})"))
        return self._verdict(rep, out)

    @staticmethod
    def _verdict(rep, out):
        """Un ÉCHEC → REFUSÉ ; sinon une ATTENTION → REVUE MANUELLE ; sinon ACCEPTÉ."""
        sts = [s for _, s, _ in rep]
        out["verdict"] = "REFUSÉ" if ECHEC in sts else ("REVUE MANUELLE" if ATTN in sts else "ACCEPTÉ")
        out["rapport"] = rep
        return out

def print_report(res, titre=""):
    """Affiche le rapport de décision lisible."""
    icon = {OK: "✔", ATTN: "!", ECHEC: "✘", NA: "–"}
    print(f"\n=== {titre} → {res['verdict']} ===")
    for nom, st, detail in res["rapport"]:
        print(f"  [{icon[st]}] {nom:22s} {st:11s} {detail}")

# ---- Version 2 : 4e verdict « PHOTO À REPRENDRE » ----
REPRENDRE = "À REPRENDRE"
_run_v1 = Verifier.run

def _run_v2(self, scene, frames, challenge=None):
    """Les problèmes de qualité de la carte deviennent « À REPRENDRE » au lieu de « ATTENTION »."""
    out = _run_v1(self, scene, frames, challenge)
    rep = [(n, REPRENDRE if n in ("Qualité de la carte", "Visage sur la carte") and s == ATTN else s, d)
           for n, s, d in out["rapport"]]
    sts = [s for _, s, _ in rep]
    out["rapport"] = rep
    out["verdict"] = ("REFUSÉ" if ECHEC in sts else "PHOTO À REPRENDRE" if REPRENDRE in sts
                      else "REVUE MANUELLE" if ATTN in sts else "ACCEPTÉ")
    return out
Verifier.run = _run_v2

def print_report(res, titre=""):
    icon = {OK: "✔", ATTN: "!", ECHEC: "✘", NA: "–", REPRENDRE: "↻"}
    print(f"\n=== {titre} → {res['verdict']} ===")
    for nom, st, detail in res["rapport"]:
        print(f"  [{icon[st]}] {nom:22s} {st:11s} {detail}")
