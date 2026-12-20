# Vérification d'identité automatique : carte d'identité + selfie

> Projet du module **Vision par ordinateur** — IA & Data Science, 4IIR — EMSI Maroc, 2025/2026
> Sujet 5 : *Identity Verification — ID Cards and Selfies*

Ce système décide si la personne d'un **selfie** (ou d'une courte vidéo) est bien le **titulaire d'une carte d'identité**. À chaque étape du pipeline, une méthode **classique** de vision par ordinateur est comparée à une méthode d'**apprentissage profond**.

**Résultats clés :** 99,3 % des cartes détectées · 99,65 % d'exactitude sur LFW · **0 imposteur accepté automatiquement** sur 300 scènes de test.

---

## Pipeline

```mermaid
flowchart LR
    A[Photo de la carte<br/>+ selfie / vidéo] --> B[1. Carte<br/>YOLO11n-pose + affinage]
    B --> C[2. Qualité<br/>arbre de décision]
    C --> D[3. Visages<br/>YuNet + alignement]
    D --> E[4. Comparaison<br/>ArcFace / SFace]
    E --> F[5. Liveness<br/>EAR, rotation, défi]
    F --> G{6. Décision}
    G --> V1[PHOTO À REPRENDRE]
    G --> V2[REFUSÉ]
    G --> V3[REVUE MANUELLE]
    G --> V4[ACCEPTÉ]
```

| Étape | Méthode classique | Méthode deep learning | Choix final |
|---|---|---|---|
| 1. Détection de la carte | Canny + contours (v1, v2) | YOLO11n-pose (4 coins) | **Hybride** : YOLO + affinage Sobel / Huber |
| 2. Contrôle qualité | Variance du Laplacien, luminosité, contraste, saturés | — | Arbre de décision (profondeur 3) |
| 3. Détection de visage | Haar (Viola-Jones) | YuNet, SCRFD | **YuNet** |
| 4. Comparaison faciale | LBP + χ² | SFace, ArcFace, dlib ResNet | **ArcFace** (SFace dans l'app) |
| 5. Liveness | LBP couleur + SVM | MobileNetV3-small | **Liveness actif** (EAR + rotation + défi aléatoire) |
| 6. Décision | 2 seuils appris sur la validation (sécurité FAR ≤ 0,1 % et équilibre EER) | | 4 verdicts |

---

## Résultats

### Détection de la carte (300 scènes de test, 50 % dégradées)

| Méthode | Réussite | Erreur sur les coins |
|---|---|---|
| Classique v1 (Canny + dilatation) | 12,7 % | — |
| Classique v2 (bilatéral + Otsu + fermeture) | 24 % | 69 px |
| YOLO11n-pose | 96,7 % | 16 px |
| **Hybride** | **99,3 %** | **8,5 px** (IoU 0,969) |

### Comparaison faciale (LFW, 6 000 paires, protocole 10 folds)

| Méthode | Exactitude | EER |
|---|---|---|
| LBP + χ² (classique) | 65,9 % | 35,3 % |
| ArcFace, plus grand visage | 97,1 % | 5,0 % |
| SFace (OpenCV) | 98,8 % | 1,4 % |
| **ArcFace, visage du centre** | **99,65 %** | **0,55 %** |
| dlib ResNet | en cours | en cours |

> **Analyse d'erreur :** 35 % des paires LFW contiennent plusieurs visages. Choisir le visage **du centre** au lieu du **plus grand** fait passer l'EER de 5,0 % à 0,55 %.

### Autres étapes

| Étape | Résultat |
|---|---|
| Contrôle qualité | 99,7 % (validation croisée à 5 folds) |
| Détection de visage (YuNet) | 100 % en 7,1 ms |
| Choix de la meilleure image d'une vidéo | 86 % → 98 % |
| Carte contre selfie | FAR 0 %, FRR 3,3 % |
| Liveness actif | 4/4 verdicts corrects |
| Liveness passif (attaques simulées) | ACER 1,0 % (CNN) contre 2,5 % (SVM) |

### Système complet (300 scènes)

| Cas | ACCEPTÉ | REVUE MANUELLE | REFUSÉ |
|---|---|---|---|
| Imposteurs (150) | **0** | 1 | 149 |
| Même personne (150) | 72 | 77 | 1 |

---

## Structure du dépôt

```
idverif/
├── app/app.py                 # Application Streamlit (webcam temps réel + import)
├── configs/thresholds.yaml    # Seuils de décision appris sur la validation
├── models/                    # Modèles entraînés ou pré-entraînés
│   ├── card_pose.pt           #   YOLO11n-pose (4 coins de la carte)
│   ├── face_detection_yunet_2023mar.onnx
│   ├── face_recognition_sface_2021dec.onnx
│   ├── lbfmodel.yaml          #   68 points du visage (Facemark LBF)
│   ├── liveness_cnn.pt        #   MobileNetV3-small (liveness passif)
│   └── quality_tree.joblib    #   Arbre de décision du contrôle qualité
├── src/idverif/
│   ├── card/                  # Générateur de cartes, scènes, détection, qualité
│   ├── face/                  # Détection, extraction, meilleure image
│   ├── liveness/              # Liveness actif, passif, simulation d'attaques
│   ├── decision/              # Métriques (FAR, FRR, EER) et pipeline final
│   ├── ocr/
│   └── utils/
├── requirements_app.txt
└── tests/
```

---

## Installation et lancement (Windows)

```powershell
git clone https://github.com/houssam-git/identity-verification.git
cd identity-verification
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements_app.txt
streamlit run app/app.py
```

L'application s'ouvre dans le navigateur et propose trois onglets :
1. **Temps réel** : détection de la carte et du visage depuis la webcam ;
2. **Vérification complète** : import d'une carte et d'un selfie, puis verdict ;
3. **Carte fictive** : génération d'une carte spécimen pour tester.

L'application utilise **YuNet + SFace** : ni GPU ni compilation ne sont nécessaires.

---

## Éthique et protection des données

- **Aucune vraie carte d'identité** n'est utilisée : toutes les cartes sont des spécimens fictifs (« République d'Utopia », filigrane SPECIMEN, MRZ au format OACI 9303).
- Les vidéos personnelles utilisées pour les tests sont restées en local et ont été **supprimées après usage** (RGPD, loi marocaine 09-08).
- La base LFW n'est pas incluse dans le dépôt : elle est publique et téléchargeable séparément.

## Limites

- Les cartes et leurs dégradations sont synthétiques, donc les scores de détection sont probablement optimistes.
- Le liveness passif fonctionne sur des attaques simulées, mais **échoue sur de vraies attaques** (écran, impression) : c'est le liveness actif qui protège le système.
- Les résultats de dlib ResNet restent à compléter.

---

## Auteurs

- **Houssam El Moutaqui**
- **Saad Belkbira**
- **Hatim Tajimi**

Encadrante : **Pr. Houda ORCHI** — École Marocaine des Sciences de l'Ingénieur (EMSI)
