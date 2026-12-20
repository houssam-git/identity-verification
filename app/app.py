"""Application Streamlit : vérification d'identité (carte + selfie).
Onglets : 1) temps réel webcam  2) vérification complète (import ou photo)  3) carte fictive.
Lancement :  streamlit run app/app.py"""
import sys, os, time, random, tempfile, threading, collections
from pathlib import Path
import numpy as np, pandas as pd, cv2, yaml, joblib, av, streamlit as st
from streamlit_webrtc import webrtc_streamer

ROOT = Path(__file__).resolve().parents[1]            # dossier idverif/
sys.path.insert(0, str(ROOT / "src"))
MODELS = ROOT / "models"
from idverif.face.yunet_app import FaceAppYuNet, SFaceEmbedderApp
from idverif.card import detect_classic as dc, detect_dl as ddl, generator as gen, scene as scn
from idverif.liveness import active as la, passive as lp
from idverif.decision import pipeline as dp

st.set_page_config(page_title="Vérification d'identité", page_icon="🪪", layout="wide")
YUNET = str(MODELS / "face_detection_yunet_2023mar.onnx")
SFACE = str(MODELS / "face_recognition_sface_2021dec.onnx")
LBF = str(MODELS / "lbfmodel.yaml")
CARD_W = str(MODELS / "card_pose.pt")

# ---------------------------------------------------------------- chargement des modèles (une seule fois)
@st.cache_resource
def load_verifier():
    """Pipeline complet de la phase 6 (version CPU : YuNet + SFace au lieu d'InsightFace)."""
    import torch, torchvision.transforms as T
    app = FaceAppYuNet(YUNET, SFACE)
    thr = yaml.safe_load(open(ROOT / "configs" / "thresholds.yaml"))["sface"]
    cnn = lp.build_cnn(pretrained=False)
    cnn.load_state_dict(torch.load(MODELS / "liveness_cnn.pt", map_location="cpu")); cnn.eval()
    tf = T.Compose([T.ToTensor(), T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])

    @torch.no_grad()
    def pad_predict(crops):
        x = torch.stack([tf(cv2.cvtColor(c, cv2.COLOR_BGR2RGB)) for c in crops])
        return torch.softmax(cnn(x), 1)[:, 1].numpy()

    v = dp.Verifier(card_detector=ddl.CardDetectorHybrid(ddl.CardDetectorDL(CARD_W)),
                    quality_tree=joblib.load(MODELS / "quality_tree.joblib"), app=app,
                    embedder=SFaceEmbedderApp(app), lbf=la.LandmarkLBF(LBF), pad_predict=pad_predict,
                    thr_accept=thr["securite_far_0.1%"], thr_reject=thr["equilibre_eer"])
    return v, app

@st.cache_resource
def load_live():
    """Modèles du temps réel (instances séparées : le flux vidéo tourne dans un autre thread)."""
    return FaceAppYuNet(YUNET, SFACE), ddl.CardDetectorDL(CARD_W), la.LandmarkLBF(LBF)

class LiveState:
    """État partagé entre le thread vidéo et l'interface (protégé par un verrou)."""
    def __init__(self):
        self.lock = threading.Lock()
        self.opts = {"visage": True, "carte": True, "liveness": True, "methode": "Hybride (YOLO)", "every": 3}
        self.last = None                                  # dernière image brute (pour la capture)
        self.ears = collections.deque(maxlen=60)
        self.closed, self.blinks, self.n, self.quad = False, 0, 0, None

@st.cache_resource
def live_state():
    return LiveState()

# ---------------------------------------------------------------- outils
def read_upload_image(f):
    return None if f is None else cv2.imdecode(np.frombuffer(f.getvalue(), np.uint8), cv2.IMREAD_COLOR)

def to_rgb(im):
    return None if im is None else cv2.cvtColor(im, cv2.COLOR_BGR2RGB)

def show_verdict(res):
    msg = f"**{res['verdict']}**"
    {"ACCEPTÉ": st.success, "REFUSÉ": st.error, "REVUE MANUELLE": st.warning}.get(res["verdict"], st.info)(msg)
    st.table(pd.DataFrame(res["rapport"], columns=["Contrôle", "Statut", "Détail"]))
    c1, c2 = st.columns(2)
    if res["carte"] is not None: c1.image(to_rgb(res["carte"]), caption="Carte redressée")
    if res["selfie"] is not None: c2.image(to_rgb(res["selfie"]), caption="Meilleure frame du selfie")

TXT = {"cligner": "👁️ clignez des yeux", "gauche": "⬅️ tournez la tête à GAUCHE", "droite": "➡️ tournez la tête à DROITE"}

# ---------------------------------------------------------------- interface
st.title("🪪 Vérification d'identité : carte + selfie")
st.caption("Projet de vision par ordinateur. Cartes fictives (SPECIMEN) pour les tests ; aucune image n'est enregistrée.")
tab_live, tab_verif, tab_carte = st.tabs(["🎥 Temps réel", "✅ Vérification complète", "🪪 Créer une carte fictive"])

# ---------- 1) Temps réel : visage + carte + clignements/rotation
with tab_live:
    face_app, card_det, lbf_live = load_live()
    S = live_state()
    c1, c2, c3, c4 = st.columns(4)
    S.opts["visage"] = c1.checkbox("Détecter le visage", True)
    S.opts["carte"] = c2.checkbox("Détecter la carte", True)
    S.opts["liveness"] = c3.checkbox("Clignements / rotation", True)
    S.opts["methode"] = c4.selectbox("Méthode carte", ["Hybride (YOLO)", "YOLO seul", "Classique v2"])
    S.opts["every"] = st.slider("Détection de carte toutes les N images (plus grand = plus fluide)", 1, 10, 3)

    def callback(frame):
        img = frame.to_ndarray(format="bgr24")
        t0 = time.time()
        with S.lock:
            S.last = img.copy()
            opts = dict(S.opts)
        vis = img.copy()

        if opts["visage"] or opts["liveness"]:
            faces = face_app.get(img)
            if opts["visage"]:
                for f in faces:
                    x1, y1, x2, y2 = f.bbox.astype(int)
                    cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    for (x, y) in f.kps.astype(int):
                        cv2.circle(vis, (x, y), 3, (0, 255, 255), -1)
                    cv2.putText(vis, f"visage {f.det_score:.2f}", (x1, y1 - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                if len(faces) > 1:
                    cv2.putText(vis, "ATTENTION : plusieurs visages", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            if opts["liveness"] and faces:
                f = max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
                x1, y1, x2, y2 = f.bbox.astype(int)
                lm = lbf_live(img, (x1, y1, x2 - x1, y2 - y1))
                if lm is not None and len(lm) >= 48:
                    ear = (la.eye_aspect_ratio(lm[la.LEFT_EYE]) + la.eye_aspect_ratio(lm[la.RIGHT_EYE])) / 2
                    with S.lock:
                        S.ears.append(ear)
                        if len(S.ears) >= 10:
                            closed = ear < 0.75 * np.median(S.ears)      # œil fermé : EAR < 75 % de la médiane
                            if S.closed and not closed:
                                S.blinks += 1                           # réouverture = un clignement
                            S.closed = closed
                        blinks = S.blinks
                    yaw = la.signed_yaw(f.kps)
                    cv2.putText(vis, f"EAR {ear:.2f} | clignements {blinks} | rotation {yaw:+.2f}",
                                (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)

        if opts["carte"]:
            with S.lock:
                S.n += 1; n = S.n
            if n % opts["every"] == 0:
                if opts["methode"] == "Classique v2":
                    q, _ = dc.detect_card_classic_v2(img)
                else:
                    q, _ = card_det(img, conf=0.5)
                    if q is not None and opts["methode"] == "Hybride (YOLO)":
                        q = ddl.refine_quad(img, q)
                with S.lock:
                    S.quad = q
            with S.lock:
                q = S.quad
            if q is not None:
                cv2.polylines(vis, [np.int32(q)], True, (255, 0, 0), 3)
                cv2.putText(vis, "carte", tuple(np.int32(q[0])), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 0, 0), 2)

        cv2.putText(vis, f"{1 / max(time.time() - t0, 1e-3):.0f} img/s", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        return av.VideoFrame.from_ndarray(vis, format="bgr24")

    webrtc_streamer(key="live", video_frame_callback=callback, async_processing=True,
                    media_stream_constraints={"video": True, "audio": False})

    b1, b2, b3 = st.columns(3)
    if b1.button("📸 Utiliser l'image actuelle comme CARTE"):
        with S.lock: st.session_state["carte_live"] = None if S.last is None else S.last.copy()
        st.toast("Image de carte capturée (onglet Vérification).")
    if b2.button("📸 Utiliser l'image actuelle comme SELFIE"):
        with S.lock: st.session_state["selfie_live"] = None if S.last is None else S.last.copy()
        st.toast("Selfie capturé (onglet Vérification).")
    if b3.button("🔄 Remettre le compteur de clignements à zéro"):
        with S.lock: S.blinks, S.closed = 0, False; S.ears.clear()
    st.info("Astuce : si la carte n'est pas détectée, essaie « Classique v2 ». Le modèle YOLO a été entraîné "
            "sur des cartes fictives : il peut avoir du mal avec une vraie carte (limite à signaler).")

# ---------- 2) Vérification complète
with tab_verif:
    verifier, _ = load_verifier()
    st.subheader("1. La carte d'identité")
    src_c = st.radio("Source de la carte", ["Importer une image", "Photo webcam", "Capture du temps réel"], horizontal=True)
    card_img = None
    if src_c == "Importer une image":
        card_img = read_upload_image(st.file_uploader("Image de la carte", ["jpg", "jpeg", "png"], key="up_carte"))
    elif src_c == "Photo webcam":
        card_img = read_upload_image(st.camera_input("Photographie la carte", key="cam_carte"))
    else:
        card_img = st.session_state.get("carte_live")
    if card_img is not None: st.image(to_rgb(card_img), width=350)

    st.subheader("2. Le selfie")
    src_s = st.radio("Source du selfie", ["Vidéo importée (avec défi)", "Photo importée", "Photo webcam", "Capture du temps réel"], horizontal=True)
    frames, challenge = None, None
    if src_s == "Vidéo importée (avec défi)":
        if st.button("🎲 Nouveau défi"):
            st.session_state["defi"] = la.random_challenge()
        defi = st.session_state.get("defi")
        if defi:
            st.markdown("### Défi : " + "  **puis**  ".join(TXT[s] for s in defi))
            vf = st.file_uploader("Vidéo selfie (≈ 5 s) où tu réalises le défi", ["mp4", "mov", "avi", "webm"], key="up_video")
            if vf is not None:
                tmp = tempfile.NamedTemporaryFile(delete=False, suffix=Path(vf.name).suffix); tmp.write(vf.getvalue()); tmp.close()
                frames, _ = la.read_frames(tmp.name); os.remove(tmp.name)        # la vidéo n'est pas conservée
                challenge = defi
        else:
            st.info("Clique sur **Nouveau défi**, filme-toi en le réalisant, puis importe la vidéo.")
    else:
        if src_s == "Photo importée":
            im = read_upload_image(st.file_uploader("Photo selfie", ["jpg", "jpeg", "png"], key="up_selfie"))
        elif src_s == "Photo webcam":
            im = read_upload_image(st.camera_input("Prends un selfie", key="cam_selfie"))
        else:
            im = st.session_state.get("selfie_live")
        if im is not None:
            frames = [im]; st.image(to_rgb(im), width=250)
            st.caption("Photo seule : le liveness actif ne peut pas être évalué.")

    if st.button("✅ Vérifier", type="primary", disabled=card_img is None or frames is None):
        with st.spinner("Analyse en cours…"):
            show_verdict(verifier.run(card_img, frames, challenge))

# ---------- 3) Carte fictive
with tab_carte:
    _, app_c = load_verifier()
    src = st.radio("Portrait", ["Photo webcam", "Importer une image"], horizontal=True)
    portrait = read_upload_image(st.camera_input("Portrait", key="cam_portrait") if src == "Photo webcam"
                                 else st.file_uploader("Portrait", ["jpg", "jpeg", "png"], key="up_portrait"))
    if portrait is not None and st.button("Générer la carte SPECIMEN"):
        faces = app_c.get(portrait)
        if not faces:
            st.error("Aucun visage détecté sur le portrait.")
        else:
            f = max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
            tmp = os.path.join(tempfile.gettempdir(), "portrait_tmp.jpg")
            cv2.imwrite(tmp, lp.crop_square(portrait, f.bbox, scale=2.2, size=250))
            rng = random.Random()
            card, _ = gen.generate_card(tmp, rng); os.remove(tmp)
            while True:
                s, c, _ = scn.place_card(card, scn.random_background(rng), rng)
                if (c >= 0).all() and (c[:, 0] < s.shape[1]).all() and (c[:, 1] < s.shape[0]).all():
                    break
            st.image(to_rgb(s), caption="Carte fictive posée sur un fond")
            st.download_button("⬇️ Télécharger", cv2.imencode(".png", s)[1].tobytes(), "carte_specimen.png", "image/png")
