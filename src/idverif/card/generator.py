"""Générateur de cartes d'identité FICTIVES (pays imaginaire, filigrane SPECIMEN)."""
import datetime
import numpy as np, cv2
from PIL import Image, ImageDraw, ImageFont
from matplotlib import font_manager

CARD_W, CARD_H = 856, 540            # format ID-1 (85,6 x 54 mm) à 10 px/mm
PHOTO_BOX = (40, 120, 260, 400)      # (x1, y1, x2, y2) de la photo sur la carte
STATE = "UTO"                        # code pays fictif utilisé dans les spécimens OACI
FONT = font_manager.findfont("DejaVu Sans")
FONT_MONO = font_manager.findfont("DejaVu Sans Mono")
SURNAMES = ["ALAMI", "BENNANI", "MARTIN", "GARCIA", "NGUYEN", "SMITH", "HADDAD", "ROSSI", "SILVA", "DUPONT"]
GIVEN = ["SARA", "YOUSSEF", "LINA", "OMAR", "EMMA", "ADAM", "NORA", "KARIM", "LEA", "SAMI"]

def check_digit(s):
    """Chiffre de contrôle OACI 9303 : poids 7-3-1, A=10..Z=35, '<'=0."""
    val = lambda c: int(c) if c.isdigit() else (ord(c) - 55 if c.isalpha() else 0)
    return str(sum(val(c) * (7, 3, 1)[i % 3] for i, c in enumerate(s)) % 10)

def make_mrz_td1(doc_no, birth, sex, expiry, surname, given):
    """MRZ au format TD1 (cartes d'identité) : 3 lignes de 30 caractères."""
    l1 = ("I<" + STATE + doc_no + check_digit(doc_no)).ljust(30, "<")
    l2 = (birth + check_digit(birth) + sex + expiry + check_digit(expiry) + STATE).ljust(29, "<")
    l2 += check_digit(l1[5:30] + l2[0:7] + l2[8:15] + l2[18:29])   # chiffre de contrôle composite
    l3 = (surname + "<<" + given).ljust(30, "<")[:30]
    return [l1, l2, l3]

def load_face_crop(path):
    """Recadre le centre d'une image LFW (250x250) au format de la photo d'identité."""
    crop = cv2.imread(path)[45:205, 62:188]
    return cv2.resize(crop, (PHOTO_BOX[2] - PHOTO_BOX[0], PHOTO_BOX[3] - PHOTO_BOX[1]))

def generate_card(face_path, rng):
    """Renvoie (carte en BGR, métadonnées de vérité terrain). rng : random.Random (reproductible)."""
    surname, given, sex = rng.choice(SURNAMES), rng.choice(GIVEN), rng.choice("MF")
    birth = datetime.date(rng.randint(1960, 2005), rng.randint(1, 12), rng.randint(1, 28))
    expiry = datetime.date(rng.randint(2027, 2035), rng.randint(1, 12), rng.randint(1, 28))
    doc_no = "".join(rng.choice("ABCDEFGHJKLMNPRSTUVWXYZ") for _ in range(2)) + \
             "".join(rng.choice("0123456789") for _ in range(7))
    mrz = make_mrz_td1(doc_no, birth.strftime("%y%m%d"), sex, expiry.strftime("%y%m%d"), surname, given)

    # Fond : couleur pastel avec un léger dégradé horizontal
    base = np.array([rng.randint(180, 240) for _ in range(3)], np.float32)
    grad = np.linspace(0.85, 1.05, CARD_W, dtype=np.float32)[None, :, None]
    bg = np.clip(base * grad * np.ones((CARD_H, 1, 1), np.float32), 0, 255).astype(np.uint8)
    card = Image.fromarray(bg)
    d = ImageDraw.Draw(card)
    F = lambda size, mono=False: ImageFont.truetype(FONT_MONO if mono else FONT, size)

    # Bandeau de titre, photo, champs texte
    d.rectangle([0, 0, CARD_W, 70], fill=(30, 60, 120))
    d.text((20, 18), "RÉPUBLIQUE D'UTOPIA · CARTE D'IDENTITÉ", font=F(30), fill=(255, 255, 255))
    card.paste(Image.fromarray(cv2.cvtColor(load_face_crop(face_path), cv2.COLOR_BGR2RGB)), PHOTO_BOX[:2])
    fields = {"nom": surname, "prenom": given, "sexe": sex, "naissance": birth.strftime("%d.%m.%Y"),
              "numero": doc_no, "expiration": expiry.strftime("%d.%m.%Y")}
    labels = [("NOM", "nom"), ("PRÉNOM", "prenom"), ("SEXE", "sexe"),
              ("NÉ(E) LE", "naissance"), ("N° DOCUMENT", "numero"), ("EXPIRE LE", "expiration")]
    for k, (lab, key) in enumerate(labels):
        y = 100 + 50 * k
        d.text((300, y), lab, font=F(16), fill=(70, 70, 70))
        d.text((300, y + 18), fields[key], font=F(24), fill=(0, 0, 0))

    # Zone MRZ (bas de la carte)
    d.rectangle([0, 410, CARD_W, CARD_H], fill=(245, 245, 245))
    for i, line in enumerate(mrz):
        d.text((30, 420 + 38 * i), line, font=F(26, mono=True), fill=(0, 0, 0))

    # Filigrane SPECIMEN semi-transparent
    wm = Image.new("RGBA", card.size, (0, 0, 0, 0))
    ImageDraw.Draw(wm).text((250, 180), "SPECIMEN", font=F(90), fill=(200, 0, 0, 70))
    card = Image.alpha_composite(card.convert("RGBA"), wm.rotate(15)).convert("RGB")

    return cv2.cvtColor(np.array(card), cv2.COLOR_RGB2BGR), {"fields": fields, "mrz": mrz, "photo_box": PHOTO_BOX}
