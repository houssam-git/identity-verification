"""Extraction du visage principal."""
def largest_face(app, img):
    """Plus grand visage détecté par InsightFace, ou None."""
    faces = app.get(img)
    return max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1])) if faces else None
