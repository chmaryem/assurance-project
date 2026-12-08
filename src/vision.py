import json
import sys
import time
from pathlib import Path

from ultralytics import YOLO

RACINE = Path(__file__).resolve().parent.parent
DOSSIER_ANNOTEES = RACINE / "runs" / "annotees"
SEUIL_CONF = 0.25
SEUIL_FIABLE = 0.60

# Chargé une seule fois, pas à chaque photo
MODELE = YOLO(str(RACINE / "models" / "best.onnx"), task="segment")


def analyser_photo(chemin):
    chemin = Path(chemin)
    if not chemin.is_file():
        raise FileNotFoundError(f"Photo introuvable : {chemin}")

    result = MODELE.predict(
        str(chemin), conf=SEUIL_CONF, imgsz=640,
        retina_masks=True, device="cpu", verbose=False)[0]

    DOSSIER_ANNOTEES.mkdir(parents=True, exist_ok=True)
    image_annotee = DOSSIER_ANNOTEES / chemin.name
    result.save(filename=str(image_annotee))

    sortie = {
        "photo": chemin.name,
        "statut": "aucun_degat_detecte",
        "degats": [],
        "image_annotee": str(image_annotee),
    }

        # 1. Aucun dégât trouvé : on s'arrête ici
    if result.masks is None:
        return sortie

    # 2. On récupère ce que YOLO a trouvé
    masques = result.masks.data.cpu().numpy() > 0.5
    classes = result.boxes.cls.int().tolist()
    confiances = result.boxes.conf.tolist()

    # 3. On fait une seule ligne par type de dégât
    for numero in set(classes):
        positions = [i for i, c in enumerate(classes) if c == numero]
        masque_fusionne = masques[positions].any(axis=0)
        confiance = max(confiances[i] for i in positions)

        sortie["degats"].append({
            "classe": result.names[numero],
            "confiance": round(confiance, 2),
            "surface_pct": round(float(masque_fusionne.mean() * 100), 1),
            "fiabilite": "fiable" if confiance >= SEUIL_FIABLE else "a_verifier",
        })

    # 4. On finalise le résultat
    sortie["statut"] = "degats_detectes"
    sortie["degats"].sort(key=lambda d: d["confiance"], reverse=True)

    return sortie


def analyser_photos(chemins):
    return [analyser_photo(c) for c in chemins]


if __name__ == "__main__":
    for chemin in sys.argv[1:]:
        debut = time.perf_counter()
        resultat = analyser_photo(chemin)
        duree = time.perf_counter() - debut
        print(json.dumps(resultat, indent=2, ensure_ascii=False))
        print(f"Temps : {duree:.2f} s\n")