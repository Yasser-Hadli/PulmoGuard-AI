"""Run from the repository root with python -m streamlit run vision/streamlit_app.py."""

from csv import DictReader
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import streamlit as st

from src.vision.config import VisionPaths
from src.vision.data.annotations import merge_masks
from src.vision.data.datasets import load_annotations
from src.vision.data.dicom import index_dicoms, read_dicom, resize
from src.vision.pipelines.vision_demo import (
    apply_classifier_gate, load_classifier, load_segmenter, load_surface_regressor, overlay,
    predict_classification, predict_mask, predict_surface,
)
from src.vision.validation.segmentation import mask_surface_pct


st.set_page_config(page_title="PulmoGuard · Démo vision", layout="wide")
st.title("PulmoGuard · Démo vision")
st.caption("Projet académique · Classification, segmentation et estimation de surface")
paths = VisionPaths.from_env()
release_path = Path(__file__).with_name("demo_release.json")
release = json.loads(release_path.read_text(encoding="utf-8"))
classification = release["classification"]
segmentation = release["segmentation"]
regression = release["regression"]
classifiers = {entry["model"]: entry for entry in [*release["classification_alternatives"], classification]}
segmenters = {entry["model"]: entry for entry in [*release["segmentation_alternatives"], segmentation]}
regressors = {entry["model"]: entry for entry in [*release["regression_alternatives"], regression]}
get_classifier = st.cache_resource(load_classifier)
get_segmenter = st.cache_resource(load_segmenter)
get_regressor = st.cache_resource(load_surface_regressor)


@st.cache_data
def get_annotations(annotation_csv):
    return load_annotations(annotation_csv)


@st.cache_data
def get_dicoms(directory):
    return index_dicoms(directory)


@st.cache_data
def get_test_radiographs(csv_path, modified_ns):
    with csv_path.open(encoding="utf-8", newline="") as source:
        rows = list(DictReader(source))
    if not rows or any(
        not row.get("ImageId") or row.get("positive") not in {"True", "False"} for row in rows
    ):
        raise ValueError("Partition de test invalide.")
    return {
        f"Radio {index:04d} · {'positive' if row['positive'] == 'True' else 'négative'}":
        (row["ImageId"], row["positive"] == "True")
        for index, row in enumerate(rows, 1)
    }


mode = st.radio("Source", ["Cas de démonstration", "Jeu de test", "Importer un DICOM"], horizontal=True)
if mode in ("Cas de démonstration", "Jeu de test"):
    try:
        if mode == "Jeu de test":
            test_csv = paths.splits_dir / "test.csv"
            radiographs = get_test_radiographs(test_csv, test_csv.stat().st_mtime_ns)
            group = st.radio("Filtrer par annotation", ["Toutes", "Positives", "Négatives"], horizontal=True)
            choices = [
                name for name, (_, positive) in radiographs.items()
                if group == "Toutes" or positive == (group == "Positives")
            ]
            st.caption(f"{len(choices):,} radios disponibles dans cette sélection.".replace(",", " "))
            case = st.selectbox("Choisir une radio du test", options=choices)
            if case is None:
                st.stop()
            image_id, _ = radiographs[case]
        else:
            examples = release["examples"]
            case = st.selectbox("Choisir une situation", options=list(examples))
            image_id = examples[case]
        image, shape = read_dicom(get_dicoms(paths.dicom_dir)[image_id])
        truth = merge_masks(get_annotations(paths.annotations_csv)[image_id], shape)
    except (FileNotFoundError, ValueError, KeyError) as exc:
        st.error(f"Radios indisponibles. Vérifie VISION_DATASET_DIR et la partition locale. {exc}")
        if mode == "Jeu de test" and not (paths.splits_dir / "test.csv").is_file():
            st.code("python -m src.vision.pipelines.prepare_data --skip-regression-targets", language="bash")
        st.stop()
else:
    uploaded = st.file_uploader("Radiographie DICOM", type=["dcm"])
    if uploaded is None:
        st.stop()
    if uploaded.size > 15 * 1024 * 1024:
        st.error("Fichier limité à 15 Mio.")
        st.stop()
    try:
        with NamedTemporaryFile(suffix=".dcm") as temp:
            temp.write(uploaded.getvalue())
            temp.flush()
            image, shape = read_dicom(temp.name)
    except ValueError:
        st.error("Cette radiographie DICOM n’a pas pu être lue.")
        st.stop()
    truth = None

with st.sidebar:
    st.header("Comparer les modèles")
    classifier_names = st.multiselect("Versions de classification", list(classifiers), default=list(classifiers))
    segmenter_names = st.multiselect("Versions U-Net", list(segmenters), default=list(segmenters))
    regressor_names = st.multiselect("Versions de régression", list(regressors), default=list(regressors))
    common_settings = st.checkbox("Même seuil pour les U-Net", help="Seuil 0,50 sans filtre, sur la grille 384 × 384.")
    raw_masks = st.checkbox(
        "Masques bruts (sans filtre du classifieur)",
        help="Affiche le masque U-Net même lorsque le score du classifieur est sous le seuil du filtre.",
    )

chosen_classifiers = [classifiers[name] for name in classifier_names]
chosen_segmenters = [segmenters[name] for name in segmenter_names]
chosen_regressors = [regressors[name] for name in regressor_names]
gates = [entry["gate"] for entry in chosen_segmenters if entry.get("gate")]
checkpoints = list(dict.fromkeys(
    entry["checkpoint"] for entry in (*chosen_classifiers, *chosen_segmenters, *gates, *chosen_regressors)
))
missing = [name for name in checkpoints if not Path(name).is_file() or Path(name).stat().st_size < 1024]
if missing:
    st.error("Checkpoints indisponibles. Lance git lfs pull depuis la racine du projet.")
    st.code("\n".join(missing), language=None)
    st.stop()
grid = segmentation["grid_size"]
display = resize(image, grid)
target = resize(truth, grid, mask=True).astype(bool) if truth is not None else None
with st.spinner("Analyse de la radiographie…"):
    classification_results = [
        (entry["model"], entry["threshold"], predict_classification(image, get_classifier(entry["checkpoint"])))
        for entry in chosen_classifiers
    ]
    masks = []
    for entry in chosen_segmenters:
        threshold = 0.50 if common_settings else entry["threshold"]
        minimum = 0 if common_settings else entry["minimum_pixels"]
        model = get_segmenter(entry["checkpoint"])
        raw = predict_mask(display, model, threshold, minimum)
        gate = None if raw_masks else entry.get("gate")
        gate_score = predict_classification(image, get_classifier(gate["checkpoint"])) if gate else None
        shown, state = apply_classifier_gate(raw, gate_score, gate["threshold"] if gate else None)
        masks.append({"model": entry["model"], "raw": raw, "mask": shown, "state": state,
                      "threshold": threshold, "minimum": minimum, "gate": gate, "gate_score": gate_score})
    predicted_areas = [
        (entry["model"], predict_surface(image, get_regressor(entry["checkpoint"])))
        for entry in chosen_regressors
    ]
st.subheader("Classification")
if truth is not None:
    st.caption(f"Annotation de référence : {'positive' if truth.any() else 'négative'}.")
if classification_results:
    for col, (name, threshold, score) in zip(st.columns(len(classification_results)), classification_results):
        col.metric(f"Score {name}", f"{score:.3f}")
        decision = "Positif" if score >= threshold else "Négatif"
        col.caption(f"{decision} · seuil {threshold:.4f}")
else:
    st.info("Choisis une version de classification dans la barre latérale.")

st.subheader("Segmentation")
st.caption("Le masque prédit est en vert. Sa surface est calculée en comptant les pixels coloriés sur la radio.")
source, reference = st.columns(2)
source.image(display, caption="Radiographie", clamp=True, width=360)
if truth is None:
    reference.info("Aucune annotation RLE fournie pour cette radio importée.")
elif not truth.any():
    reference.info("Masque RLE vide : radio annotée négative, aucune zone à colorier.")
    reference.metric("Surface annotée RLE", "0,00 %")
else:
    reference.image(overlay(image, truth.astype(bool), color=(1, .55, .15)),
                    caption="Masque de référence RLE · zone annotée en orange", width=360)
    reference.metric("Surface annotée RLE", f"{100 * truth.mean():.2f} %")
if masks:
    for col, result in zip(st.columns(len(masks)), masks):
        name, mask, gate = result["model"], result["mask"], result["gate"]
        col.image(overlay(display, mask), caption=f"Masque prédit · U-Net {name}")
        col.metric(f"Surface du masque · U-Net {name}", f"{mask_surface_pct(mask, shape):.2f} %")
        filter_text = f"filtre {result['minimum']} px" if result["minimum"] else "sans filtre"
        col.caption(f"Seuil {result['threshold']:.2f} · {filter_text}")
        if result["state"] == "mask_empty":
            col.caption("Aucune zone détectée par la segmentation.")
        elif result["state"] == "mask_suppressed":
            col.warning(
                f"Zone proposée par l’U-Net masquée : score {gate['classifier']} "
                f"{result['gate_score']:.3f} < seuil du filtre {gate['threshold']:.4f}. "
                "Le classifieur juge cette radio très probablement négative. "
                "Cocher « Masques bruts » pour la voir."
            )
        elif gate:
            col.caption(f"Filtre {gate['classifier']} passé : score {result['gate_score']:.3f} "
                        f"≥ {gate['threshold']:.4f}.")
        if target is not None and target.any():
            dice = 2 * (target & mask).sum() / (target.sum() + mask.sum())
            col.caption(f"Dice sur cette radio : {dice:.3f}")

if predicted_areas:
    st.subheader("Régression de surface")
    st.caption("Chaque régresseur estime directement le pourcentage à partir de la radio.")
    for col, (name, area) in zip(st.columns(len(predicted_areas)), predicted_areas):
        col.metric(f"Surface estimée · régression {name}", f"{area:.2f} %")

with st.expander("Modèles et réglages de la démo"):
    st.write(
        f"Classification principale : {classification['model']}, seuil {classification['threshold']:.4f} "
        f"({classification.get('threshold_rule', 'fixé sur la validation')})."
    )
    gate = segmentation.get("gate")
    if gate:
        st.write(
            f"Segmentation principale : U-Net {segmentation['model']} filtré par {gate['classifier']}. "
            f"{gate['rule']} (seuil {gate['threshold']:.4f}). Ce seuil sert uniquement au filtre du masque : "
            "il est distinct du seuil de décision de la classification."
        )
    st.write(f"Régression principale : {regression['model']}.")
    st.write("Les seuils des versions précédentes ont été fixés sur la validation. V4 et V5 utilisent un objectif de rappel d’au moins 80 %. V1 à V3B utilisent un plafond de 162 fausses alertes.")
    st.write(f"Grille de comparaison des masques · {grid} × {grid}")
    st.code("\n".join(checkpoints), language=None)
