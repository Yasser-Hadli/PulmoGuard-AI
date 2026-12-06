"""Run from the repository root with python -m streamlit run vision/streamlit_app.py."""

import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import streamlit as st

from src.vision.config import VisionPaths
from src.vision.data.annotations import merge_masks
from src.vision.data.datasets import load_annotations
from src.vision.data.dicom import index_dicoms, read_dicom, resize
from src.vision.pipelines.vision_demo import (
    load_models, load_surface_regressor, overlay, predict, predict_surface,
)
from src.vision.validation.segmentation import mask_surface_pct


st.set_page_config(page_title="PulmoGuard · Démo vision", layout="wide")
st.title("PulmoGuard · Démo vision")
st.caption("Projet académique · Exemples de validation")
paths = VisionPaths.from_env()
release_path = Path(__file__).with_name("demo_release.json")
release = json.loads(release_path.read_text())
classification = release["classification"]
segmentation = release["segmentation"]
regression = release["regression"]


@st.cache_resource
def get_models(classifier, unet, regressor):
    return load_models(classifier, unet), load_surface_regressor(regressor)


@st.cache_data
def get_annotations(annotation_csv):
    return load_annotations(annotation_csv)


@st.cache_data
def get_dicoms(directory):
    return index_dicoms(directory)


mode = st.radio("Source", ["Cas de démonstration", "Importer un DICOM"], horizontal=True)
if mode == "Cas de démonstration":
    try:
        examples = release["examples"]
        case = st.selectbox("Choisir une situation", options=list(examples))
        image_id = examples[case]
        image, shape = read_dicom(get_dicoms(paths.dicom_dir)[image_id])
        truth = merge_masks(get_annotations(paths.annotations_csv)[image_id], shape)
    except (FileNotFoundError, ValueError, KeyError) as exc:
        st.error(f"Exemples indisponibles. Vérifie VISION_DATASET_DIR et les rapports locaux. {exc}")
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

checkpoints = [entry["checkpoint"] for entry in (classification, segmentation, regression)]
missing = [name for name in checkpoints if not Path(name).is_file() or Path(name).stat().st_size < 1024]
if missing:
    st.error("Checkpoints indisponibles. Lance git lfs pull depuis la racine du projet.")
    st.code("\n".join(missing), language=None)
    st.stop()
with st.spinner("Analyse de la radiographie…"):
    models, regressor = get_models(*checkpoints)
    score, display, mask = predict(
        image, models, grid_size=segmentation["grid_size"],
        threshold=segmentation["threshold"], minimum_pixels=segmentation["minimum_pixels"],
    )
    direct_pct = predict_surface(image, regressor)

decision = "Positif" if score >= classification["threshold"] else "Négatif"
columns = st.columns(4)
columns[0].metric(f"Score {classification['model']}", f"{score:.3f}")
columns[1].metric("Prédiction du classifieur", decision)
columns[2].metric(f"Surface estimée · régression {regression['model']}", f"{direct_pct:.2f} %")
columns[3].metric("Surface du masque prédit", f"{mask_surface_pct(mask, shape):.2f} %")
st.caption("Le régresseur estime directement la surface. La surface du masque est calculée à partir des pixels coloriés. Les pourcentages se rapportent à la radio.")
columns = st.columns(3)
columns[0].image(display, caption="Radiographie", clamp=True)
columns[1].image(overlay(display, mask), caption=f"Masque prédit · U-Net {segmentation['model']}")
if truth is not None:
    target = resize(truth, mask.shape, mask=True).astype(bool)
    columns[2].image(overlay(display, target, color=(1, .55, .15)), caption="Masque de référence RLE")
    reference, overlap = st.columns(2)
    reference.metric("Surface annotée RLE", f"{100 * truth.mean():.2f} %")
    if truth.any():
        denominator = target.sum() + mask.sum()
        overlap.metric("Dice sur cette radio", f"{2 * (target & mask).sum() / denominator:.3f}" if denominator else "—")

with st.expander("Modèles et réglages de la démo"):
    st.write(f"Classification · {classification['model']} · entrée {models[1]} × {models[1]} · "
             f"seuil {classification['threshold']:.4f}")
    st.code(classification["checkpoint"], language=None)
    st.write(f"Segmentation · U-Net {segmentation['model']} · entrée {models[3]} × {models[3]} · "
             f"grille {segmentation['grid_size']} × {segmentation['grid_size']} · "
             f"seuil {segmentation['threshold']:.2f} · minimum {segmentation['minimum_pixels']} pixels")
    st.code(segmentation["checkpoint"], language=None)
    st.write(f"Régression · {regression['model']} · entrée {regressor[1]} × {regressor[1]}")
    st.code(regression["checkpoint"], language=None)
