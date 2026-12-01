"""Run from the repository root with python -m streamlit run vision/streamlit_app.py."""

import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import streamlit as st

from src.vision.config import VisionPaths
from src.vision.data.annotations import merge_masks
from src.vision.data.datasets import load_annotations
from src.vision.data.dicom import index_dicoms, read_dicom, resize
from src.vision.pipelines.vision_demo import demo_examples, load_models, overlay, predict


st.set_page_config(page_title="PulmoGuard · Démo vision", layout="wide")
st.title("PulmoGuard · Démo vision")
st.caption("Projet académique · Exemples de validation")
paths = VisionPaths.from_env()
root = paths.artifacts_dir
release_path = Path(__file__).with_name("demo_release.json")
release = json.loads(release_path.read_text()) if release_path.exists() else {}
selection_path = root / "classification/v3_selection.json"
selection = (json.loads(selection_path.read_text()) if selection_path.exists() else
             release.get("classification", {"model": "V1", "checkpoint": "models/classification/resnet18_best.pt", "threshold": 0.46}))
segmentation_path = root / "segmentation/comparison.json"
segmentation = json.loads(segmentation_path.read_text())["winner"] if segmentation_path.exists() else release.get("segmentation")
segmenter = Path(f"models/segmentation/{segmentation}/unet_best.pt") if segmentation else None


@st.cache_resource
def get_models(classifier, unet):
    return load_models(classifier, unet)


@st.cache_data
def get_examples(paths, selection):
    return demo_examples(paths, selection)


@st.cache_data
def get_dicoms(directory):
    return index_dicoms(directory)


case = None
mode = st.radio("Source", ["Cas de démonstration", "Importer un DICOM"], horizontal=True)
if mode == "Cas de démonstration":
    try:
        examples = release.get("examples") or get_examples(paths, selection)
        case = st.selectbox("Choisir une situation", options=list(examples))
        image_id = examples[case]
        image, shape = read_dicom(get_dicoms(paths.dicom_dir)[image_id])
        truth = merge_masks(load_annotations(paths.annotations_csv)[image_id], shape)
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
            image, _ = read_dicom(temp.name)
    except ValueError:
        st.error("Cette radiographie DICOM n’a pas pu être lue.")
        st.stop()
    truth = None

if not Path(selection["checkpoint"]).is_file():
    st.error("Checkpoint de classification absent. Récupère les modèles Git LFS.")
    st.stop()
models = get_models(selection["checkpoint"], segmenter)
score, display, mask = predict(image, models)
decision = "Positif" if score >= selection["threshold"] else "Négatif"
columns = st.columns(3)
columns[0].metric(f"Score {selection['model']}", f"{score:.3f}")
columns[1].metric("Seuil de décision", f"{selection['threshold']:.3f}")
columns[2].metric("Prédiction du classifieur", decision)
columns = st.columns(3)
columns[0].image(image, caption="Radiographie", clamp=True)
if mask is not None:
    columns[1].image(overlay(display, mask), caption=f"Masque prédit · U-Net {segmentation.upper()}")
else:
    columns[1].info("Résultats U-Net en attente")
if truth is not None:
    columns[2].image(overlay(image, truth.astype(bool), color=(1, .55, .15)), caption="Masque de référence")
    if mask is not None and truth.any():
        target = resize(truth, len(mask), mask=True).astype(bool)
        denominator = target.sum() + mask.sum()
        st.metric("Dice sur cette radio", f"{2 * (target & mask).sum() / denominator:.3f}" if denominator else "—")

with st.expander("Modèles et réglages de la démo"):
    st.write(f"Classification · {selection['model']} · entrée {models[1]} × {models[1]}")
    st.code(selection["checkpoint"], language=None)
    if segmenter is not None:
        st.write(f"Segmentation · U-Net {segmentation.upper()} · entrée {models[3]} × {models[3]} · seuil masque 0,50")
        st.code(segmenter.as_posix(), language=None)
