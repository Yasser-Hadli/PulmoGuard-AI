"""Generate the French teaching report from saved vision results."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import textwrap
import yaml

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

from ..config import VisionPaths


def page(pdf, title, paragraphs=(), images=()):
    fig = plt.figure(figsize=(8.27, 11.69), facecolor="white")
    fig.text(.08, .95, "PULMOGUARD AI  /  EXPÉRIMENTATION VISION", fontsize=9, color="#336681")
    fig.text(.08, .906, title, fontsize=22, weight="bold", color="#153047")
    y = .858
    for paragraph in paragraphs:
        lines = textwrap.wrap(paragraph, width=85)
        fig.text(.08, y, "\n".join(lines), fontsize=10.8, va="top", linespacing=1.42, color="#182b39")
        y -= .020 * len(lines) + .020
    for index, (caption, path) in enumerate(images):
        if not path.is_file():
            continue
        panel = fig.add_axes((.10, .10 + (1 - index) * .34, .80, .31))
        panel.imshow(plt.imread(path))
        panel.set_title(caption, fontsize=10)
        panel.axis("off")
    fig.text(.08, .045, f"Projet académique — {pdf.get_pagecount() + 1}", fontsize=8, color="#336681")
    pdf.savefig(fig)
    plt.close(fig)


def classification_rows(root):
    for version in ("V1", "V2", "V3A", "V3B"):
        directory = root if version == "V1" else root / version.lower()
        report = directory / "threshold_analysis" / "selected_threshold.json"
        if report.exists():
            yield version, directory, json.loads(report.read_text())


def settings_paragraphs(name, config_path, keys):
    config = yaml.safe_load(config_path.read_text())
    return [
        f"{name} · {section} — " + ", ".join(f"{key}={value}" for key, value in config[section].items())
        for section in keys
    ]


def publication_status():
    result = subprocess.run(
        ["git", "log", "refs/remotes/origin/SAIF-RAG", "--format=%h%x09%s"],
        check=False, capture_output=True, text=True,
    )
    published = {title: sha for sha, title in
                 (line.split("\t", 1) for line in result.stdout.splitlines() if "\t" in line)}
    steps = (
        ("Notebooks de prétraitement", "ADD VISION PREPROCESSING NOTEBOOKS"),
        ("Préparation, audit et validation", "Preparation Audit Validation dataset"),
        ("V1 et analyse des seuils", "FEAT: add training progress and validation threshold analysis + baseline model"),
        ("Checkpoint de référence V1", "MODEL: add ResNet18 baseline checkpoint"),
        ("Classification V2, V3A et V3B avec leurs checkpoints et réglages", "V3b clahe classification"),
        ("U-Net V1 et V2 avec leurs checkpoints et réglages", "U-Net segmentation"),
        ("Interface Streamlit avec la sélection et les exemples", "Streamlit vision demo and evaluation report"),
    )
    return [
        f"{index}. {summary} — {published[title]} · {title}" if title in published
        else f"{index}. {summary} — publication en attente."
        for index, (summary, title) in enumerate(steps, 1)
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--draft", action="store_true")
    args = parser.parse_args()
    root = VisionPaths.from_env().artifacts_dir
    classification = root / "classification"
    segmentation = root / "segmentation"
    results = list(classification_rows(classification))
    comparison = classification / "v3_comparison.md"
    segment_results = segmentation / "comparison.json"
    if not args.draft and not (comparison.exists() and segment_results.exists() and len(results) == 4):
        parser.error("Les deux comparatifs doivent être terminés pour produire le rapport final.")
    output = root / ("PulmoGuard_avancement.pdf" if args.draft else "PulmoGuard_rapport_vision.pdf")
    with PdfPages(output) as pdf:
        page(pdf, "Détection et segmentation", [
            "Rapport d’avancement. Résultats disponibles au moment de la génération." if args.draft else
            "Rapport des expérimentations de classification et de segmentation du pneumothorax.",
            "La classification estime la présence d’une anomalie sur la radio. La segmentation prédit une zone pour chaque pixel. Les deux tâches utilisent les mêmes radiographies, avec une cible différente.",
            "Le corpus est le jeu SIIM–ACR. Les fichiers DICOM regroupent les pixels et des métadonnées telles que les dimensions et l’interprétation des niveaux de gris. Le CSV associe les identifiants des images aux annotations.",
            "RLE (Run-Length Encoding) encode les séries de pixels positifs. Une annotation -1 indique une radio négative. Les zones d’une même radio sont fusionnées en un masque binaire. Une radio est positive pour la classification si elle contient une annotation de zone.",
            "Découpage stratifié par étiquette avec la seed 42. Train 7 472 radios dont 1 665 positives. Validation 1 601 dont 357 positives. Test 1 602 dont 357 positives. La proportion de positifs est d’environ 22,3 % dans chaque jeu.",
        ])
        page(pdf, "Prétraitement de chaque radio", [
            "1. Lire les pixels et vérifier la cohérence entre la matrice et les dimensions déclarées. Appliquer les transformations de modalité et de visualisation disponibles dans le DICOM.",
            "2. Normaliser les intensités par la formule (pixel − min) / (max − min). Une image constante devient une matrice de zéros. Les images MONOCHROME1 non constantes sont inversées pour harmoniser les niveaux de gris.",
            "3. Redimensionner la radio par interpolation bilinéaire avec conservation du rapport largeur/hauteur et remplissage centré si nécessaire. Le masque est redimensionné au plus proche voisin pour conserver les valeurs binaires.",
            "4. Appliquer l’augmentation au chargement des images d’entraînement. La V1 utilise un léger gain d’intensité et un décalage. La V2 ajoute entre autres rotation, translation, zoom et variation de contraste. En V3B, CLAHE agit sur 30 % des images des deux classes. Il ajuste le contraste par zones, avec une grille 8 × 8 et une limite de contraste de 2.",
            "La perte binaire pondère les positifs par le ratio 5 807 / 1 665 ≈ 3,49. Cela augmente la contribution des radios positives à la perte d’entraînement.",
        ])
        page(pdf, "Lire les métriques", [
            "TP : cas positif correctement détecté. FN : cas positif raté. TN : cas négatif correctement écarté. FP : fausse alerte.",
            "Recall (sensibilité) = TP / (TP + FN). En V1, 286 détections sur 357 positives correspondent à 80,11 %. La précision = TP / (TP + FP), soit 63,84 % pour 286 vraies détections et 162 fausses alertes.",
            "Spécificité = TN / (TN + FP). Accuracy = (TP + TN) / nombre d’images. F1 = 2 × précision × recall / (précision + recall). Le F1 combine la précision et le recall.",
            "La courbe ROC confronte le recall au taux de fausses alertes pour plusieurs seuils. Le ROC-AUC résume le classement global des scores. L’average precision résume la courbe précision–recall.",
            "La val loss mesure la perte binaire pondérée sur la validation. Une baisse de la train loss accompagnée d’une hausse de la val loss suggère un surapprentissage. Des modèles avec un ROC-AUC similaire peuvent donner des scores d’intensité différente et nécessiter des seuils différents.",
            "Critère principal de comparaison des versions : détecter le plus de positifs sur la validation pour un maximum de 162 fausses alertes.",
        ])
        rationale = {
            "V1": "ResNet18 préentraîné à un canal, 256 pixels, dropout 0,2, AdamW avec LR 0,0001. La perte d’entraînement descend fortement alors que la perte de validation monte. Cela suggère une adaptation excessive aux images du train.",
            "V2": "Même architecture. Augmentations renforcées, dropout 0,4, weight decay 0,001, backbone gelé trois époques puis dégel à 0,00003. Les changements simultanés empêchent d’attribuer la baisse de val loss à un seul facteur.",
            "V3A": "Recette V1 à 384 pixels. Les petites surfaces étaient plus souvent ratées en V1. Une résolution supérieure préserve davantage de détails. Le gain se mesure sur les mêmes radios.",
            "V3B": "Recette V3A avec CLAHE. Comparer à V3A isole l’ajout de cette augmentation. Elle peut renforcer le signal et les marqueurs présents sur l’image.",
        }
        for version, directory, record in results:
            analysis = directory / "threshold_analysis"
            page(pdf, f"Classification {version}", [
                rationale[version],
                f"Checkpoint époque {record['checkpoint_epoch']}. ROC-AUC {record['roc_auc']:.4f}. Average precision {record['average_precision']:.4f}. F1 maximal sur la grille {record['selected']['f1']:.4f}.",
            ], [("Courbes d’entraînement", directory / "training_curves.png"),
                ("Matrice de confusion au seuil F1", analysis / "confusion_matrix.png")])
            page(pdf, f"Courbes de validation {version}", images=[
                ("Courbe ROC", analysis / "roc_curve.png"),
                ("Courbe précision–recall", analysis / "precision_recall_curve.png"),
            ])
        for version in ("V1", "V2", "V3A", "V3B"):
            suffix = "" if version == "V1" else f"_{version.lower()}"
            config_path = Path("configs") / f"classification{suffix}.yaml"
            page(pdf, f"Réglages du classifieur {version}", [
                *settings_paragraphs(version, config_path, ("model", "data", "training", "outputs")),
                "Seed 42. La validation sert à retenir le checkpoint selon le ROC-AUC. "
                "Le seuil opérationnel est choisi ensuite à partir des scores de validation.",
            ])
        if comparison.exists():
            lines = comparison.read_text().splitlines()
            start = next(i for i, line in enumerate(lines) if line.startswith("## Au maximum"))
            rows = [line for line in lines[start:] if line.startswith("| V")][:4]
            page(pdf, "Comparatif de classification", [
                "Résultats de validation avec au maximum 162 fausses alertes, calculés parmi les scores observés.",
                *[f"{v[0]} : seuil {v[1]}, {v[2]} détections, {v[3]} ratés, {v[4]} fausses alertes, recall {v[5]}, petits masques détectés {v[6]}."
                  for v in ([part.strip() for part in row.strip("|").split("|")] for row in rows)],
                *[line.replace("**", "") for line in lines if "arrive en tête" in line],
            ])
        test_path = classification / "selected_test_metrics.json"
        if test_path.exists():
            test = json.loads(test_path.read_text())
            page(pdf, "Évaluation finale sur le test", [
                f"Le classifieur et le seuil {test['threshold']:.8g} ont été choisis sur la validation avant le calcul des résultats sur le test.",
                f"ROC-AUC {test['roc_auc']:.4f}, recall {test['recall']:.2%}, précision {test['precision']:.2%}, spécificité {test['specificity']:.2%} et F1 {test['f1']:.4f}.",
                f"Vrais positifs {test['true_positive']}, faux négatifs {test['false_negative']}, vrais négatifs {test['true_negative']} et faux positifs {test['false_positive']}.",
            ])
        page(pdf, "Segmentation U-Net", [
            "La U-Net réduit progressivement la résolution pour extraire des caractéristiques, puis remonte vers la résolution d’entrée. Les connexions entre encodeur et décodeur réintroduisent des détails spatiaux.",
            "U-Net V1 utilise une entrée de 256 × 256. U-Net V2 passe à 384 × 384. Les deux utilisent une perte combinant entropie croisée binaire et Dice, et la sélection du checkpoint repose sur le Dice moyen des radios positives.",
            "Dice = 2 × intersection / (surface prédite + surface réelle). IoU = intersection / union. Les mesures sont calculées sur une grille de 384 × 384. Le tiers des masques les plus petits est suivi séparément. Pour les images négatives, on compte les masques prédits non vides.",
            "Référence : Ronneberger, Fischer et Brox, U-Net, MICCAI 2015. doi.org/10.48550/arXiv.1505.04597",
        ])
        page(pdf, "Réglages des deux U-Net", [
            f"{version.upper()} — " + ", ".join(
                f"{key}={value}" for key, value in
                yaml.safe_load(Path(f"configs/segmentation_{version}.yaml").read_text()).items()
            ) + f". Checkpoint : models/segmentation/{version}/unet_best.pt"
            for version in ("v1", "v2")
        ])
        if segment_results.exists():
            result = json.loads(segment_results.read_text())
            for version in ("v1", "v2"):
                entry = result[version]
                page(pdf, f"Résultats U-Net {version.upper()}", [
                    f"Époque {entry['epoch']}. Dice positif {entry['dice_positive']:.4f}, IoU {entry['iou_positive']:.4f}, Dice petits masques {entry['dice_small']:.4f}.",
                    f"{entry['missed_positive_masks']} positifs avec masque vide et {entry['false_positive_masks']} négatifs avec masque prédit. Le meilleur Dice moyen en validation est celui de U-Net {result['winner'].upper()}.",
                ], [("Courbes de la segmentation", segmentation / version / "training_curves.png")])
        demo = root / "demo" / "overlay_examples.png"
        if demo.exists():
            page(pdf, "Exemples de segmentation", [
                "Pour chaque exemple, comparer le masque prédit par la U-Net au masque RLE de référence. Les images viennent de la validation et servent à illustrer le comportement du pipeline.",
            ], [("Superpositions sur les radios", demo)])
        page(pdf, "Historique des publications", publication_status())
    print(output)


if __name__ == "__main__":
    main()
