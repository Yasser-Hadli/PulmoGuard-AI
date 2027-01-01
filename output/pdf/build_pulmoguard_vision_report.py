"""Build the detailed PulmoGuard report from the frozen experiment artifacts."""
from csv import DictReader
import json
from pathlib import Path
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    Image, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle,
)


ROOT = Path(__file__).resolve().parents[2]
VISION = ROOT / "artifacts/vision"
OUTPUT = Path(__file__).with_name("PulmoGuard_Rapport_vision_detaille.pdf")
CLASS = VISION / "classification"
SEG = VISION / "segmentation"
REG = VISION / "regression"
NAVY = colors.HexColor("#142D41")
TEAL = colors.HexColor("#087969")
MUTED = colors.HexColor("#42566A")
PALE = colors.HexColor("#EAF4F1")
WIDTH = A4[0] - 88

for name, filename in (("Text", "Arial.ttf"), ("Strong", "Arial Bold.ttf")):
    pdfmetrics.registerFont(TTFont(name, f"/System/Library/Fonts/Supplemental/{filename}"))
pdfmetrics.registerFontFamily("Text", normal="Text", bold="Strong", italic="Text", boldItalic="Strong")
STYLES = {
    "title": ParagraphStyle("title", fontName="Strong", fontSize=27, leading=31, textColor=NAVY, spaceAfter=13),
    "h": ParagraphStyle("h", fontName="Strong", fontSize=13.5, leading=17, textColor=NAVY, spaceBefore=11, spaceAfter=5),
    "p": ParagraphStyle("p", fontName="Text", fontSize=10.5, leading=15.1, textColor=NAVY, spaceAfter=7),
    "small": ParagraphStyle("small", fontName="Text", fontSize=8.5, leading=11.7, textColor=MUTED, spaceAfter=4),
    "tag": ParagraphStyle("tag", fontName="Strong", fontSize=9, leading=13, textColor=TEAL, spaceAfter=9),
    "cell": ParagraphStyle("cell", fontName="Text", fontSize=9, leading=12.3, textColor=NAVY),
    "white": ParagraphStyle("white", fontName="Strong", fontSize=9, leading=12.3, textColor=colors.white),
}
story = []
sections = []


def read(path):
    return json.loads(path.read_text())


def fmt(value, digits=3):
    return f"{value:.{digits}f}".replace(".", ",")


def text(value, style="p"):
    story.append(Paragraph(value, STYLES[style]))


def block(title, *paragraphs):
    text(title, "h")
    for paragraph in paragraphs:
        text(paragraph)


def chapter(tag, title, intro=None):
    if story:
        story.append(PageBreak())
    link = f"section-{len(sections)+1}"
    sections.append((link, title))
    text(f'<a name="{link}"/>{tag}', "tag")
    text(title, "title")
    if intro:
        text(intro)


def table(header, rows, widths=None):
    widths = [WIDTH / len(header)] * len(header) if widths is None else [WIDTH * w for w in widths]
    cells = [header, *rows]
    content = [[Paragraph(escape(str(value)), STYLES["white" if idx == 0 else "cell"]) for value in row]
               for idx, row in enumerate(cells)]
    grid = Table(content, colWidths=widths, repeatRows=1, hAlign="LEFT")
    grid.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), NAVY),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), (colors.white, PALE)),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
    ]))
    story.extend([grid, Spacer(1, 9)])


def figures(*items, max_height=225):
    columns = []
    width = WIDTH / len(items) - 12
    for path, caption in items:
        image_width, image_height = ImageReader(str(path)).getSize()
        scale = min(width / image_width, max_height / image_height)
        columns.append([Image(str(path), image_width * scale, image_height * scale),
                        Spacer(1, 4), Paragraph(caption, STYLES["small"])])
    pair = Table([columns], colWidths=[WIDTH / len(items)] * len(items), hAlign="LEFT")
    pair.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP")]))
    story.append(KeepTogether([pair, Spacer(1, 7)]))


def csv_read(path):
    with path.open() as source:
        return list(DictReader(source))


chapter("PULMOGUARD AI  /  RAPPORT TECHNIQUE", "Du DICOM à l’estimation de surface",
        "Rapport complet des expériences vision · classification, segmentation et régression · 6 décembre 2026")
table(("Tâche", "Checkpoint retenu", "Résultat sur le test interne"), [
    ("Détection", "ResNet18 V3B · époque 8", "ROC-AUC 0,901 · sensibilité 73,4 %"),
    ("Localisation", "U-Net V4 · époque 3", "Dice positif 0,361 · petits masques 0,227"),
    ("Estimation de surface", "Régresseur V2 · époque 3", "MAE positives 0,857 point de pourcentage"),
], (.23, .35, .42))
block("Comment utiliser ce rapport",
      "Chaque chapitre part d’une question, décrit le code et la fonction de perte, puis relie les métriques à une décision. Les scores de validation servent au choix des réglages. Les résultats de test sont rapportés séparément avec les réglages retenus.",
      "Le périmètre couvre les dix expériences vision. La démo Streamlit et la suite agentique sont résumées à la fin. Les scores restent ceux d’un prototype évalué sur un découpage interne du corpus.")
for label, destination in [
    ("01–03 · Données, préparation et protocole", "section-2"),
    ("04–10 · Classification ResNet18 et CLAHE", "section-5"),
    ("11–17 · Segmentation, Dice, Tversky et U-Net V4", "section-12"),
    ("18–21 · Cibles de surface, Huber et régression", "section-19"),
    ("22 · Démo, reproductibilité et sources", "section-23"),
    ("Annexes · Avant/après CLAHE et exemples U-Net V4", "section-24"),
]:
    text(f'<link href="#{destination}" color="#087969">{label}</link>')

chapter("01  /  DONNÉES", "Corpus, audit et partitions")
audit = read(VISION / "audit/dataset_audit.json")
table(("Contrôle", "Valeur", "Conséquence"), [
    ("DICOM inspectés", audit["scope"]["dicom_files_inspected"], "Pixels décodés pour tous les fichiers audités."),
    ("Lignes d’annotation", audit["scope"]["annotation_rows"], "Une radio peut avoir plusieurs lignes RLE."),
    ("Radios annotées", audit["scope"]["annotated_images"], "Population retenue pour apprendre et évaluer."),
    ("Radios sans annotation", audit["anomaly_counts"]["dicom_without_annotation"], "Exclues des partitions supervisées."),
    ("Radios à plusieurs annotations positives", audit["classes"]["multiple_positive_annotations"], "Les régions sont fusionnées par union."),
    ("Géométrie auditée", "1024 × 1024", "Images MONOCHROME2 dans ce corpus."),
], (.32, .19, .49))
block("Identité de l’image et stratification",
      "Le rapprochement entre le CSV et les DICOM se fait par ImageId. Les lignes multiples sont regroupées avant le découpage. Une radio est positive si elle possède au moins une annotation positive. Le contrôle des partitions rejette les ImageId dupliqués entre les jeux.",
      "Le découpage approximatif 70/15/15 est stratifié par classe avec la seed 42. La stratification préserve la proportion de positifs. Le code groupe par image. Une séparation par patient ou par centre reste à vérifier avant d’interpréter la généralisation.")
table(("Partition", "Radios", "Positives", "Négatives"), [
    ("Train", 7472, 1665, 5807), ("Validation", 1601, 357, 1244), ("Test interne", 1602, 357, 1245),
])
text("Sources projet · audit/dataset_audit.json, data/splits.py, validation/splits.py.", "small")

chapter("02  /  PRÉTRAITEMENT", "Lire une radio et construire sa cible")
table(("Étape", "Ce que fait le code", "Pourquoi"), [
    ("1. Lecture DICOM", "Décode la matrice et vérifie Rows, Columns et le type monochrome.", "Le fichier contient les pixels et les métadonnées de lecture."),
    ("2. Intensité", "Applique les transformations de modalité et de visualisation disponibles, puis ramène les valeurs entre 0 et 1.", "Présente des valeurs cohérentes au réseau."),
    ("3. Polarité", "Inverse MONOCHROME1 si nécessaire. Les fichiers audités sont MONOCHROME2.", "Conserve une convention de contraste commune."),
    ("4. RLE", "Décode les paires décalage/longueur et fusionne les masques. Une annotation −1 donne un masque vide.", "Le modèle a besoin d’une cible binaire alignée avec la radio."),
    ("5. Redimensionnement", "Interpolation bilinéaire pour la radio et plus proche voisin pour le masque. Le rapport largeur/hauteur est conservé, avec remplissage centré si besoin.", "L’image est remise à la taille du modèle et le masque reste binaire."),
], (.21, .45, .34))
figures((VISION / "preprocessing_samples/positive.png", "Exemple produit par la vérification du prétraitement sur une radio positive."), max_height=190)
text("Sources projet · src/vision/data/dicom.py, annotations.py et datasets.py.", "small")

chapter("03  /  APPRENTISSAGE", "Du lot d’images au checkpoint")
block("Une époque, étape par étape",
      "1. Le DataLoader charge un lot et applique l’augmentation prévue au train. 2. Le réseau calcule ses sorties. 3. La fonction de perte compare la sortie à la cible. 4. La rétropropagation calcule les gradients. 5. AdamW met à jour les paramètres entraînables.",
      "Une époque est un passage sur le jeu d’entraînement. À sa fin, le réseau passe en mode évaluation et produit ses métriques de validation. Le checkpoint retenu enregistre les poids correspondant à la meilleure métrique surveillée, même si l’entraînement continue ensuite.")
table(("Terme", "Action concrète"), [
    ("Learning rate", "Contrôle la taille des mises à jour. Un taux réduit est utilisé pour affiner des poids déjà appris."),
    ("AdamW / weight decay", "Adam adapte les pas selon les gradients. AdamW sépare la décroissance des poids de cette adaptation."),
    ("Dropout", "Met aléatoirement à zéro une partie des caractéristiques de la tête pendant le train. Désactivé à l’évaluation."),
    ("BatchNorm", "Normalise les activations par canal. En mode évaluation, elle utilise les statistiques déjà enregistrées."),
    ("Gel d’un bloc", "Ses poids ne reçoivent pas de gradient. Le code fige aussi les statistiques BatchNorm du backbone gelé."),
    ("Scheduler", "Modifie le learning rate au fil des époques selon une règle."),
    ("Early stopping", "Arrête le calcul après un nombre défini d’époques sans record. Ce compteur peut surveiller une autre métrique que le scheduler."),
], (.26, .74))
text("En classification, l’option AMP est activée dans le YAML. Le moteur l’applique sur CUDA ; les exécutions MPS ne prennent pas ce chemin.", "small")

chapter("04  /  CLASSIFICATION", "ResNet18, bloc par bloc")
text("Le classifieur part de poids ImageNet. Le premier noyau RGB est moyenné sur ses trois canaux pour recevoir une radio à un canal. Les couches résiduelles réutilisent l’entrée du bloc, selon l’idée y = ReLU(F(x) + raccourci(x)). Un raccourci avec projection adapte la taille lorsque nécessaire. [1]")
table(("Bloc", "Sortie pour une entrée 256 / 384", "Rôle"), [
    ("Entrée", "1 × 256² / 1 × 384²", "Radio en niveaux de gris normalisée."),
    ("Conv 7 × 7, stride 2 + BatchNorm + ReLU", "64 × 128² / 64 × 192²", "Apprend des réponses locales ; ReLU introduit une non-linéarité."),
    ("Max pooling 3 × 3, stride 2", "64 × 64² / 64 × 96²", "Réduit la grille spatiale."),
    ("layer1 · 2 BasicBlocks", "64 × 64² / 64 × 96²", "Conserve la grille et combine des motifs locaux."),
    ("layer2 · 2 BasicBlocks", "128 × 32² / 128 × 48²", "Augmente les canaux et réduit la grille."),
    ("layer3 · 2 BasicBlocks", "256 × 16² / 256 × 24²", "Agrandit le contexte représenté."),
    ("layer4 · 2 BasicBlocks", "512 × 8² / 512 × 12²", "Dernières caractéristiques spatiales."),
    ("Moyenne globale", "512 valeurs", "Résume chaque carte de caractéristiques."),
    ("Dropout + Linear 512 → 1", "1 logit", "Produit un score brut pour toute la radio."),
    ("Sigmoïde en évaluation", "1 score entre 0 et 1", "Permet d’appliquer le seuil de décision."),
], (.38, .27, .35))
text("Chaque BasicBlock contient deux convolutions 3 × 3 et des BatchNorm. Le trajet résiduel additionne l’entrée transformée avant la dernière ReLU.", "small")

chapter("05  /  CLASSIFICATION", "Perte, seuils et métriques")
block("BCEWithLogitsLoss pondérée",
      "La BCE compare y (0 ou 1) au score p = sigmoïde(logit). Par radio, la formule est −[w × y × log(p) + (1 − y) × log(1 − p)]. La version WithLogits calcule la combinaison de manière stable directement à partir du logit.",
      "Le poids w est 5 807 / 1 665 ≈ 3,49. Il augmente la contribution des positifs, moins nombreux. Cette pondération aide à éviter qu’une erreur sur la classe minoritaire pèse trop peu. Le score sigmoid est utilisé pour classer les radios ; sa calibration probabiliste n’a pas été établie.")
table(("Mesure", "Lecture"), [
    ("TP, FP, TN, FN", "Vrais positifs, faux positifs, vrais négatifs, faux négatifs."),
    ("Recall / sensibilité", "TP / (TP + FN). Part des cas annotés détectés."),
    ("Précision", "TP / (TP + FP). Part des alertes qui sont correctes."),
    ("Spécificité", "TN / (TN + FP). Part des négatifs correctement écartés."),
    ("Accuracy et F1", "Accuracy = (TP + TN) / total. F1 = 2 × précision × recall / (précision + recall)."),
    ("ROC-AUC", "Aire sous la courbe recall contre taux de faux positifs. Résume le classement sur plusieurs seuils."),
    ("Average precision (AP)", "Synthèse précision-rappel. La prévalence de validation, 22,3 %, fournit un repère."),
], (.30, .70))
text("Les bilans distinguent le seuil qui maximise le F1, les comparaisons à recall comparable et la règle finale à budget de fausses alertes.", "small")

class_specs = [
    ("V1", "", "Une référence simple",
     "ResNet18 à 256 × 256, entraîné entièrement dès le départ. Dropout 0,2, AdamW à 0,0001 et weight decay 0,0001. Batch 16, 20 époques maximum, patience 5 sur le ROC-AUC.",
     "Une petite variation d’intensité est appliquée pendant le train. Gain uniforme entre 0,95 et 1,05, puis décalage entre −0,02 et +0,02, avec valeurs ramenées dans [0, 1].",
     "La loss du train chute alors que celle de validation monte. Ce décalage suggère du surapprentissage. La meilleure capacité de classement apparaît à l’époque 11."),
    ("V2", "v2", "Régularisation renforcée",
     "Même entrée 256 × 256, dropout 0,4 et weight decay 0,001. Tête seule pendant 3 époques à 0,0001, puis réseau complet à 0,00003. Batch 16, maximum 30 époques, patience 6 sur le ROC-AUC.",
     "Luminosité et contraste ±10 %, rotation ±5°, translation jusqu’à 3 %, échelle 0,95 à 1,05. ReduceLROnPlateau surveille la loss de validation. Facteur 0,5, patience 2, minimum 0,000001. Deux checkpoints, ROC-AUC et loss, convergent à l’époque 6.",
     "La loss de validation baisse face à V1, avec un ROC-AUC proche. À 80,11 % de recall, V2 produit 182 faux positifs contre 162 pour V1 avec des seuils exacts. Plusieurs paramètres changent ensemble, donc on ne peut pas isoler la cause."),
    ("V3A", "v3a", "Effet de la résolution",
     "Recette V1 portée à 384 × 384. Même réseau, mêmes réglages d’optimisation et même augmentation légère. La radio est reconstruite depuis le DICOM pour cette résolution.",
     "L’audit des erreurs V1 au seuil 0,46 trouvait 31 cas ratés parmi les 119 plus petites zones annotées, contre 13 dans le tiers des plus grandes. On teste si davantage de pixels préservent des indices utiles.",
     "Au même plafond de fausses alertes, V3A détecte 288 cas contre 286 pour V1. Le gain observé est modeste. Le meilleur checkpoint est à l’époque 6."),
    ("V3B", "v3b", "Effet du contraste local",
     "Recette V3A avec CLAHE sur 30 % des radios du train, quelle que soit la classe. Grille 8 × 8, clip limit 2. Le code convertit l’image à 8 bits pour CLAHE, puis la remet entre 0 et 1 avant la variation d’intensité habituelle.",
     "CLAHE redistribue les intensités par régions, limite l’amplification du contraste et raccorde les tuiles. Cette augmentation conserve la géométrie. La validation et le test utilisent le prétraitement déterministe.",
     "Au même plafond, V3B détecte 300 cas avec 156 fausses alertes. Elle est retenue pour cet objectif. V3A conserve une AP plus haute, ce qui rappelle que le choix dépend du critère."),
]
class_records = {}
for index, (name, directory, title, config, augmentation, interpretation) in enumerate(class_specs, 6):
    base = CLASS / directory
    curves = base / "threshold_analysis"
    record = read(curves / "selected_threshold.json")
    history = read(base / "history.json")
    epoch = record["checkpoint_epoch"]
    loss = next(row["validation"]["loss"] for row in history if row["epoch"] == epoch)
    class_records[name] = (record, loss)
    chapter(f"{index:02d}  /  CLASSIFICATION", f"{name} · {title}")
    block("Configuration", config, augmentation)
    block("Résultat et décision",
          f"Époque retenue {epoch} sur {len(history)} exécutées. ROC-AUC {fmt(record['roc_auc'],4)}, "
          f"AP {fmt(record['average_precision'],4)}, loss validation {fmt(loss,4)} et meilleur F1 exploré "
          f"{fmt(record['selected']['f1'],4)}.", interpretation)
    figures((base / "training_curves.png", "Courbes d’entraînement. L’époque retenue suit le ROC-AUC."),
            (curves / "confusion_matrix.png", "Matrice sur la validation au seuil qui optimise le F1. Ce seuil peut différer du seuil final."),
            max_height=155)
    figures((curves / "roc_curve.png", "ROC. Sensibilité et taux de faux positifs."),
            (curves / "precision_recall_curve.png", "Précision–rappel. Le point orange indique le seuil de cette analyse."),
            max_height=140)

chapter("10  /  CLASSIFICATION", "Choix de V3B et test final")
rows = []
for name, key in (("V1", ""), ("V2", "v2"), ("V3A", "v3a"), ("V3B", "v3b")):
    record, loss = class_records[name]
    values = { "V1": (286,162), "V2": (277,160), "V3A": (288,161), "V3B": (300,156) }[name]
    rows.append((name, fmt(record["roc_auc"],4), fmt(record["average_precision"],4),
                 fmt(loss,4), *values))
table(("Modèle", "ROC-AUC", "AP", "Val loss", "TP", "FP"), rows)
block("Règle fixée sur la validation",
      "On retient le modèle qui détecte le plus de positifs avec au maximum 162 fausses alertes, la référence V1. Les TP/FP ci-dessus sont mesurés à ce budget. V3B atteint un recall de 84,03 % et le seuil retenu est 0,629054.",
      "La comparaison à recall égal répond à une autre question. À 80,11 % de recall, les nombres de faux positifs sont 162, 182, 157 et 134 pour V1, V2, V3A et V3B.")
test = read(CLASS / "selected_test_metrics.json")
table(("Mesure au seuil retenu", "Résultat sur le test", "Sens concret"), [
    ("ROC-AUC", fmt(test["roc_auc"]), "Qualité du classement, avant le choix d’un seuil."),
    ("Recall", f"{fmt(100*test['recall'],1)} %", f"{test['true_positive']} positifs retrouvés et {test['false_negative']} ratés."),
    ("Précision / spécificité", f"{fmt(100*test['precision'],1)} % / {fmt(100*test['specificity'],1)} %",
     f"{test['false_positive']} fausses alertes et {test['true_negative']} vrais négatifs."),
    ("Accuracy / F1", f"{fmt(test['accuracy'])} / {fmt(test['f1'])}", "Exactitude globale et compromis entre précision et recall."),
], (.33, .25, .42))
text("La sensibilité passe de 84,0 % en validation à 73,4 % sur le test au même seuil. Les performances observées en validation et sur le test doivent donc rester distinctes.")

chapter("11  /  SEGMENTATION", "La U-Net légère de V1, V2 et V3")
text("Le réseau renvoie un logit par pixel. L’encodeur réduit la résolution pour capter le contexte ; le décodeur la restaure. Les connexions directes transmettent au décodeur les détails de l’encodeur à la même échelle. [2]")
table(("Couche ou bloc", "Taille pour une entrée 256²", "Rôle dans notre modèle"), [
    ("Entrée", "1 × 256 × 256", "Radio normalisée."),
    ("Bloc encodeur 1", "16 × 256 × 256", "Extrait des motifs locaux. Conserve une copie pour le dernier étage du décodeur."),
    ("Max pool 2 × 2 → bloc 2", "32 × 128 × 128", "Résume l’information et élargit le contexte."),
    ("Max pool → bloc 3", "64 × 64 × 64", "Apprend des motifs plus abstraits."),
    ("Max pool → bloc profond", "128 × 32 × 32", "Représentation la plus compacte."),
    ("Conv transposée + concaténation + bloc", "64 × 64 × 64", "Double la taille et récupère les détails du bloc encodeur 3."),
    ("Même opération", "32 × 128 × 128", "Combine détail spatial et contexte."),
    ("Même opération", "16 × 256 × 256", "Retour à la résolution de départ."),
    ("Conv 1 × 1", "1 × 256 × 256", "Associe à chaque position un logit."),
], (.40, .25, .35))
block("Qu’y a-t-il dans un bloc ?",
      "Deux successions Conv 3 × 3, BatchNorm et ReLU. Le padding de 1 conserve la taille dans le bloc. La convolution transposée 2 × 2 de stride 2 apprend le changement d’échelle. La concaténation ajoute les canaux du raccourci avant le bloc suivant.",
      "En V2, passer de 256 à 384 augmente les tailles spatiales des blocs à 384, 192, 96 et 48 pixels pour l’encodeur. Les nombres de canaux restent identiques.")

chapter("12  /  SEGMENTATION", "La U-Net V4 avec encodeur ResNet18")
text("V4 remplace l’encodeur léger par les couches convolutives d’un ResNet18 ImageNet adapté au gris. Le décodeur est neuf, sans poids préentraînés. L’expérience modifie donc l’architecture de l’encodeur, son initialisation et le raccordement du décodeur. Les résultats ne permettent pas d’isoler l’effet du préentraînement seul.")
table(("Trajet", "Sortie", "Opération"), [
    ("Stem", "64 × 128²", "Conv 7 × 7 en gris, BatchNorm, ReLU. Échelle stockée pour un skip."),
    ("MaxPool + layer1", "64 × 64²", "Deux blocs résiduels et skip."),
    ("layer2 puis layer3", "128 × 32² puis 256 × 16²", "Extraction résiduelle à deux échelles. Deux skips."),
    ("layer4", "512 × 8²", "Représentation profonde. La tête de classification ImageNet est écartée."),
    ("Décodeur, étage 1", "128 × 16²", "Interpoler, concaténer layer3 (256 canaux), appliquer un bloc."),
    ("Décodeur, étage 2", "64 × 32²", "Interpoler et récupérer layer2 (128 canaux)."),
    ("Décodeur, étage 3", "32 × 64²", "Interpoler et récupérer layer1 (64 canaux)."),
    ("Décodeur, étage 4", "16 × 128²", "Interpoler et récupérer le stem (64 canaux)."),
    ("Sortie", "1 × 256²", "Interpolation à la taille d’entrée, bloc convolutionnel, convolution 1 × 1."),
], (.30, .25, .45))
block("Intérêt et limite du transfert",
      "Partir de filtres déjà appris fournit une initialisation différente pour les contours et les textures. L’encodeur V4 est entraînable. Sa sortie profonde à 8 × 8 et ses premières réductions de grille aident à expliquer pourquoi on surveille séparément les petites zones. Cette architecture ne suffit pas à établir la cause exacte de leurs erreurs.")
text("Source projet · src/vision/models/unet.py.", "small")

chapter("13  /  SEGMENTATION", "BCE, Dice et Tversky")
block("Perte pixel + recouvrement",
      "La BCE de segmentation applique une entropie croisée binaire non pondérée à chacun des pixels. Elle pénalise les logit incorrects. Dans V1, V2 et V4, la perte totale est BCE + (1 − Dice souple).",
      "Pour une image, avec p les scores sigmoïdes et y les annotations binaires, Dice souple = (2 × Σ(p × y) + 1) / (Σp + Σy + 1). Cette forme est dérivable pour l’apprentissage. Le +1 est un lissage. Le score est moyenné par lot.")
block("L’essai Tversky en V3",
      "On remplace le terme Dice par 1 − Tversky en conservant BCE. On somme TP = Σ(p × y), FP = Σ(p × (1 − y)) et FN = Σ((1 − p) × y). Tversky = (TP + 0,5) / (TP + 0,60 × FP + 0,40 × FN + 0,5).",
      "Le poids 0,60 donne plus d’importance aux pixels coloriés en trop. Le poids 0,40 laisse une pénalité pour les pixels ratés. À 0,50/0,50, le lissage choisi redonne le Dice souple de la référence. [3]")
block("Mesures après seuillage",
      "Dice = 2 × intersection / (surface prédite + réelle). IoU = intersection / union. Exemple : 80 pixels prédits, 100 annotés et 60 communs donnent Dice 0,667 et IoU 0,500.",
      "Le Dice principal est la moyenne par radio positive. Les petits masques sont le tiers inférieur des surfaces de référence sur la validation. Sur les négatifs, tout masque non vide est compté comme une fausse zone, même pour un seul pixel. Un masque non vide sur une radio positive peut aussi manquer complètement l’annotation.")

chapter("14  /  SEGMENTATION", "V1 et V2 · référence et résolution")
block("Ce que les deux essais partagent",
      "Seed 42, largeur initiale 16, batch 8, AdamW à 0,0003, maximum 12 époques et patience 4. Pendant le train, on module légèrement l’intensité des images. Les masques gardent la même géométrie. Le Dice moyen des positifs à 0,50 sert à sélectionner le checkpoint.",
      "Les prédictions sont comparées sur une grille de 384 × 384. Pour V1, l’entrée est obtenue en ramenant la radio de validation à 256 et la carte de scores est interpolée à 384 avant seuillage. Pour V2, l’inférence est effectuée à 384.")
seg = {version: read(SEG / version / "validation.json") for version in ("v1", "v2", "v3", "v4")}
table(("Version", "Entrée", "Époque choisie", "Dice / IoU", "Dice petits", "Négatifs coloriés"), [
    (version.upper(), size, seg[version]["epoch"], f"{fmt(seg[version]['dice_positive'])} / {fmt(seg[version]['iou_positive'])}",
     fmt(seg[version]["dice_small"]), seg[version]["false_positive_masks"])
    for version, size in (("v1", 256), ("v2", 384))
])
block("Pourquoi V1 est restée la référence",
      "V2 laisse moins de masques positifs vides (2 contre 9), mais le Dice positif, l’IoU et le Dice des petits masques reculent. Elle colorie aussi davantage de négatifs. Une résolution plus haute ne garantit donc pas un meilleur contour dans cette configuration.")
figures((SEG / "v1/training_curves.png", "U-Net V1 · 9 époques exécutées."),
        (SEG / "v2/training_curves.png", "U-Net V2 · 10 époques exécutées."), max_height=145)

chapter("15  /  SEGMENTATION", "V3 et V4 · de la perte à l’encodeur")
table(("Version", "Changement", "Époque", "Dice positif", "Dice petits", "Négatifs coloriés"), [
    (version.upper(), change, seg[version]["epoch"], fmt(seg[version]["dice_positive"]),
     fmt(seg[version]["dice_small"]), seg[version]["false_positive_masks"])
    for version, change in (("v1", "Référence"), ("v3", "Tversky"), ("v4", "Encodeur ResNet18"))
], (.12, .26, .12, .16, .16, .18))
block("V3 · Tversky réduit les fausses zones mais dégrade le recouvrement",
      "Au seuil commun 0,50, V3 colorie 53 négatifs de moins que V1. Le Dice baisse sur les positifs et sur les petits masques. Sous le même plafond de 1 044 négatifs coloriés dans le balayage, V3 atteint un Dice de 0,266 contre 0,290 pour V1. V3 est écartée.")
block("V4 · gain de recouvrement global au prix des petites zones",
      "Retour à BCE + Dice et à 256 × 256, avec le nouvel encodeur. Au seuil 0,50, le Dice monte à 0,337 et 308 négatifs de moins sont coloriés par rapport à V1. Le Dice des petits masques tombe à 0,225 et 26 positifs ont un masque vide, contre 9 pour V1.",
      "Des époques tardives de V3 et V4 produisent des masques vides au seuil 0,50 malgré une baisse de la loss du train. Le meilleur checkpoint précède l’effondrement. La loss seule ne permet pas de savoir si les masques binaires s’améliorent.")
figures((SEG / "v3/training_curves.png", "V3 · époque 5 retenue sur 9."),
        (SEG / "v4/training_curves.png", "V4 · époque 3 retenue sur 7."), max_height=145)

chapter("16  /  SEGMENTATION", "Seuil, filtre et choix du compromis")
block("De la carte de scores au vert dans l’interface",
      "On applique la sigmoïde à chaque logit. Un pixel est positif si son score atteint le seuil. On recherche ensuite les zones de pixels connectés avec huit voisins et on élimine celles trop petites. Le masque est superposé à la radio en vert, et la référence peut être montrée en orange.")
table(("Analyse sur la validation", "Résultat et sens"), [
    ("V1 / V2", "Le seuil 0,60 et le filtre 64 px ramènent V1 de 1 135 à 1 044 négatifs coloriés. Le Dice est 0,2855, et 0,2790 sur les petits masques."),
    ("V1 / V3", "V1 conserve un meilleur Dice global sous budget comparable. Le maximum observé sur les petits masques V3 est 0,2505."),
    ("V1 / V4 · avantage global", "Sous un plafond de 827 négatifs coloriés, V4 obtient Dice 0,344 avec 778 négatifs coloriés. V1 obtient 0,224 avec 787 négatifs coloriés."),
    ("V1 / V4 · compromis petites zones", "Le meilleur Dice des petits masques est 0,279 pour V1 et 0,230 pour V4. Aucun réglage V4 testé ne rejoint V1 sur ce critère."),
], (.30, .70))
text("Grille explorée : seuils 0,30 à 0,90 par pas de 0,10, minima 0, 16, 64, 128 pixels. Réglage V4 verrouillé pour le test : score ≥ 0,30 et composantes ≥ 128 pixels à 384 × 384.")
figures((SEG / "v1_vs_v4/overlays.png", "Illustration de la stratégie qui préserve le Dice des petites zones. Le script a sélectionné V1 pour ce montage. Les chiffres V4 ci-dessus viennent du comparatif tabulaire."), max_height=220)

chapter("17  /  SEGMENTATION", "Test final de U-Net V4")
test_seg = read(SEG / "v4/test/metrics.json")
table(("Mesure", "Validation au réglage choisi", "Test interne"), [
    ("Dice positif", "0,344", fmt(test_seg["dice_positive"])),
    ("IoU positif", "0,235", fmt(test_seg["iou_positive"])),
    ("Dice des petites zones", "0,221", fmt(test_seg["dice_small"])),
    ("Positifs à masque vide", "31 / 357", f"{test_seg['empty_positive']} / 357"),
    ("Négatifs coloriés", "778 / 1 244", f"{test_seg['false_positive_masks']} / 1 245"),
    ("Part des négatifs coloriés", "62,5 %", f"{fmt(test_seg['false_positive_rate']*100,1)} %"),
], (.36, .32, .32))
block("Interprétation",
      "Le gain global de validation se maintient au niveau du Dice sur le test interne, mais les petites zones restent plus difficiles. Plus de six négatifs sur dix reçoivent une zone non vide. Cette fréquence est calculée pour la U-Net seule, y compris quand le classifieur prédit une radio négative.",
      "Le seuil de petite surface est défini sur la validation, à environ 772 pixels sur le masque de référence redimensionné. Le groupe contient 124 positifs sur le test. Le seuil pixel, le filtre et le checkpoint ont été fixés avant ce test.",
      f"Compter la surface du masque V4 donne une erreur absolue moyenne de {fmt(test_seg['area_mae_positive_pp'],2)} "
      "point de pourcentage sur les positifs en utilisant la référence redimensionnée. Ce calcul motive la comparaison avec un modèle qui prédit directement la surface.")
text("Sources projet · segmentation/v4/test/report.md, metrics.json et evaluate_segmentation.py. Aucun test V1/V2/V3 de segmentation comparable à V4 n’est présenté ici.", "small")

chapter("18  /  RÉGRESSION", "Cible de surface et deux méthodes")
block("Construire un nombre à partir du masque RLE",
      "Le générateur décode le masque à la taille DICOM d’origine et compte les pixels uniques du masque fusionné. Cible en % = 100 × pixels annotés / pixels de la radio. Une radio de 1 000 000 de pixels et un masque de 20 000 pixels donnent une cible de 2 %. Un négatif a une cible 0 %.",
      "Les fichiers de cibles sont créés par partition. Le script vérifie la couverture des identifiants, les dimensions, la cohérence entre présence d’une annotation et masque non vide, et l’accord avec le label du split.")
table(("Approche", "De la radio au nombre", "Avantage / limite"), [
    ("Surface du masque U-Net V4", "La radio devient une carte de scores, puis un masque filtré. On compte les pixels positifs dans l’empreinte de l’image.", "Surface et contour proviennent du même masque. Un faux contour fausse souvent la surface."),
    ("Régression directe V1 / V2", "Une radio 384 × 384 traverse ResNet18 et une couche linéaire donne un nombre en %.", "Estimation indépendante du masque U-Net. La sortie ne localise pas la zone."),
], (.28, .38, .34))
block("Comparer à la même référence",
      "Les deux estimations sont comparées en points de pourcentage à la cible issue du masque original. Prédire 3,5 % pour une cible de 2 % donne une erreur absolue de 1,5 point. Le pourcentage couvre la projection radiographique, donc une mesure de volume demanderait une autre référence.",
      "Deux masques de même surface peuvent être disjoints. Ils ont alors la même surface et un Dice de zéro. Une bonne MAE de surface ne démontre pas une bonne localisation.")

chapter("19  /  RÉGRESSION", "Tête linéaire, gel et perte Huber")
block("Architecture réutilisée",
      "Les étages de ResNet18 sont ceux décrits au chapitre 04. Après moyenne globale, on retire la tête Dropout + Linear de classification et on met une nouvelle couche Linear 512 → 1. Elle combine les 512 caractéristiques et un biais pour prédire une valeur réelle.",
      "V1 démarre du checkpoint de classification V3B. Elle entraîne uniquement le poids et le biais de la sortie. V2 reprend ce régresseur V1 et rend layer4 entraînable. Les autres blocs sont gelés. Le mode d’entraînement du modèle conserve les BatchNorm en évaluation, y compris pour layer4, tandis que ses paramètres dégelés reçoivent des gradients.",
      "La sortie reste linéaire pendant le train. À l’évaluation, les valeurs sont bornées entre 0 et 100 %. Le code ne passe pas par le seuil de classification ni par le masque U-Net pour calculer la sortie.")
block("Pourquoi Huber pondérée",
      "Soit e = prédiction − cible en points de pourcentage. Avec δ = 1, Huber vaut 0,5 × e² pour |e| ≤ 1 et |e| − 0,5 pour |e| &gt; 1. On a une pénalité quadratique autour de zéro et une pente constante pour les plus grands écarts. [4]",
      "Comme les cibles zéro sont majoritaires, on multiplie la contribution d’une radio positive par 5 807 / 1 665 ≈ 3,49. La loss du lot est la somme des pertes pondérées divisée par la somme des poids. On mesure ensuite la MAE sans cette pondération, en séparant les groupes.")
table(("Réglage", "V1", "V2"), [
    ("Initialisation", "Encodeur V3B + tête neuve", "Checkpoint du régresseur V1"),
    ("Couches et taux", "Sortie : 0,001", "Sortie : 0,0003 · layer4 : 0,00003"),
    ("Commun", "AdamW, batch 16, seed 42", "12 époques max, patience 4"),
], (.29, .35, .36))

chapter("20  /  RÉGRESSION", "Validation · ce que change le dégel")
reg = read(REG / "comparison_v1_v2.json")


def reg_table(split):
    values = reg[split]
    table(("Groupe", "Radios", "V1", "V2", "Surface U-Net V4"), [
        (group, values[group]["count"], *[fmt(values[group]["mae"][model]) for model in ("v1", "v2", "unet")])
        for group in ("Positives", "Petites zones", "Négatives")
    ], (.27, .13, .17, .17, .26))


block("Métriques et sélection",
      "MAE = moyenne de |prédiction − cible|. Le biais est la moyenne signée de prédiction − cible. Un biais négatif indique une sous-estimation moyenne. La MAE équilibrée donne le même poids aux deux groupes : (MAE positives + MAE négatives) / 2.",
      "Le suivi des petites zones utilise un seuil de surface annotée fixé sur le tiers inférieur des positifs du train, à environ 0,4999 %. Ce seuil de régression diffère du seuil en pixels utilisé pour les tableaux de segmentation.")
reg_table("val")
block("Lecture de V1 et V2",
      "V1 sélectionne l’époque 1 sur 5 exécutées. V2 sélectionne l’époque 3 sur 7. La MAE équilibrée passe de 0,559 à 0,451 et l’erreur sur les positives baisse de 1,047 à 0,808. Les petites zones et les négatives restent un peu mieux estimées par V1. Le biais positif de V2 reste négatif (−0,595 point).",
      "V2 a été choisie selon la MAE équilibrée sur la validation. Cette expérience combine un dégel de layer4 et un changement de taux d’apprentissage. Elle ne permet pas d’attribuer le gain à un seul de ces deux facteurs.")
figures((REG / "comparison_v1_v2.png", "À gauche, la MAE équilibrée qui sert à choisir l’époque. À droite, les erreurs par groupe sur le test."), max_height=172)

chapter("21  /  RÉGRESSION", "Test final · gains et limites")
reg_table("test")
block("Pourquoi retenir V2 pour le pourcentage",
      "L’erreur passe de 0,990 à 0,857 point sur les positifs, soit environ 13 % de baisse. V2 est aussi meilleure que le comptage des pixels de V4 (1,023 point). La MAE équilibrée est 0,468 pour V2 contre 0,524 pour V1.",
      "Les négatifs et les petites zones favorisent encore légèrement V1. Le biais sur les positives reste à −0,620 point pour V2, contre −0,851 pour V1. Ces biais quantifient une tendance moyenne à sous-estimer, avec des erreurs individuelles dans les deux directions.",
      "À titre de contrôle, prédire systématiquement 0 % donne une MAE de 0,268 point sur les 115 petites zones du test. V2 atteint 0,267 sur ce sous-groupe. Son avantage sur le comptage U-Net sur les petites zones est donc réel dans le tableau, tandis que le gain sur cette référence simple est minime.")
block("Ce que le test mesure",
      "Les trois méthodes utilisent les mêmes 1 602 radios du test interne. On aligne les sorties par ImageId et on utilise les mêmes cibles originales, y compris pour le comptage U-Net. Aucun seuil n’est ajusté sur ce test pour établir les chiffres ci-dessus.")
text("Sources projet · regression/comparison_v1_v2.md, comparison_v1_v2.json et test/per_image.csv de chaque régresseur.", "small")

chapter("22  /  INTÉGRATION", "Démo, sources et reproductibilité")
block("Parcours de démonstration",
      "La version Streamlit publiée présentait V3B et U-Net V1. Les nouveaux résultats motivent la cible d’intégration V3B + U-Net V4 réglée + régresseur V2. L’analyse d’une radio renverra un score, un masque et une estimation de surface, chacun avec son modèle et ses paramètres.",
      "La suite consiste à exposer la vision via une API, tester ses trois sorties, puis la relier à l’orchestrateur RAG via des outils MCP. L’agent exploite les sorties enregistrées. Les cas de démonstration doivent montrer un succès, une petite zone, un négatif et un désaccord.")
table(("Étape", "Scripts ou traces à conserver"), [
    ("Données", "prepare_data.py · regression_targets.py · audit et split CSV."),
    ("Classification", "train_classification.py · analyze_classification_thresholds.py · compare_classification_v3.py · evaluate_classification.py."),
    ("Segmentation", "train_segmentation.py · analyze_segmentation_thresholds.py · evaluate_segmentation.py."),
    ("Régression", "train_regression.py · evaluate_regression.py · compare_regression.py."),
    ("Reproductibilité", "Répertoire configs/ · checkpoints · seuils · historiques JSON et résultats par radio. Classification et U-Net : checkpoints enregistrés via Git LFS dans les commits de vision."),
], (.26, .74))
text("Historique Git local · c72a034 audit ; 8d288d7 classification ; 599dd1f U-Net V1/V2 ; f9e9918 démo ; 7a68afb U-Net V3/V4 et évaluation.", "small")
block("Références techniques")
for name, address in (
    ("[1] He et al., Deep Residual Learning for Image Recognition", "https://arxiv.org/abs/1512.03385"),
    ("[2] Ronneberger et al., U-Net: Convolutional Networks for Biomedical Image Segmentation", "https://arxiv.org/abs/1505.04597"),
    ("[3] Salehi et al., Tversky loss function for image segmentation", "https://arxiv.org/abs/1706.05721"),
    ("[4] PyTorch, HuberLoss", "https://docs.pytorch.org/docs/stable/generated/torch.nn.HuberLoss.html"),
):
    text(f'<link href="{address}" color="#087969">{escape(name)}</link>', "small")

chapter("ANNEXE A  /  CLASSIFICATION", "L’effet visuel de CLAHE")
text("Les colonnes montrent les mêmes radiographies. À gauche, le prétraitement V3A. À droite, le contraste local après CLAHE. Les marqueurs et certains artefacts deviennent aussi plus visibles. L’augmentation est appliquée aléatoirement au train en V3B.")
figures((CLASS / "v3b/clahe_preview.png", "Les quatre paires illustrent l’augmentation, sans constituer une mesure de performance."), max_height=485)

chapter("ANNEXE B  /  SEGMENTATION", "Quatre exemples U-Net V4")
text("La référence RLE est en orange. Le vert représente la prédiction V4 avec le seuil 0,30 et le filtre de 128 pixels sur la grille 384 × 384. Les exemples illustrent notamment un petit masque bien localisé et une grande fausse zone sur un négatif.")
figures((OUTPUT.with_name("pulmoguard_v4_exemples.png"), "Exemples tirés du test. Sélection illustrative après évaluation, sans modification des réglages."), max_height=505)


def header_footer(canvas, document):
    canvas.setTitle("PulmoGuard AI — Rapport détaillé des modèles vision")
    canvas.setAuthor("PulmoGuard AI · PFA 2026")
    canvas.setStrokeColor(TEAL)
    canvas.setLineWidth(1)
    canvas.line(44, A4[1]-27, A4[0]-44, A4[1]-27)
    canvas.setFillColor(MUTED)
    canvas.setFont("Text", 8)
    canvas.drawString(44, 27, "PulmoGuard AI · étude expérimentale")
    canvas.drawRightString(A4[0]-44, 27, f"{document.page:02d}")


SimpleDocTemplate(str(OUTPUT), pagesize=A4, leftMargin=44, rightMargin=44, topMargin=44,
                  bottomMargin=44, title="PulmoGuard AI — Rapport détaillé").build(
    story, onFirstPage=header_footer, onLaterPages=header_footer
)
print(OUTPUT)
