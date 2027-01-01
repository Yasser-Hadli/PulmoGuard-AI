# PulmoGuard AI — base du rapport de projet

## Introduction générale

L’analyse d’une radiographie thoracique soulève plusieurs questions distinctes. Il faut repérer la présence possible d’un pneumothorax, localiser la zone estimée et, si nécessaire, en quantifier l’étendue sur l’image. La consultation de recommandations constitue une tâche documentaire complémentaire. PulmoGuard AI réunit ces fonctions dans un prototype local, avec des résultats traçables jusqu’au modèle utilisé ou au passage du document cité.

L’objectif du projet est de concevoir et d’évaluer deux parcours. Le premier analyse une radiographie DICOM et restitue une classe prédite, un masque superposé et une estimation de surface projetée. Le second recherche des passages dans le corpus de la British Thoracic Society de 2023 et les utilise pour rédiger une réponse sourcée. Les deux parcours sont accessibles depuis une interface qui associe les examens et les échanges à un dossier.

Le travail s’articule autour de trois contributions. La première porte sur la préparation des données et la comparaison de modèles de classification, de segmentation et de régression. La deuxième porte sur la recherche documentaire hybride et la sélection des extraits fournis au modèle de langage. La troisième porte sur leur intégration dans une application web locale et sur la validation des parcours.

## Problématique

Comment intégrer l’analyse de radiographies et la recherche documentaire dans un même prototype, tout en conservant des résultats interprétables, des sources vérifiables et des temps de réponse mesurables ?

## Plan proposé

1. **Contexte, problématique et besoins**
   Objectifs, utilisateurs cibles, parcours, périmètre et critères d’évaluation.
2. **Données et préparation**
   SIIM-ACR, DICOM, décodage RLE, contrôle qualité, partitions et augmentation hors ligne. Présenter les essais CLAHE antérieurs comme une branche expérimentale et documenter séparément la recette retenue pour V7.
3. **Modèles de vision et résultats**
   ResNet18 pour la classification, U-Net pour la segmentation, ResNet18 pour la régression. Décrire la stratégie de validation, les pertes, le choix des checkpoints, les matrices de confusion, le compromis du filtre de masque et l’erreur sur les petites zones.
4. **Recherche documentaire et orchestration**
   Corpus BTS, extraction Docling, index Qdrant, BGE-M3, BM25 et RRF. Décrire la chaîne Query Intelligence → récupération → sélection des preuves et diversification MMR → rédaction Ollama → contrôle des références. Expliquer les rôles distincts de LangGraph, MCP et Ollama.
5. **Application web et intégration**
   React/Vite, FastAPI, PostgreSQL et Docker Compose. Décrire l’envoi du DICOM dans la discussion, l’analyse asynchrone, la consultation des résultats par examen et la recherche documentaire.
6. **Validation du système et limites**
   Séparer les métriques vision, l’évaluation de la récupération, la qualité des citations et les tests de bout en bout. Documenter les latences à froid et à chaud, les échecs de génération et les limites de généralisation.

## État de référence pour la rédaction

### Données et expériences vision

- Les trois CSV locaux contiennent **7 472 images d’entraînement**, **1 601 de validation** et **1 602 de test**, dont respectivement **1 665**, **357** et **357** positives. Le contrôle a retrouvé **zéro identifiant d’image commun** entre les partitions. Le script stratifie par classe à partir de `ImageId`. Un découpage par patient reste à établir.
- Le PDF vision décrit deux manifestes à partir du même train augmenté hors ligne. **V7a** contient **29 888 images**, avec quatre représentations par radio. **V7b** contient **34 883 images**, avec davantage de copies des positives. Les transformations géométriques sont communes à la radio et au masque. La luminosité et le contraste concernent la radio. Le protocole V7 exclut le CLAHE.
- La classification **V8** utilise ResNet18 et le train V7b, avec régularisation renforcée. La segmentation **V9** utilise un U-Net avec encodeur ResNet18 et le train V7a. Le terme Dice s’applique aux images positives et la BCE à toutes les images. La régression **V7b_ft** utilise ResNet18 et affine la tête de régression et le dernier bloc à partir du checkpoint V7b.
- Les empreintes SHA-256 des trois checkpoints locaux correspondent au [registre de référence](../configs/agentic_model_reference.json). Les chiffres ci-dessous concordent entre le PDF vision et ce registre.

| Configuration de référence | Résultats sur le test interne |
|---|---|
| Classification V8, seuil 0,1265 | ROC-AUC 0,91647, PR-AUC 0,79473, rappel 86,6 %, spécificité 84,1 %. Sur 357 positives, 309 détectées et 48 ratées. Sur 1 245 négatives, 198 fausses alertes. |
| Segmentation V9 seule | Dice 0,4834 sur les positives, 7 positives sans masque, 842 négatives avec un masque. |
| Segmentation V9 + filtre V8 à 0,0555 | Dice 0,4644, 24 positives sans masque, 413 négatives avec un masque. La décision de visibilité et la classe V8 utilisent deux seuils distincts. |
| Régression V7b_ft | MAE globale 0,2406 point de pourcentage de surface de l’image, MAE équilibrée 0,4322 point, MAE sur positives 0,7779 point, biais sur positives −0,4466 point. |

La moyenne des scores V3B, V7b et V8 est une expérience de **classification**. Elle obtient une ROC-AUC de 0,923 et, au point de fonctionnement rapporté, 198 fausses alertes et 49 cas ratés. Le parcours web utilise **V8 seul** pour la classe, **V9 avec le filtre V8** pour le masque et **V7b_ft** pour la surface. Cette surface décrit une proportion de l’image bidimensionnelle.

### Application et RAG

- Le PDF de 25 pages documente la démo Streamlit et un service vision séparé. Le code web de cette branche sert une interface **React/Vite** via **FastAPI** et utilise **PostgreSQL** pour les dossiers, discussions, messages et examens. Les routes d’examen sont rattachées au dossier. Une radio jointe apparaît dans le fil et dans la galerie de la discussion. L’interface web propose actuellement **Original** et **Masque affiché**.
- À l’import, un worker calcule les trois sorties **V8 → V9 → V7b_ft** pour la même radio. La segmentation réutilise le score de classification au moment de filtrer le masque. La création d’un examen et son analyse suivent un parcours indépendant du RAG.
- Le corpus local contient **8 PDF BTS 2023** et **548 passages**. Le chat utilise la récupération hybride BGE-M3 et BM25 avec fusion RRF dans Qdrant. La recherche documentaire applique un filtre de pertinence, une déduplication et MMR. Les réglages locaux prévoient jusqu’à **20 candidats**, **5 passages** et **384 jetons de rédaction**.
- Le chat utilise des graphes LangGraph. Le client réutilise une session MCP pour les recherches documentaires. La configuration locale choisit **Qwen3 4B Instruct** sur Ollama distant via Tailscale. Les références sont vérifiées contre les passages fournis, puis le chat rend les extraits consultables avec leurs liens PDF.
- Les **10 questions** du jeu historique de récupération et les mesures API de cette discussion constituent deux sources distinctes. Le Hit@4 de 100 % et le MRR@4 de 0,883 du protocole historique avec Jina ne sont pas des mesures de la configuration web actuelle. Les temps de réponse observés en API sont des mesures ponctuelles.

## Écarts et preuves à résoudre avant le dépôt

| Point | Traitement dans le rapport final |
|---|---|
| Cas V4 sans masque | Le PDF, page 20, et le rapport Markdown indiquent **25**. Le JSON local de V4 et le registre indiquent **26**. Identifier la procédure officielle à partir des prédictions initiales et du fichier `artifacts/vision/v7_report/test_results.json`, absent de cette copie. |
| Usage du jeu de test | Le PDF indique une évaluation finale avec seuils figés. La discussion contient aussi des évaluations de baselines antérieures. Décrire séparément la sélection sur validation de la campagne V7–V9 et l’usage du test au cours du projet. |
| Bootstrap | Écrire que l’intervalle estimé exclut zéro lorsqu’il le fait. Un intervalle contenant zéro n’établit pas à lui seul l’équivalence des modèles. |
| Démonstration et architecture | Identifier Streamlit et le service vision autonome comme des étapes du projet. Décrire les routes, la persistance et l’interface du prototype web d’après le code actuel. |
| État Git | Le dépôt distant contient `main` à `4eb5c23` et `SAIF-RAG` à `b9a35fb`. Les améliorations plus récentes du chat, du client MCP, de l’Evidence Builder et de la visionneuse se trouvent dans les changements locaux. |
| Portée des résultats | Un seul corpus vision, une seule graine rapportée pour cette campagne, test interne et absence d’évaluation clinique externe. La vérification des citations établit le rattachement de la référence à un extrait. La validation de la fidélité de la réponse demande une évaluation supplémentaire. |

## Pièces à reprendre

- PDF vision fourni, pages 2, 6 à 12, 13 à 22 et 25 pour les données, les pertes, les expériences et les paramètres.
- [Rapport expérimental Vision](vision_v7_rapport.md) et [manifeste des modèles](../vision/demo_release.json).
- [Validation documentaire historique](rag_validation.md) et [mise en œuvre de l’application](../README_IMPLEMENTATION.md).
- [Validation de la démonstration locale](application_validation.md), à dater et à distinguer des modifications locales ultérieures.
