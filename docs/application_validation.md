# Validation de la démonstration locale

Le site React est servi par FastAPI sur `127.0.0.1:8020`. Les examens et la conversation sont conservés dans PostgreSQL, et les images dans un volume Docker local. Le service Ollama du desktop est joint via Tailscale. Les vérifications utilisent des dossiers fictifs, le jeu de test SIIM–ACR et une image géométrique synthétique pour le transfert multimodal.

## Exemple SIIM–ACR · Positif bien classé

| Sortie | Valeur observée |
|---|---:|
| V8 · score | 0,97731 |
| V8 · seuil de classification | 0,12649 |
| V9 · surface du masque affiché | 5,29650 % de l’image |
| V7b_ft · surface estimée | 4,74921 % de l’image |
| Écart masque affiché moins régression | +0,54729 point de pourcentage |

Ces chiffres sont les sorties d’un examen de test. Les modèles restent évalués séparément dans le [rapport vision](vision_v7_rapport.md). Le masque brut, le masque affiché et l’original ont été lus par leurs routes PNG. Un second exemple SIIM a confirmé que le filtre V8 peut retirer un masque de l’affichage tout en conservant le masque brut. Les trois empreintes de checkpoint étaient celles du registre.

## Parcours vérifiés

- Création transactionnelle d’un dossier et de sa première discussion.
- Sélection d’un examen SIIM et import d’un DICOM synthétique. Un fichier DICOM invalide reçoit HTTP 422.
- Analyse dans l’ordre V8, V9, V7b_ft. L’échec d’un modèle a été simulé dans les tests et les étapes possibles ont continué.
- Lecture interdite via l’identifiant d’un autre dossier, même avec un identifiant d’examen ou de conversation connu.
- Recherche dans Qdrant via MCP, embeddings BGE-M3 et synthèse par Qwen 3.5 9B. Les références obtenues appartiennent à l’annexe A3.
- Lecture directe de la page 2, accès au PDF BTS et demande combinée avec le masque. Une question sur le thème de l’annexe renvoie au périmètre vérifié sur la première page.
- Mode vision-langage testé avec Qwen2.5-VL sur un cercle synthétique, après autorisation de transférer l’aperçu. L’appel sans cette autorisation est refusé.
- Réouverture du dossier après redémarrage de PostgreSQL et FastAPI. Les messages et résultats sont retrouvés.

**Vérifications automatisées.** 95 tests backend, vision et RAG, compilation TypeScript/Vite et contrôle de cohérence Alembic avec PostgreSQL.

**Temps observés.** La sélection d’un examen déjà calculé a pris environ 0,32 s. Une réponse documentaire a pris environ 8,5 secondes lors d’un essai réel via MCP et Ollama. Une description synthétique a pris moins d’une seconde avec le modèle déjà chargé. Le premier appel multimodal a renvoyé un état indisponible. Après chargement du modèle, le même parcours a produit une description. Le délai d’inférence est plafonné et un état d’expiration explicite est affiché.

**Rejouer.** Lancer `python3 scripts/smoke_pulmoguard.py --username identifiant-medecin` avec le site démarré. Voir le [README de mise en œuvre](../README_IMPLEMENTATION.md#lancer-lapplication-locale) pour la configuration. Cette validation couvre la démonstration locale de recherche.
