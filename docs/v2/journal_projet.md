# Journal de projet — Puls-Events RAG v2

Projet personnel technique (portfolio OpenClassrooms, projet 13). Il prolonge le POC livré
(tag `v1.0.0`, commit `ff113b1`) en traitant les limites mesurées et documentées en v1.

Ce journal est la source de la section 5 du rapport de conduite de projet (pilotage des délais,
des coûts, des livrables et de la performance). On le remplit **au fil de l'eau**, jamais après coup.

---

## 1. Jalons

Dates prévues = estimation initiale du 04/12/2026, **à ne pas modifier** ensuite : un écart se
note dans la colonne « Réel » et s'explique dans le registre des décisions.

| Phase | Contenu | Livrable | Début prévu | Fin prévue | Début réel | Fin réelle | Statut |
|---|---|---|---|---|---|---|---|
| 0. Cadrage | Besoins, nouveau jeu de test figé, baseline v1 remesurée | `docs/v2/besoins.md`, `eval/test_v2.json`, résultats baseline | 04/12 | à fixer | 04/12 | | en cours |
| 1. Filtre temporel | Extraction de la période + filtre sur les dates | code + tests + mesure | à fixer | à fixer | | | à faire |
| 2. Sur-refus | Consigne de refus / filtrage du contexte | code + mesure A/B | à fixer | à fixer | | | à faire |
| 3. Classement dans une ville | Reranker ou embedding plus fort | code + mesure + coût | à fixer | à fixer | | | à faire |
| 4. Démo publique | Déploiement + reconstruction régulière de l'index | URL publique | à fixer | à fixer | | | à faire |
| 5. Rapport | Template OC, 7 sections | rapport PDF + lien portfolio | à fixer | à fixer | | | à faire |

## 2. Temps passé

Une ligne par séance de travail. Durée en heures, arrondie au quart d'heure.

| Date | Phase | Activité | Durée (h) |
|---|---|---|---|
| 04/12/2026 | 0 | Lecture des consignes OC, choix du projet, tag `v1.0.0`, protocole d'évaluation | à compléter |

## 3. Coûts

Coûts réels uniquement (relevés sur la console Mistral / la facture de l'hébergeur), pas d'estimation ici.
Les scénarios budgétaires prévisionnels vont dans le rapport (section 4.2).

| Date | Poste | Détail (modèle, nb d'appels, run) | Coût (€) | Source du chiffre |
|---|---|---|---|---|
| | API Mistral — évaluation | | | console Mistral |
| | API Mistral — génération | | | console Mistral |
| | Hébergement démo | | | facture hébergeur |

## 4. Performance (suivi des mesures)

Toujours sur le **jeu de test v2 figé** (`eval/test_v2.json`, sha256 `5ab16b70…c572391`, `--jeu test`),
moyenne de 3 exécutions avec min–max. Une ligne par version mesurée.

| Date | Version / branche | Faithfulness | Answer relevancy | Context precision | Context recall | Contrôle sans juge | Retenue ? |
|---|---|---|---|---|---|---|---|
| | v1.0.0 (baseline) | | | | | | référence |

## 5. Registre des décisions

| # | Date | Décision | Options envisagées | Raison | Effet sur délais / coûts |
|---|---|---|---|---|---|
| D1 | 04/12/2026 | Le projet personnel prolonge Puls-Events RAG (v2) | Prolonger un projet OC existant / nouveau projet / projet OC tel quel | Baseline mesurée et limites documentées non traitées : l'audit et la cible découlent de faits | — |
| D2 | 04/12/2026 | Même dépôt, tag `v1.0.0` sur `main` (`ff113b1`), v2 par branches `feature/*` → `develop` | Nouveau dépôt | Garder l'historique qui prouve la progression v1 → v2 | — |
| D3 | 04/12/2026 | Les 14 questions v1 deviennent un **jeu de mise au point** ; un **nouveau jeu de test** est figé avant toute modification et la v1 y est remesurée | Réutiliser les 14 questions comme test | Les 14 questions ont servi à régler k, le filtre ville et le prompt en v1 : s'y mesurer surestimerait la v2 | + temps de rédaction du jeu de test |
| D4 | 04/12/2026 | Besoins recueillis dans un **scénario fictif** (prolongation de la mission Puls-Events), croisés avec les limites mesurées en v1 | Sondage réel / mixte | Rapidité ; limite assumée dans le rapport (pas de validation par de vrais utilisateurs) | — |
| D5 | 04/12/2026 | Version du paquet laissée à `0.1.0` pour la v1 ; passage à `2.0.0` à la release v2 | Corriger tout de suite | Ne pas modifier la v1 auditée | — |
| D6 | 04/12/2026 | Le jeu de test v2 repose sur un **nouveau snapshot figé du 04/12/2026** (`openagenda_grand-est_2026-12-04.parquet`, 1 014 événements bruts, 718 après nettoyage, sha256 `1847d7a0…b77c2f0`). Le snapshot du 24/09 reste celui du jeu de mise au point. Le script d'évaluation prend `--jeu dev` (défaut, identique à la v1) ou `--jeu test` | Garder le snapshot du 24/09 / date « aujourd'hui » mobile | Corpus et questions distincts entre mise au point et test (267 événements de longue durée restent communs aux deux snapshots nettoyés : on vérifie qu'aucun événement attendu du test ne figurait dans les références du jeu de mise au point) ; questions réalistes pour la période de la démo ; une date mobile rendrait les mesures incomparables | + paramétrage du harnais d'évaluation (le système RAG n'est pas modifié) |
| D7 | 04/12/2026 | Jeu de test v2 **figé** : `eval/test_v2.json`, 30 questions (7 dates relatives, 6 dates absolues, 5 ville + type, 4 grande ville, 4 refus dans le périmètre, 4 hors périmètre), `expected_uids` par question, sha256 `5ab16b70…c572391` dans `eval/test_v2.sha256`, vérifié par pytest. Généré par `eval/build_test_v2.py` (déterministe). Le garde-fou anti-fuite a écarté « Que faire à Reims ce week-end ? » (exposition déjà citée dans le jeu de mise au point). Relecture manuelle des 30 références : 1 faux positif (« Ré Soupault », exposition prise pour un film), exclu de façon documentée dans le script ; 4 références atypiques conservées car justifiées par les mots-clés de l'organisateur | Remplacer la question fautive / garder le faux positif | Exception traçable plutôt qu'effacée ; la règle mécanique reste la règle | — |

## 6. Risques suivis

| Risque | Probabilité | Impact | Parade | Statut |
|---|---|---|---|---|
| Limite de débit de l'API Mistral (429 déjà rencontrés en v1) | élevée | ralentit les évaluations | `max_workers` bas, relances, évaluations groupées | ouvert |
| Variabilité du juge Ragas | certaine | conclusions fragiles | 3 exécutions + contrôle sans juge | ouvert |
| Corpus qui périme (événements à venir uniquement) | certaine | démo périmée | snapshot figé pour l'évaluation, reconstruction planifiée pour la démo | ouvert |
| Retard sur le reste du portfolio (carte mentale, site) | moyenne | livrable OC incomplet | jalons ci-dessus, phase 3 coupable en premier si retard | ouvert |
