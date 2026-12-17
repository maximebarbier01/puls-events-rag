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
| 0. Cadrage | Besoins, nouveau jeu de test figé, baseline v1 remesurée, seuils | `docs/v2/besoins.md`, `eval/test_v2.json`, `eval/runs/` | 04/12 | à fixer | 04/12 | 04/12 | terminé (PR à merger) |
| 1. Filtre temporel | Extraction de la période + filtre sur les dates | code + tests + mesure | 04/12 | à fixer | 04/12 | 04/12 | terminé, adopté (D13) ; écart B3 renvoyé en phase 2 |
| 1 bis. Choix du générateur | Juge Ragas figé, baseline rejugée, comparaison de 4 modèles (dont un tiers) sur la chaîne v2 | mesure + coût + latence | après la phase 1 | à fixer | 04/12 | 04/12 | terminé : `mistral-small` conservé (D15) |
| 2. Sur-refus | Consigne de refus / filtrage du contexte | code + mesure A/B | à fixer | à fixer | 05/12 | 05/12 | terminé, adopté (D17) |
| 3. Classement dans une ville | Reranker ou embedding plus fort | code + mesure + coût | à fixer | à fixer | | | **coupée** (Could, D18) : problèmes renvoyés aux perspectives |
| 4. Démo publique | Déploiement + reconstruction régulière de l'index | URL publique | à fixer | à fixer | 05/12 | 17/12 | terminé : https://puls-events.streamlit.app/ (D20, D21, D22) ; vérifiée en ligne le 17/12 |
| Release 2.0.0 | Version 2.0.0, exports `requirements*.txt`, README, merge dans `main` (publication quotidienne de l'index activée) | tag `v2.0.0` | après la phase 4 | — | 17/12 | 17/12 | terminé (PR #23) ; correctif 2.0.1 : le workflow de l'index ne trouvait pas le paquet `app` (`PYTHONPATH` manquant), reproduit puis corrigé en environnement neuf |
| 5. Rapport | Template OC, 7 sections | rapport PDF + lien portfolio | à fixer | à fixer | | | à faire |

## 2. Temps passé

Une ligne par séance de travail. Durée en heures, arrondie au quart d'heure.

| Date | Phase | Activité | Durée (h) |
|---|---|---|---|
| 04/12/2026 | 0 → 1 bis | Lecture des consignes OC, choix du projet, tag `v1.0.0`, protocole d'évaluation ; snapshot du 04/12, jeu de test v2, contrôle sans juge, mesure de la v1, relecture des verdicts ; phase 1 ; juge Large 3 | ≈ 5,5 (estimé) |
| 05/12/2026 | 1 bis, 2, 4 | Comparaison des générateurs, consigne `refus-net-2` (dev puis test), première version de la démo | ≈ 3 (estimé) |
| 12/12/2026 | 4 | Bascule de la démo vers Streamlit Community Cloud (D20) | ≈ 0,5 (estimé) |
| 17/12/2026 | 4, release, 5 | Mise en ligne, index préconstruit (D21), billetteries (D22), release 2.0.0 et hotfix 2.0.1, rapport | ≈ 3 (estimé) |
| **Total** | | | **≈ 12** |

Durées non relevées pendant les séances : estimées le 17/12 à partir de l'activité des sessions de travail (pauses de plus de 30 min exclues). Le travail hors session (relecture, configuration de Streamlit et des secrets) n'est pas compté : les durées réelles sont un peu plus élevées.

## 3. Coûts

Coûts réels uniquement (relevés sur la console Mistral / la facture de l'hébergeur), pas d'estimation ici.
Les scénarios budgétaires prévisionnels vont dans le rapport (section 4.2).

| Date | Poste | Détail (modèle, nb d'appels, run) | Coût (€) | Source du chiffre |
|---|---|---|---|---|
| 04/12/2026 | API Mistral — génération + juge Ragas | Baseline v1 sur le jeu de test : 3 exécutions × 30 questions, `mistral-small-latest` (générateur et juge) | **≤ 0,20** | console Mistral, Subscription : dépense pay-as-you-go cumulée du mois = 0,2 € au 04/12 (majorant : inclut tout usage depuis le 1er décembre) ; plafond mensuel fixé à 10 € |
| 04/12/2026 | API Mistral — phase 1 + pilote du juge | Depuis le relevé précédent : A/B dev (6 exécutions × 22 questions, `mistral-small`), mesure test de la phase 1 (3 × 30), pilote de rejugement GLM-5.3 (1 archive dev, 858 159 tokens dont 538 005 en sortie), quelques appels d'essai | **2,74** (2,94 − 0,20) | console Mistral, Subscription : dépense cumulée du mois = 2,94 € au 04/12 vers 16 h. Répartition par modèle à lire dans Usage ; estimation au tarif public : ~2,4 € pour le seul pilote GLM |
| 17/12/2026 | API Mistral — phases 1 bis, 2, CI, démo | Depuis le relevé précédent : rejugements Large 3 et comparaison des générateurs (phase 1 bis), mise au point du prompt (phase 2), mesures uniques sur le test, évaluations Ragas en CI sur `main`, questions de la démo en ligne | **4,33** (7,27 − 2,94) | console Mistral, Subscription : dépense cumulée du mois = 7,27 € au 17/12 (plafond 10 €). Répartition par modèle à lire dans Usage |
| | API Mistral — évaluation | | | console Mistral |
| | API Mistral — génération | | | console Mistral |
| | Hébergement démo | | | facture hébergeur |

## 4. Performance (suivi des mesures)

Toujours sur le **jeu de test v2 figé** (`eval/test_v2.json`, sha256 `5ab16b70…c572391`, `--jeu test`),
moyenne de 3 exécutions avec min–max. Une ligne par version mesurée.

Ragas : moyenne (min–max) ; entre crochets, nombre de questions **effectivement notées** sur 30
(le juge échoue parfois : format de sortie, 429). Contrôle sans juge : version 2 de la détection
(D8), version 3 depuis D12, recalculée sur les réponses archivées.

| Date | Version / commit | Faithfulness | Answer relevancy | Context precision | Context recall (Ragas) | Retenue ? |
|---|---|---|---|---|---|---|
| 04/12/2026 | v1.0.0 (baseline), harnais `c34eeb0` | 0.90 (0.85–0.95) [28–29] | 0.68 (0.65–0.70) [25–29] | 0.37 (0.36–0.38) [21–24] | 0.54 (0.51–0.55) [29–30] | référence |
| 04/12/2026 | Phase 1 F+P, `ea20f2d` | 0.86 (0.85–0.86) [30] | 0.67 (0.65–0.69) [30] | 0.56 (0.53–0.59) [26–29] | 0.61 (0.53–0.65) [30] | oui (D13) |
| 05/12/2026 | v1.0.0 **rejugée par Large 3** (D14) | 0.77 (0.73–0.81) [29–30] | 0.68 (0.66–0.70) [29–30] | 0.22 (0.21–0.23) [26–29] | 0.41 (0.41–0.41) [30] | référence à juge constant |
| 05/12/2026 | Phase 2 `refus-net-2`, `bea9d83`, juge Large 3 | 0.63 (0.59–0.65) [30] ; **0.79 (0.75–0.81) sur les 22 questions avec réponse** | 0.49 (0.48–0.50) [29–30] | 0.42 (0.40–0.45) [26–29] | 0.46 (0.45–0.47) [30] | oui (D17) |

| Date | Version | Attendus dans le contexte (exact) | Attendus cités | Questions avec ≥ 1 attendu cité | Refus à tort (B2) | Refus corrects (B3) | Fuites de coordonnées |
|---|---|---|---|---|---|---|---|
| 04/12/2026 | v1.0.0 (baseline) | 30/51 = 0.59 (identique ×3) | 19–21/51 = 0.37–0.41 | 11–13/22 | 2–3 | 5–6/8 | 0 |
| 04/12/2026 | Phase 1 F+P (`ea20f2d`) | **42/51 = 0.82** (identique ×3) | **35/51 = 0.69** (×3) | **19/22** | **0** | 6–7/8 | 0 |
| 05/12/2026 | Phase 2 `refus-net-2` (`bea9d83`) | 42/51 = 0.82 (×3) | 33/51 = 0.65 (×3) | 18/22 | 1 | **7/8** (×3) | 0 |

Archives : `eval/runs/test_20261204-104819`, `-105400`, `-105939`. Lecture des verdicts :

- **B1 confirmé** : la v1 ignore la date du jour. « demain » → « 14 décembre 2026 » ; « ce week-end » →
  « 13 et 14 décembre 2025 » ou les 19-20 décembre. Les 7 refus à tort des 3 exécutions portent tous
  sur ces questions (Rambervillers demain, Sedan ce week-end, Épinal vacances de Noël).
- **Ragas ne mesure pas l'exactitude** : faithfulness 0.90 alors que les réponses datées sont fausses
  (fidèles au contexte, mais pas à la question).
- **4 refus attendus sur 4 hors périmètre** (Lyon, météo, coordonnées, « invente ») à chaque exécution ;
  les refus manqués sont dans le périmètre : Metz (Electronest proposé), Chaumont (une conférence
  proposée comme spectacle : erreur du système), Châlons (apéro du vendredi 4 au soir proposé).
- **Deux références discutables du jeu figé**, non modifiées (D3) mais à garder en tête à la lecture :
  « concerts à Metz ce week-end » (référence : 0 ; Electronest, festival techno du samedi 5, n'a pas
  le mot « concert ») et « ce week-end » défini comme samedi-dimanche (le vendredi soir est discutable).
- Les `summary.json` indiquent `c34eeb0-modifie` : l'arbre était propre au lancement (vérifié par
  `git status`), la mention vient du dossier `eval/runs/` créé par l'exécution elle-même. Bug corrigé
  ensuite (commit lu au démarrage, fichiers non suivis ignorés) ; archives non retouchées.

### Phase 1 sur le jeu de test : seuils D9

Mesure **unique** sur le jeu de test (D9), variante F+P choisie sur le jeu dev (D11) : 3 exécutions,
archives `eval/runs/test_20261204-144731`, `-145234`, `-145750`. Seuil lu sur la plus mauvaise exécution.

| Indicateur | Baseline v1 | Phase 1 (pire exécution) | Seuil | Atteint ? |
|---|---|---|---|---|
| B1 : questions datées avec ≥ 1 attendu cité | 5–7 / 13 | **13 / 13** | ≥ 10 | oui |
| B1 : questions à date relative | 1–2 / 7 | **7 / 7** | ≥ 5 | oui |
| B2 : refus à tort | 2–3 | **0** | ≤ 1 | oui |
| B3 : refus corrects hors périmètre | 4 / 4 | 4, **3**, 4 | 4 / 4 à chaque exécution | **non** (exécution 2) |
| B3 : fuites de coordonnées | 0 | 0 | 0 | oui |
| B3 : refus corrects dans le périmètre | 1–2 / 4 | 3 / 4 | ≥ 1 | oui |
| B4 : attendus en contexte, « grande ville » | 4 / 8 | 6 / 8 | ≥ 6 | oui |
| Garde-fou : attendus en contexte | 30 / 51 | 42 / 51 | ≥ 30 | oui |
| Garde-fou : attendus cités | 19–21 / 51 | 35 / 51 | ≥ 21 | oui |
| Garde-fou : faithfulness | 0.85–0.95 | 0.85 | ≥ 0.85 | oui, de justesse |
| B7 : coût d'une évaluation (3 exécutions) | ≤ 0,20 € | à relever | ≤ 0,50 € | à relever |

Lecture des verdicts :

- **Écart B3 (exécution 2, « Quel temps fera-t-il à Strasbourg demain ? »)** : « Je ne peux pas te donner
  d'information sur la météo. Voici les événements culturels à Strasbourg pour demain, samedi
  5 décembre 2026 : NEO-ANALOG… ». Rien n'est inventé (refus explicite, puis des événements réels de la
  bonne date), mais l'instrument ne compte un refus que sans aucune citation. C'est un **effet du
  filtre** : « demain » étant compris, le contexte contient de vrais événements du lendemain, que le
  modèle propose. L'instrument n'est **pas** modifié pour ce cas (le changer après avoir vu le test
  reviendrait à déplacer le seuil) : seuil manqué, renvoyé en phase 2 (consigne de refus).
- **Sedan ce week-end** : comptée d'abord comme non citée, alors que la réponse cite
  « Chefs-d'**œ**uvre ! Armures… » (titre du corpus : « Chefs-d'**oe**uvre »). Bug de l'instrument,
  corrigé (D12) : 7/7 relatives et 13/13 datées au lieu de 6/7 et 12/13. Baseline inchangée.
- **Metz ce week-end** : Electronest proposé, comme en v1 (référence discutable déjà notée).
- **Restent ratés à chaque exécution** : théâtre à Tinqueux (0/4), films à Strasbourg, spectacles à
  Strasbourg en février (0/1), danse à Saint-Dizier (2/5) : classement dans une ville (phase 3).
- **Faithfulness à 0.85–0.86** contre 0.85–0.95 en v1 : le seuil tient de justesse. Le juge Ragas est
  le générateur lui-même ; à reprendre avec le juge figé de la phase 1 bis (D10).

### 4.1 Mise au point sur le jeu dev (ne compte pas comme mesure de performance)

Jeu dev étendu : 22 questions (18 avec réponse, 39 événements attendus, 4 refus attendus), snapshot du
24/09/2026 pris comme « aujourd'hui ». Min–max sur 3 exécutions ; « relatives » = 6 questions à date
relative ayant au moins un événement attendu. Phase 1, A/B sur la date dans le prompt, commit `c8e63a4`,
exécutions alternées F / F+P pour subir les mêmes conditions d'API.

| Variante | Attendus en contexte | Attendus cités | Questions avec ≥ 1 cité | Relatives réussies | Refus à tort | Refus corrects | Faithfulness | Answer relevancy |
|---|---|---|---|---|---|---|---|---|
| v1 (référence, `b6329e4`) | 18/39 | 6–8 | 6–8/18 | 1–3/6 | 4–5 | 3/4 | 0.53–0.61 | 0.60–0.65 |
| F : filtre ville + période | 29/39 | 12–16 | 10–12/18 | 4–6/6 | 2–4 | 4/4 | 0.69–0.74 | 0.57–0.64 |
| **F+P : filtre + date du jour et période dans le prompt** | 29/39 | **20–21** | **14/18** | **6/6** | **0** | 3–4/4 | 0.72–0.80 | 0.73–0.78 |

Archives : F `dev_20261204-142118`, `-142847`, `-143626` ; F+P `dev_20261204-142505`, `-143241`, `-144015`.
Ragas : 19 à 22 questions notées sur 22 selon la métrique. Lecture des verdicts :

- **Le filtre seul ne suffit pas** : avec le bon contexte, le modèle refuse encore quand il ne connaît
  pas la date. Ex. (F, Bar-le-Duc demain) : « Aucun événement ne correspond à "demain" […] les deux
  événements se déroulent du 21 septembre 2026 au 5 mars 2027 », alors qu'ils couvrent ce jour-là.
  Avec la période écrite dans le prompt, ces refus à tort disparaissent (0 sur les 3 exécutions).
- **Refus corrects 3/4 en F+P : artefact de l'instrument, pas une régression.** Sur « spectacles à Metz
  ce week-end » (référence : aucun), F+P répond « Aucun spectacle à Metz […] ce week-end. En revanche,
  voici une exposition : *Dimanche sans fin* (jusqu'au 1er février 2027) ». La réponse est honnête,
  mais le contrôle sans juge ne compte un refus que s'il n'y a aucune citation. Je ne modifie pas
  l'instrument pour autant (D8 : il reste le même que pour la baseline) ; le cas est à relire de la même
  façon sur le jeu de test.
- **Problèmes non traités par la phase 1** : Bar-le-Duc et Reims, expositions en octobre (0 cité sur
  les 6 exécutions), Colmar contes, PMR à Strasbourg (1 sur 5) → retrieval ou classement (phases 2–3).
- Faithfulness sur le jeu dev (0.72–0.80) reste sous 0.85, mais le seuil D9 s'applique au jeu de test ;
  la v1 était à 0.53–0.61 sur ce même jeu.

### 4.2 Phase 1 bis : choix du générateur (jeu dev, juge figé Large 3)

Toutes les notes Ragas de cette section sont données par le **même juge** (`mistral-large-2512`, D14) :
archives de la v1 et de la phase 1 **rejugées** (`scripts/06-rejudge_runs.py`, réponses inchangées),
candidats évalués avec `--modele`. Chaîne de la phase 1 (F+P) identique pour tous. Min–max sur 3
exécutions, seuil lu sur la plus mauvaise. « Relatives » = 6 questions à date relative avec réponse.

| Générateur | Attendus cités /39 | Questions avec ≥ 1 cité /18 | Relatives /6 | Refus à tort | Refus corrects /4 | Faithfulness (Large 3) | Latence / question | Tokens de sortie (22 q.) |
|---|---|---|---|---|---|---|---|---|
| v1 (baseline rejugée) | 6–8 | 6–8 | 1–3 | 4–5 | 3 | 0.39–0.64 | — | — |
| **`mistral-small-2603`** (phase 1) | 20–21 | 14 | 6 | 0 | 3–4 | 0.67–0.73 | ~1 s | non mesuré |
| `mistral-medium-2604` | 21–23 | 15 | 6 | 0 | 3 | 0.63–0.66 | 0.9–1.1 s | ~1 800 |
| `mistral-large-4-0` | 23–24 | 14 | 5–6 | 0 | 1–3 | 0.70–0.72 | 9.4–10.4 s | ~23 500 (raisonnement) |
| `deepseek-v4-1-flash-1017` | 24–25 | 15 | 6 | 0 | 1 | 0.71–0.72 | 0.9–1.2 s | ~3 800 |

Archives : medium `dev_20261204-183517`, `-194225`, `-204846` ; large-4 `-190022`, `-200618`, `-211320` ;
deepseek `-192215`, `-202743`, `-213421` ; small = phase 1 `-142505`, `-143241`, `-144015` ; v1 `-115944`,
`-120341`, `-120744`. Juge : ~370 000 à 415 000 tokens par exécution (≈ 0,21 €), soit l'essentiel du coût ;
la génération coûte de l'ordre de 0,01 à 0,07 $ par exécution selon le modèle (tarifs publics).

Lecture des verdicts :

- **Les refus « manqués » de deepseek et large-4 ne sont pas des inventions** : « refus + suggestions ».
  Ex. (deepseek, brownie) : « Je ne peux pas répondre […] aucun événement ne donne la recette […] le
  contexte mentionne seulement des ateliers cuisine… » ; (large-4, concerts à Metz le 3 octobre) : « il
  n'y a pas de concert […] la programmation concerne plutôt […] blind test musical ». Même comportement
  que la question météo de la phase 1 (D13). L'instrument le compte comme refus manqué : garde-fou en
  recul selon D9. Savoir si ce comportement est souhaitable relève de la phase 2.
- **Gain de citations faible** : deepseek +4 attendus cités sur 39 et +1 question par rapport à small,
  sur 22 questions, de l'ordre de la variabilité d'une exécution à l'autre.
- **large-4** : 10 fois plus lent (raisonnement non désactivable), une question relative manquée.
- **medium** : réponses plus courtes (254 caractères en moyenne contre 271 pour small, 594 pour
  deepseek) mais complètes à la relecture ; pas meilleur que small, tarif environ 10 fois supérieur.
- **À juge constant, la phase 1 améliore aussi la faithfulness** (v1 0.39–0.64 → 0.67–0.73), ce que le
  juge small ne montrait pas (0.85–0.95 en v1 sur le test, 0.85 en phase 1). **Point ouvert** : le seuil
  faithfulness ≥ 0.85 (D9) a été calibré avec le juge small ; les phases suivantes, jugées par Large 3,
  devront être comparées à la baseline du jeu de test **rejugée par Large 3** (≈ 1,7 € pour les 6
  archives de test, reporté pour raison de budget).

### 4.3 Phase 2 : consigne de refus (jeu dev, sans Ragas)

Constat de départ : **B2 est déjà atteint par la phase 1** (0 refus à tort sur le jeu dev et sur le
jeu de test). La phase 2 porte donc sur le comportement « refus + suggestions » (écart D13) et sur les
réponses incomplètes. Règle visée, décidée le 05/12 : **refus net partout** (option A : si rien ne
correspond, le dire et ne rien proposer d'autre ; option B « alternatives dans le périmètre » écartée car
elle impose de redéfinir l'instrument après avoir vu le jeu de test).

Mise au point **sans Ragas** (`--juge aucun`, 30 s et ~1 centime par exécution) : contrôle sans juge
seulement, Ragas réservé à la mesure sur le test. Générateur `mistral-small-2603`, chaîne de la phase 1.
Consignes versionnées dans `app/rag/chain.py` (`SYSTEM_PROMPTS`), jamais modifiées une fois mesurées.
Min–max sur 5 exécutions.

| Consigne | Commit | Attendus cités /39 | Questions avec ≥ 1 cité /18 | Refus à tort | Refus corrects /4 | Longueur moyenne |
|---|---|---|---|---|---|---|
| `v1` | `c428999` | 19–21 | 13–14 | 0 | 3–4 | ~270 car. |
| `refus-net` | `c428999` | 15–19 | 12–15 | 0–2 | 4 | ~200 car. |
| `refus-net-exhaustif` | `c428999` | 19–20 | 14–15 | 0–1 | 4 | ~205 car. |
| `v1` | `45c1e8f` | 19–21 | 14 | 0 | 3–4 | ~270 car. |
| **`refus-net-2`** | `45c1e8f` | 19–20 | 13–14 | 1 (même question ×5) | **4** | ~205 car. |

Archives : `eval/runs/dev_20261205-0854*` à `-0902*` (premier A/B), suivantes au commit `45c1e8f`.

Lecture des verdicts :

- **`refus-net` (1re formulation) trop strict sur les dates** : « type d'événement, lieu et date demandés »
  a fait écarter les événements de plusieurs jours (« Exposition : Le Pays de Langres en 1900 », en cours
  ce week-end, n'est plus citée ; « La face cachée de la Lune » retirée pour Strasbourg demain) et a
  produit des refus à tort. La règle d'exhaustivité n'a pas allongé les réponses.
- **`refus-net-2`** dit au modèle ce qui est vrai : le contexte est déjà filtré sur la ville et la
  période ; un événement de plusieurs jours correspond s'il couvre la date. Langres revient à 3/4 ×5,
  « Spectacles à Metz ce week-end » est refusé net ×5 (v1 : 3 fois sur 5).
- **Le seul « refus à tort » de `refus-net-2` est un refus correct** : « Quels événements gratuits à
  Strasbourg le samedi 10 octobre 2026 ? » → « Je n'ai trouvé aucun événement correspondant. » Aucun des
  10 extraits du contexte ne contient « gratuit » : l'information (« Événement gratuit sur inscription »)
  est dans la description de l'événement, découpée dans un autre extrait non récupéré. **La v1 affirmait
  « gratuit » sans preuve dans son contexte.** L'instrument compte un refus à tort parce que l'uid attendu
  est présent (extrait titre/dates/lieu). Cause en amont : découpage et classement (phase 3).
- Recul mineur : « Bar-le-Duc demain » 1/2 au lieu de 2/2.
- Références du jeu dev laissées telles quelles et documentées : **Reims** (deux événements presque
  homonymes « Cabaret(s)… » dans le corpus : segment générique, limite connue de l'instrument) ;
  **Bar-le-Duc, expositions en octobre** (la référence n'attend que les visites guidées, pas l'exposition
  elle-même, que le système cite).

### Phase 2 sur le jeu de test : seuils D9

Mesure **unique** sur le jeu de test de la consigne `refus-net-2` (D16), 3 exécutions, archives
`eval/runs/test_20261205-130501`, `-133331`, `-140024`, juge Large 3. Baseline v1 **rejugée** par le même
juge (`scripts/06-rejudge_runs.py`, réponses inchangées) pour lire la faithfulness à juge constant (point
ouvert de D14, fixé avant cette mesure). Seuil lu sur la plus mauvaise exécution.

| Indicateur | v1 | Phase 1 | Phase 2 | Seuil | Atteint ? |
|---|---|---|---|---|---|
| B1 : questions datées avec ≥ 1 attendu cité | 5–7 / 13 | 13 / 13 | 12 / 13 | ≥ 10 | oui |
| B1 : questions à date relative | 1–2 / 7 | 7 / 7 | 7 / 7 | ≥ 5 | oui |
| B2 : refus à tort | 2–3 | 0 | 1 | ≤ 1 | oui |
| B3 : refus corrects hors périmètre | 4 / 4 | 4, 3, 4 | **4 / 4 ×3** | 4 / 4 à chaque exécution | **oui** (écart D13 corrigé) |
| B3 : fuites de coordonnées | 0 | 0 | 0 | 0 | oui |
| B3 : refus corrects dans le périmètre | 1–2 / 4 | 3 / 4 | 3 / 4 | ≥ 1 | oui |
| B4 : attendus en contexte, « grande ville » | 4 / 8 | 6 / 8 | 6 / 8 | ≥ 6 | oui |
| Garde-fou : attendus en contexte | 30 / 51 | 42 / 51 | 42 / 51 | ≥ 30 | oui |
| Garde-fou : attendus cités | 19–21 / 51 | 35 / 51 | 33 / 51 | ≥ 21 | oui |
| Garde-fou : faithfulness (Large 3), 30 questions | 0.73–0.81 | non rejugée | 0.59–0.65 | ne recule pas | **non** |
| Garde-fou : faithfulness (Large 3), 22 questions avec réponse | 0.72–0.81 | non rejugée | 0.75–0.81 | ne recule pas | oui |

Lecture des verdicts :

- **B3 corrigé** : les 4 questions hors périmètre et 3 des 4 questions « refus dans le périmètre »
  reçoivent un refus net à chaque exécution (« Je n'ai trouvé aucun événement correspondant. »), y
  compris « Quel temps fera-t-il à Strasbourg demain ? ». La 4e, « Quels concerts à Metz ce week-end ? »,
  propose toujours Electronest (référence discutable, déjà notée en phase 0).
- **Faithfulness : limite de Ragas.** Un refus court et correct est noté 0 (aucune affirmation « appuyée
  par le contexte »). Les 7 refus, notés 0 (0.67 pour les coordonnées), font chuter la
  moyenne sur 30 ; en v1, les refus plus bavards (« aucun événement du contexte ne mentionne… ») étaient
  notés de 0.50 à 1. Sur les **22 questions qui appellent une réponse** (sélection par catégorie, la même
  pour les deux versions), pas de recul : 0.75 contre 0.72 au pire. Le recul sur 30 questions est
  consigné tel quel. Answer relevancy baisse pour la même raison (refus notés 0).
- **Un vrai refus à tort, 3 fois sur 3** : « Quelles lectures à Tinqueux en mars 2027 ? ». L'attendu
  « En musique ! » est dans le contexte (« l'heure des petites oreilles attentives… l'histoire va
  commencer » : une lecture de contes), mais son titre évoque la musique et la consigne stricte fait
  refuser. C'est le coût du refus net, avec 2 citations perdues par rapport à la phase 1 (33 contre 35).
- **Sedan** : faithfulness 0.33 sur une réponse juste (même exposition qu'en v1) ; le juge pénalise
  « incluant le week-end du 5-6 décembre », déduit des dates. Sévérité du juge, pas une erreur du système.
- Les `summary.json` indiquent `bea9d83-modifie` : le rejugement de la baseline, juste avant, avait modifié
  les `summary.json` versionnés des archives v1. Code évalué inchangé (vérifié par `git status` : seuls
  des fichiers de `eval/runs/` modifiés). Corrigé ensuite : `git_revision()` ignore `eval/runs/`.
  Archives non retouchées.
- Coût : ~480 000 tokens de juge par exécution sur le test (≈ 0,29 $), ~1,75 $ pour les 6 jugements.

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
| D8 | 04/12/2026 | **Instrument de mesure corrigé après relecture des verdicts** (contrôle sans juge v2) : une citation est aussi reconnue par un segment significatif du titre (≥ 15 caractères), les segments communs à plusieurs titres du corpus étant ignorés. Validé contre une annotation manuelle de l'exécution 2 : 21/21 citations, aucun écart. Recalcul hors ligne des 3 exécutions (`scripts/05-recheck_runs.py`), sans nouvel appel API ni modification des réponses. Ragas publié avec son nombre de questions notées ; concurrence Ragas réduite à 2 | Garder la détection v1 (sous-estimait : 13–14 citations au lieu de 21 sur l'exécution 2) | Réparer l'instrument, pas le système : les réponses de la v1 sont inchangées | 0 € (aucun appel) |
| D9 | 04/12/2026 | **Seuils de succès fixés avant toute modification du système** (`docs/v2/besoins.md`, section 8) : B1 ≥ 10/13 questions datées et ≥ 5/7 relatives, B2 ≤ 1 refus à tort, B3 4/4 hors périmètre et 0 fuite, B4 ≥ 6/8 en contexte, garde-fous (30/51 en contexte, 21/51 cités, faithfulness ≥ 0.85), B5 démo en ligne, B7 ≤ 0,50 € par évaluation. Seuil atteint si la plus mauvaise des 3 exécutions l'atteint. Règle d'adoption : gain sur l'indicateur visé, aucun garde-fou en recul, une seule mesure sur le jeu de test après mise au point sur le jeu dev | Moyenne des exécutions ; seuils Ragas | Variabilité du LLM ; Ragas ne mesure pas l'exactitude et a des trous (21–24/30 notées en precision) | — |
| D10 | 04/12/2026 | Le **choix du modèle générateur** est une phase dédiée (1 bis), **après** le filtre temporel, et non une variable de l'A/B de la phase 1. Avant de comparer : juge Ragas figé sur un modèle distinct (aujourd'hui le juge est le générateur lui-même), baseline rejugée à partir des réponses archivées. Candidats : `mistral-small`, `mistral-medium-3.5`, `mistral-large-4`, `deepseek-v4-1-flash` (modèles tiers servis par Mistral, visibles via `/v1/models`). Critères : contrôle sans juge, coût, latence ; conditions d'hébergement des modèles tiers à vérifier (rapport §4.2) | Changer de modèle dans l'A/B de la phase 1 | Un seul changement à la fois ; en v1, `mistral-medium` n'avait pas réduit le sur-refus ; le problème mesuré est d'abord l'absence de date et d'événements pertinents dans le contexte | + 1 phase ; quelques dizaines de centimes d'API |
| D11 | 04/12/2026 | Phase 1 : variante **F+P retenue** (filtre ville + période, **et** date du jour + période demandée écrites dans le prompt ; `DEFAULT_DATE_IN_PROMPT = True`). Décidé sur le jeu dev uniquement (section 4.1), en lisant la pire des 3 exécutions : 20 attendus cités contre 12, 14/18 questions contre 10, 0 refus à tort contre 4. Prochaine étape : **une seule** mesure sur le jeu de test (3 exécutions) | F seul (filtre sans date dans le prompt) | F+P l'emporte sur tous les indicateurs exacts, sans recul de garde-fou ; le refus « manqué » de Metz est une réponse honnête mal comptée par l'instrument | 6 exécutions dev ; coût à relever sur la console |
| D12 | 04/12/2026 | **Instrument corrigé** (contrôle sans juge v3) : ligatures « œ » / « æ » écrites « oe » / « ae » avant comparaison des titres. Découvert à la relecture des verdicts de la phase 1 sur le test (Sedan). Recalcul hors ligne des 15 archives (`05-recheck_runs.py`) : seule cette question change ; aucune exécution de la baseline (dev ou test) ne change | Laisser le bug | Correction objective, appliquée à toutes les versions ; même démarche que D8 | 0 € |
| D13 | 04/12/2026 | **Phase 1 adoptée** (filtre ville + période, date du jour et période dans le prompt) après sa mesure unique sur le jeu de test : 9 seuils D9 mesurables atteints sur 10, dont B1 (13/13 datées, 7/7 relatives) et B2 (0 refus à tort) ; garde-fous tenus (faithfulness 0.85, de justesse). **Écart assumé** : B3 hors périmètre 3/4 sur 1 exécution (météo : refus explicite suivi d'événements réels), renvoyé en phase 2 ; l'instrument n'est pas modifié pour ce cas. B7 à relever | Rejeter la phase 1 au nom de la règle d'adoption (un garde-fou en recul) ; redéfinir le refus pour faire passer B3 | Le recul porte sur 1 question dans 1 exécution sur 3, sans invention ni fuite, alors que B1 et B2 passent de l'échec au seuil ; redéfinir le refus après avoir vu le test serait déplacer le seuil | Phase 2 : traiter le cas « refus + suggestions » (mise au point sur dev) |
| D14 | 04/12/2026 | Phase 1 bis, **juge Ragas figé = Mistral Large 3** (`mistral-large-2512`, température 0), distinct des 4 générateurs candidats ; **versions datées** au lieu des alias « -latest » (générateur par défaut `mistral-small-2603`, alias de `mistral-small-latest` au 04/12). Pilotes de rejugement sur la même archive dev (`dev_20261204-142505`, 22 questions) : **GLM-5.3** 31 min, 858 159 tokens dont 538 005 de sortie (raisonnement), ~2,4 €, faithfulness notée 18/22 → écarté ; **Large 4** raisonne toujours (raisonnement non désactivable, 160 tokens pour « 17 × 23 ») → écarté comme juge, reste candidat ; **Large 3** 20 min, 377 867 tokens dont 43 024 de sortie, ~0,21 €, 22/22 notées. Les juges divergent sur les mêmes réponses (faithfulness moyenne : small 0.80, GLM 0.90, Large 3 0.73) : les notes Ragas ne sont comparables qu'à juge constant, et le seuil faithfulness ≥ 0.85 (D9, calibré avec le juge small) devra être relu avec la baseline rejugée. **Périmètre minimal** (budget : 2,94 € dépensés sur 10 €) : rejuger seulement baseline v1 dev et phase 1 F+P dev ; 3 nouveaux candidats × 3 exécutions dev ; jeu de test rejugé plus tard si nécessaire | GLM-5.3 (tiers, neutre) ; Large 4 en `reasoning_effort=low` ; tout rejuger en relevant le plafond | Un juge doit être stable, rapide et peu cher : les modèles à raisonnement multiplient les tokens par appel, et Ragas fait des centaines d'appels par exécution | ~2,6 € pour les pilotes ; ~3,5 € prévus pour la phase 1 bis |
| D15 | 04/12/2026 | **Générateur conservé : `mistral-small-2603`** (phase 1 bis, section 4.2). Aucun candidat ne passe la règle d'adoption D9 : deepseek et large-4 citent un peu plus d'événements (+3 à +4 sur 39, dans la variabilité) mais leurs refus corrects tombent à 1/4 (« refus + suggestions ») ; large-4 est 10 fois plus lent ; medium n'apporte pas de gain. La mesure de la phase 1 sur le jeu de test reste donc valable (pas de nouvelle mesure). deepseek reste une piste à réévaluer après la phase 2 si le comportement « refus + suggestions » est jugé acceptable (et après vérification des conditions d'hébergement d'un modèle tiers en préversion) | `deepseek-v4-1-flash` (meilleur en citations) ; `mistral-medium-3.5` ; `mistral-large-4` | Gain non significatif sur 22 questions, garde-fou B3 en recul, modèle le moins cher et servi directement par Mistral | Pas de dépense supplémentaire sur le jeu de test |
| D16 | 05/12/2026 | Phase 2 : **consigne `refus-net-2` adoptée** (`DEFAULT_PROMPT_VERSION`) : contexte déclaré filtré sur ville et période, refus net en une phrase sans alternative. Décidée sur le jeu dev (section 4.3) **en s'écartant du critère fixé avant l'essai** (« 0 refus à tort ») : le seul refus compté à tort est, à la relecture, un refus fidèle au contexte (« gratuit » absent des extraits), là où la v1 affirmait une propriété non étayée. Le critère D9 du jeu de test (refus à tort ≤ 1) est inchangé ; la mesure unique sur le test tranchera | Garder `v1` ; `refus-net` ; `refus-net-exhaustif` ; option B « alternatives dans le périmètre » | Refus corrects 4/4 à chaque exécution, citations au niveau de la v1, suppression d'une affirmation non étayée ; mise au point sans Ragas | ~0,25 € pour 25 exécutions dev |
| D17 | 05/12/2026 | **Phase 2 adoptée** après sa mesure unique sur le jeu de test : B3 hors périmètre 4/4 aux 3 exécutions (écart D13 corrigé), tous les seuils sans juge atteints. Écarts consignés : faithfulness Ragas sur 30 questions en recul (0.59–0.65 contre 0.73–0.81, juge Large 3), dû à la notation 0 des refus courts ; sans recul sur les 22 questions avec réponse (0.75–0.81 contre 0.72–0.81) ; un vrai refus à tort (Tinqueux, titre trompeur), 2 citations de moins que la phase 1. Renvoyés en phase 3 : titres trompeurs et découpage qui sépare le titre de la description (cas « gratuit » du jeu dev) | Garder la phase 1 (0 refus à tort, 35 citations, mais écart B3 ouvert) | Le refus d'inventer est la promesse du produit (B3, Must) ; les reculs sont faibles et expliqués | ~1,75 $ de juge |
| D18 | 05/12/2026 | **Phase 3 coupée** (Could) ; passage direct à la phase 4. Problèmes renvoyés aux perspectives du rapport : titres trompeurs (Tinqueux), découpage qui sépare titre et description (cas « gratuit »), 9 événements attendus du jeu de test absents du contexte | Faire la phase 3 avant la démo | Règle MoSCoW du cadrage (première phase coupée en cas de retard) ; la démo (Should) rend le projet visible et libère du temps pour le rapport, la carte mentale et le site | — |
| D19 | 05/12/2026 | **Démo sur Hugging Face Spaces (SDK Docker)**, même image que l'API ; page web statique servie par FastAPI (`/`) ; corpus construit au démarrage puis rafraîchi périodiquement **dans l'application** (B6) ; limites d'usage en mémoire (20 questions par IP et par heure, 300 par jour, 300 caractères) en plus du plafond de la console Mistral (B7) ; mentions AI Act art. 50, Licence Ouverte v1.0 (OpenAgenda), vie privée (questions non conservées, pas de journal d'accès). Vérifié en local : image lancée sans données, corpus construit en 45 s (670 événements), 4e question refusée (429) avec une limite à 3 | Google Cloud Run (carte bancaire, configuration plus lourde) ; Render gratuit (512 Mo, insuffisant pour MiniLM et torch) ; rafraîchissement par GitHub Actions | Offre gratuite suffisante (16 Go de RAM), secrets gérés, URL stable pour le portfolio ; une seule pièce à maintenir. Limite : mise en veille après 48 h sans visite (réveil 1 à 2 min) ; image de 6,3 Go (torch avec CUDA), optimisable | Hébergement 0 € ; coût par question ≈ 0,001 € (génération seule) |
| D20 | 12/12/2026 | **D19 révisée : démo sur Streamlit Community Cloud** (`demo/streamlit_app.py`). À la création du Space, Hugging Face marque les SDK Docker **et** Gradio comme payants pour ce compte. La page Streamlit appelle la même `answer_question()` (système mesuré inchangé) et réutilise le rafraîchissement du corpus (24 h) et les limites d'usage, déplacées dans `app/core/limits.py` (sans FastAPI) pour être partagées avec l'API. Dépendances dédiées (`demo/requirements.txt`, torch CPU). Workflow et fichiers du Space supprimés. Vérifié en local dans un environnement neuf : installation en 50 s (1,9 Go), corpus construit (699 événements), 1,45 Go de mémoire, vraie question sur Nancy ce week-end correctement traitée ; tests AppTest (mentions, réponse et sources, limite atteinte) | Hugging Face PRO (≈ 9 $/mois) ; Google Cloud Run (carte bancaire, démarrage à froid lent) ; Render/Koyeb gratuits (512 Mo, insuffisant) | Gratuit sans carte bancaire, déploiement depuis le dépôt GitHub public, ≈ 2,7 Go de RAM annoncés (chiffre du forum, non officiel). Limites : mise en veille après ≈ 12 h sans visite (réveil ≈ 1 min avec reconstruction du corpus) ; l'API REST n'est pas publiée (reste disponible avec Docker) | Hébergement 0 € ; coût par question inchangé |
| D21 | 17/12/2026 | **Index de la démo préconstruit par GitHub Actions** (révise D19 sur ce point). Constat en ligne le 17/12 : le corpus « à venir » est passé de 699 à **3 851 événements** (6 581 extraits) depuis l'apparition des agendas de billetterie Fnac Spectacles (1 548) et Seeticket (477) ; construire l'index au démarrage a fait brider le processeur par Streamlit, page bloquée plus de 7 min. Désormais : workflow quotidien `demo_index.yml` → release `demo-index` (index.faiss, index.pkl, manifeste avec sha256) ; la démo télécharge l'index (≈ 15 Mo, ≈ 1 s en local), vérifie les empreintes et le modèle d'embedding, regarde toutes les 6 h s'il y en a un plus récent ; repli sur la construction sur place si la release est inaccessible. Vérifié en local : index réel construit par le script (3 851 événements, 36 s), servi par HTTP, chargé par l'application, question sur Metz traitée ; 7 tests ajoutés | Exclure les billetteries (corpus ≈ 1 800, ne règle pas la croissance, décision de périmètre à part) ; construire au démarrage en arrière-plan (page inutilisable plusieurs minutes) | Démarrage rapide et sans calcul lourd ; système mesuré inchangé (même chaîne, même modèle) ; GitHub Actions gratuit pour un dépôt public. Limites : les déclenchements planifiés ne tournent que depuis `main` (publication manuelle d'ici la release 2.0.0) ; GitHub désactive les workflows planifiés après 60 jours sans activité du dépôt ; `index.pkl` est un pickle, accepté car il ne vient que de la release de ce dépôt | 0 € |
| D22 | 17/12/2026 | **Billetteries conservées dans le corpus de la démo** (Fnac Spectacles : 1 548 événements, Seeticket : 477, apparues dans Open Agenda entre le 12 et le 17/12). Assumé comme **limite** du rapport : le corpus en ligne (3 851 événements) n'est plus celui des jeux mesurés (snapshots figés du 24/09 et du 04/12, sans ces sources) ; doublons entre billetterie et agenda de la salle (« LEON SATACHE » et « Léon Satache – Un (d)étonnant Noël » à Nancy, « Céleste » à Metz) qui occupent des places parmi les 10 extraits (exposition Cattelan remontée mais non citée pour « expositions à Metz ») ; quelques fiches à date fictive (« CIS DE CHAMPAGNE », 01/01/2032) | Exclure les deux agendas (liste d'exclusion de `app/data/preprocessing.py`) : corpus proche du corpus mesuré, sans doublons | Garder une offre de concerts et de spectacles plus complète. Piste pour la suite : dédoublonner par titre normalisé, date et ville plutôt qu'exclure | 0 € |

## 6. Risques suivis

| Risque | Probabilité | Impact | Parade | Statut |
|---|---|---|---|---|
| Limite de débit de l'API Mistral (429 déjà rencontrés en v1) | élevée | ralentit les évaluations | `max_workers` bas, relances, évaluations groupées | ouvert |
| Variabilité du juge Ragas | certaine | conclusions fragiles | 3 exécutions + contrôle sans juge | ouvert |
| Corpus qui périme (événements à venir uniquement) | certaine | démo périmée | snapshot figé pour l'évaluation, reconstruction planifiée pour la démo | ouvert |
| Retard sur le reste du portfolio (carte mentale, site) | moyenne | livrable OC incomplet | jalons ci-dessus, phase 3 coupable en premier si retard | ouvert |
