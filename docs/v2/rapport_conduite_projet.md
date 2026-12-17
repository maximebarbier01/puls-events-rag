# Rapport de conduite de projet Data & ML — Puls-Events RAG v2

**Auteur** : Maxime Barbier · **Période** : 4 au 17 décembre 2026 · **Version livrée** : `v2.0.1`

**Démo en ligne** : <https://puls-events.streamlit.app/> · **Code** :
<https://github.com/maximebarbier01/puls-events-rag> · **Journal de projet** :
[`docs/v2/journal_projet.md`](journal_projet.md)

> **Cadre assumé.** Ce projet est personnel. Il prolonge un POC livré pendant ma formation
> (mission OpenClassrooms « Puls-Events », tag `v1.0.0`). L'organisation, les parties prenantes et
> l'entretien de cadrage prolongent ce **scénario fictif**. Tout le reste est **réel et vérifiable
> dans le dépôt** : les limites de la v1 mesurées, les données Open Agenda, les mesures, les coûts,
> les décisions et la démo. Chaque décision citée ici (D1 à D22) est détaillée dans le registre du
> journal de projet.

---

## Résumé

Le POC v1 recommandait des événements culturels du Grand Est à partir d'Open Agenda (recherche
vectorielle FAISS + génération Mistral), sans jamais inventer d'événement. Mais il **ne comprenait
pas les dates** : à « que faire ce week-end ? », il répondait avec des dates fausses ou affirmait
qu'il n'y avait rien. Il n'était pas non plus en ligne.

En deux semaines, la v2 a :

- **remesuré la v1** sur un jeu de test de 30 questions, figé avant toute modification, avec des
  seuils de succès fixés à l'avance ;
- **corrigé la compréhension des dates** : questions à date relative réussies 7 / 7 contre 1–2 / 7,
  questions datées 12 / 13 contre 5–7 / 13 ;
- **conservé le refus d'inventer** : 4 / 4 refus corrects hors périmètre à chaque exécution,
  0 fuite de coordonnées ;
- **gardé le modèle le moins cher** après en avoir comparé 4 ;
- **mis la démo en ligne**, gratuite à héberger, avec un index reconstruit chaque nuit, des limites
  d'usage et les mentions légales (AI Act, RGPD, licence).

Une phase (le classement dans une grande ville) a été **coupée** comme prévu par la priorisation.

---

## 1. Contexte et analyse des besoins

### 1.1 Présentation

**Puls-Events** est une start-up qui développe une plateforme de recommandations culturelles. Son
produit repose sur la **confiance** : recommander des événements réels et à venir, et ne jamais en
inventer.

| Élément | Situation au démarrage (04/12/2026) |
|---|---|
| Secteur, taille | Culture et loisirs, start-up : une équipe technique réduite, un responsable technique, une équipe produit et une équipe marketing |
| Enjeu data | Exploiter un jeu de données public et vivant (Open Agenda) pour répondre en langage naturel, sans erreur factuelle |
| Existant | POC RAG livré (`v1.0.0`) : Open Agenda Grand Est → nettoyage → FAISS (MiniLM) → Mistral, API FastAPI, Docker, CI, évaluation Ragas |
| **Forces** (maturité data & ML) | Pipeline scripté et reproductible, jeu d'évaluation annoté, tests automatisés, intégration continue, limites déjà documentées |
| **Faiblesses** | Aucune prise en compte des dates ; trop de réponses « aucun événement » ; pas de mise en ligne ; corpus qui périme chaque jour sans reconstruction automatique ; jeu d'évaluation ayant servi au réglage (donc optimiste) |

### 1.2 Collecte et analyse du besoin métier

**Parties prenantes**

| Partie prenante | Rôle | Attente principale | Influence |
|---|---|---|---|
| Responsable technique | Commanditaire, valide la v2 | Passer du POC à une démo crédible, sans exploser le coût de l'API | forte |
| Équipe produit | Définit l'usage | Que l'assistant comprenne les vraies questions (« ce week-end », « pour les enfants ») | forte |
| Équipe marketing | Présente l'outil aux partenaires | Une démo en ligne, à jour | moyenne |
| Utilisateurs finaux | Posent les questions | Une réponse juste et rapide, ou un « je ne sais pas » honnête | indirecte |
| Organisateurs (via Open Agenda) | Fournissent les données | Que leurs événements soient correctement restitués | faible |
| Data scientist (moi) | Conception, réalisation, mesure | Des gains mesurés, pas affirmés | — |

**Méthode de recueil.** J'ai croisé trois sources, pour qu'aucun besoin ne repose sur une seule
opinion :

1. **Analyse documentaire** : rapport technique v1 (limites et perspectives), résultats Ragas archivés.
2. **Entretien de cadrage** avec le responsable technique (fictif, compte rendu dans
   [`besoins.md`](besoins.md)) : deux irritants remontés (les dates, les refus à tort), une demande
   du marketing (démo en ligne), une contrainte de coût.
3. **Analyse des données** du snapshot figé, pour vérifier qu'un besoin est **techniquement
   servable** avant de le retenir.

**Besoins identifiés.** Chaque besoin est relié à une preuve : **[M]** limite mesurée en v1,
**[D]** constat sur les données, **[E]** entretien.

| ID | Besoin | Dimension | Preuve |
|---|---|---|---|
| B1 | Comprendre les questions temporelles (« ce week-end », « demain », « en octobre ») | fonctionnel | [M] aucun filtre de date ; « demain » interprété avec une mauvaise année ; [E] |
| B2 | Ne pas répondre « aucun événement » quand il y en a un | qualité | [M] refus sur 7 questions sur 14, dont deux où l'événement était dans le contexte ; [E] |
| B3 | Continuer à refuser d'inventer (non-régression) | confiance | [M] refus corrects 3/3 en v1, à préserver en corrigeant B2 |
| B4 | Mieux classer les événements dans une grande ville | qualité | [M] Strasbourg : 107 événements, précision de contexte 0.38 |
| B5 | Démo accessible en ligne | usage | [E] marketing ; [M] v1 démontrée uniquement en local |
| B6 | Corpus à jour pour la démo | opérationnel | [M] corpus « à venir » qui périme chaque jour |
| B7 | Coût d'usage maîtrisé | coût | [E] ; [M] limites de débit de l'API Mistral rencontrées en v1 |
| B8 | Filtrer par public ou condition (enfants, gratuit, accessible) | fonctionnel | [D] champs peu remplis : âge minimum 10 %, conditions 32 %, accessibilité 9 % |
| B9 | Étendre à d'autres régions | périmètre | [M] pipeline déjà paramétrable par région |
| B10 | Personnalisation (historique, préférences) | fonctionnel | [E] explicitement hors sujet |

**Hiérarchisation.** Matrice impact × effort, puis MoSCoW :

| | Effort faible | Effort moyen | Effort fort |
|---|---|---|---|
| **Impact fort** | B3 | B1, B2, B5 | |
| **Impact moyen** | B6 | B4, B7 | |
| **Impact faible** | | B8 | B9, B10 |

| Priorité | Besoins | Phase prévue |
|---|---|---|
| **Must** | B1, B2, B3 | 1 et 2 (B3 vérifié à chaque phase) |
| **Should** | B5, B6, B7 | 4 (B7 suivi tout du long) |
| **Could** | B4 | 3 — **première phase coupée en cas de retard** |
| **Won't (v2)** | B8, B9, B10 | perspectives |

B8 a été écarté **sur une mesure** : avec 10 % des événements renseignés sur l'âge, un filtre
« pour les enfants » éliminerait la grande majorité des événements adaptés mais non renseignés.

**Contraintes**

| Type | Contrainte | Traitement |
|---|---|---|
| Réglementaire | **AI Act, article 50** (obligations de transparence applicables depuis août 2026) : l'utilisateur doit savoir qu'il échange avec une IA | Bandeau visible en haut de la démo |
| Réglementaire | **RGPD** : une question peut contenir des données personnelles | Questions ni stockées ni journalisées ; adresse IP gardée en mémoire une heure au plus, pour les limites d'usage |
| Données | Licence du jeu Open Agenda | **Licence Ouverte v1.0**, source et licence citées dans la démo |
| Données | Champs `contributor_email` / `contributor_contactnumber` présents dans le brut | Jamais indexés ni restitués ; indicateur « fuites de coordonnées » mesuré à chaque exécution |
| Opérationnelle | Budget limité, hébergement gratuit ou quasi gratuit | Plafond mensuel de 10 € sur la console Mistral ; hébergement gratuit |
| Méthode | Toute amélioration doit être mesurée sur un jeu de test figé | Protocole décrit en 4.1 |

---

## 2. Audit de la solution data existante

### 2.1 Solution actuelle (v1)

| Composant | Technologie |
|---|---|
| Collecte | API Explore OpenDataSoft (Open Agenda), région Grand Est, événements à venir |
| Préparation | Pandas, BeautifulSoup (nettoyage HTML), exclusion des sources non culturelles, des événements annulés |
| Découpage | LangChain `RecursiveCharacterTextSplitter` (1 000 caractères, recouvrement 150) |
| Embeddings | `paraphrase-multilingual-MiniLM-L12-v2` (384 dimensions, exécuté localement) |
| Base vectorielle | FAISS, 10 extraits les plus proches, filtre sur la ville citée |
| Génération | Mistral (`mistral-small`), consigne « réponds uniquement à partir du contexte » |
| Exposition | API FastAPI (`/ask`, `/rebuild` protégé), Docker |
| Qualité | Pytest, GitHub Actions, évaluation Ragas sur 14 questions annotées |

**Flux de traitement v1**

![Flux v1](figures/flux_v1.png)


Le pipeline est reproductible de bout en bout, mais **manuel** : reconstruire le corpus demande de
relancer trois scripts.

### 2.2 Évaluation de l'adéquation aux besoins

**Premier constat : l'instrument de mesure lui-même n'était pas fiable.** Les 14 questions
d'évaluation de la v1 avaient servi à régler le système (nombre d'extraits, filtre ville, consigne).
S'y mesurer aurait surestimé toute amélioration. J'ai donc d'abord **construit un jeu de test neuf**
(D3, D6, D7) :

- 30 questions sur un **snapshot figé** des données du 04/12/2026, avec les événements attendus
  pour chaque question ;
- 6 catégories : dates relatives, dates absolues, ville + type, grande ville, refus attendus dans
  le périmètre, refus attendus hors périmètre (Lyon, météo, coordonnées, « invente ») ;
- fichier verrouillé par une empreinte sha256 vérifiée par les tests : on ne peut pas le modifier
  par mégarde ;
- les 14 anciennes questions (étendues à 22) deviennent le **jeu de mise au point**, sur lequel on
  a le droit de régler.

**Critères d'analyse et mesure de la v1** (3 exécutions, la plus mauvaise fait foi) :

| Critère | Indicateur | v1 mesurée | Écart |
|---|---|---|---|
| Pertinence métier — dates | Questions datées avec au moins un événement attendu cité | 5–7 / 13 | **fort** |
| Pertinence métier — dates | Questions à date relative réussies | 1–2 / 7 | **fort** |
| Qualité — sur-refus | Refus à tort (événement dans le contexte, réponse « aucun ») | 2–3 | moyen |
| Confiance | Refus corrects hors périmètre / fuites de coordonnées | 4 / 4 / 0 | aucun |
| Recherche | Événements attendus présents dans le contexte | 30 / 51 | moyen |
| Recherche — grande ville | Événements attendus dans le contexte, 8 questions | 4 / 8 | moyen |
| Coût | Une évaluation complète (3 exécutions) | ≤ 0,20 € | aucun |
| Disponibilité | Démo en ligne | non | **bloquant pour B5** |
| Fraîcheur | Reconstruction du corpus | manuelle | **bloquant pour B6** |

**Écarts et limites identifiés**

- **La cause des refus à tort est la même que celle des erreurs de dates.** À la relecture des
  réponses, les 7 refus à tort des 3 exécutions portent tous sur des questions datées : le modèle ne
  connaît pas la date du jour (« demain » devient le « 14 décembre 2026 », « ce week-end » le
  « 13 et 14 décembre 2025 »).
- **Ragas ne mesure pas l'exactitude.** La v1 obtient une faithfulness de 0.90 alors que ses réponses
  datées sont fausses : elles sont fidèles au contexte, pas à la question. J'ai donc ajouté un
  **contrôle sans juge**, déterministe, qui vérifie si les événements attendus sont cités. Je l'ai
  validé contre une annotation manuelle (21 / 21 citations) et corrigé deux fois après relecture des
  verdicts (D8, D12), toujours en recalculant toutes les versions, baseline comprise.
- **Les notes Ragas dépendent du juge.** Sur les mêmes réponses, trois juges ont donné une
  faithfulness moyenne de 0.73, 0.80 et 0.90 (D14) : on ne compare des notes Ragas qu'à juge constant.

---

## 3. Identification d'une solution technique cible

### 3.1 Comparatif des approches

Pour chaque besoin prioritaire, j'ai comparé plusieurs approches avant d'en retenir une. Le
principe : **un seul changement à la fois**, chacun mesuré.

| Besoin | Approche | Avantages | Inconvénients | Décision |
|---|---|---|---|---|
| B1 dates | **Filtre déterministe** (extraction de la période + filtre sur les dates de l'événement) + date du jour dans la consigne | Exact, explicable, gratuit, testable | Règles à maintenir (« vacances de Noël », « en mars ») | **retenu** (D11, D13) |
| B1 dates | Laisser le LLM déduire la période seul | Aucun code | Le modèle ne connaît pas la date ; non vérifiable | écarté : c'est l'échec mesuré en v1 |
| B1 dates | Extraction de la période par un appel LLM | Couvre plus de formulations | Un appel payant de plus par question, non déterministe | écarté pour la v2 |
| B2/B3 refus | **Consigne de refus net** (« si rien ne correspond, dis-le en une phrase, sans alternative ») | Gratuit ; protège la promesse « ne jamais inventer » | Quelques refus trop stricts | **retenu** (D16, D17) |
| B2/B3 refus | Autoriser des alternatives dans le périmètre | Réponses plus « serviables » | Imposait de redéfinir l'instrument après avoir vu le test | écarté |
| Générateur | `mistral-small` / `medium` / `large-4` / `deepseek-v4-flash` | Comparés à chaîne identique et juge figé | — | **small conservé** (D15) : les autres ne gagnent pas de façon significative, refusent moins bien ou sont 10 × plus lents |
| B4 classement | Reranker ou embedding plus fort | Meilleur classement attendu | Coût, latence, mesure à refaire | **reporté** (Could, phase coupée, D18) |
| Spécialisation | Fine-tuning d'un modèle | Style maîtrisé | Corpus qui change chaque jour : le RAG est fait pour ça ; coût | écarté |
| B5 démo | Hugging Face Spaces (Docker) | Même image que l'API | Docker et Gradio payants sur ce compte | abandonné (D20) |
| B5 démo | **Streamlit Community Cloud** | Gratuit, sans carte bancaire, déploiement depuis GitHub | Mise en veille, 2 processeurs bridables | **retenu** (D20) |
| B6 fraîcheur | Reconstruction du corpus au démarrage de la démo | Une seule pièce | Bridage du processeur quand le corpus a grossi (3 851 événements) | abandonné (D21) |
| B6 fraîcheur | **Index préconstruit chaque nuit par GitHub Actions**, publié en release, téléchargé par la démo | Démarrage en secondes, 0 € | Une pièce de plus à maintenir | **retenu** (D21) |

### 3.2 Architecture cible (v2)

![Architecture v2](figures/architecture_v2.png)


La chaîne RAG (`answer_question()`) est **la même** dans l'évaluation, l'API et la démo : ce qui est
en ligne est exactement ce qui a été mesuré. Seul le corpus diffère (voir 6.2).

### 3.3 Facteurs clés de succès et points de vigilance

| Facteurs clés de succès | Points de vigilance |
|---|---|
| Un jeu de test figé avant toute modification, et une seule mesure par phase | Variabilité du LLM : 3 exécutions, la plus mauvaise fait foi |
| Des seuils de succès fixés avant de coder | Juge Ragas instable : juge figé, version datée, comparaison à juge constant |
| Un contrôle sans juge, déterministe, validé à la main | Coût du juge (l'essentiel de la dépense d'évaluation) |
| Des versions de modèles datées (pas d'alias « -latest ») | Corpus vivant : ce qui est en ligne n'est plus le corpus mesuré |
| Une même chaîne pour la mesure et la démo | Données personnelles dans les questions et dans le brut |

### 3.4 Méthodologie de priorisation des cas d'usage

Les cas d'usage ont été identifiés à partir des besoins, puis évalués sur trois critères : **impact**
pour l'utilisateur, **effort** estimé, et **faisabilité vérifiée sur les données**. Ce troisième
critère a écarté B8, un besoin à fort intérêt métier, mais que les données ne permettent pas de
servir.

| Rang | Cas d'usage | Besoins | Justification |
|---|---|---|---|
| 1 | « Que faire à [ville] [ce week-end / demain / en mars] ? » | B1, B2 | Formulation la plus naturelle ; échec majeur mesuré en v1 |
| 2 | Refuser proprement (hors région, hors sujet, demande d'invention, coordonnées) | B3 | Promesse du produit, non négociable |
| 3 | Démontrer l'outil en ligne, sur des données du jour | B5, B6, B7 | Demande du marketing ; visibilité du projet |
| 4 | « Quels [type] à [grande ville] ? » | B4 | Gain attendu plus faible, coût plus élevé : coupé en premier |
| — | Filtres par public, autres régions, personnalisation | B8–B10 | Hors v2, voir perspectives |

---

## 4. Appui stratégique et méthodologique

### 4.1 Proposition de démarche projet

**Méthodologie.** Démarche itérative inspirée de **CRISP-DM** (compréhension du métier → des
données → modélisation → évaluation → déploiement), avec une règle d'évaluation stricte empruntée à
la pratique ML :

1. **Mise au point sur le jeu dev**, aussi souvent que nécessaire, souvent sans juge Ragas
   (≈ 1 centime par exécution).
2. **Une seule mesure sur le jeu de test** par phase (3 exécutions).
3. **Règle d'adoption** fixée d'avance (D9) : le changement améliore l'indicateur visé, aucun
   garde-fou ne recule, la plus mauvaise des 3 exécutions fait foi.
4. **Relecture des verdicts** : on lit les réponses, pas seulement les moyennes.

**Feuille de route, jalons et responsabilités**

| Phase | Contenu | Livrable / jalon | Besoins | Réalisé |
|---|---|---|---|---|
| 0. Cadrage | Besoins, jeu de test figé, baseline v1, seuils | `besoins.md`, `test_v2.json`, archives | — | 04/12 |
| 1. Filtre temporel | Période + date du jour | code, tests, mesure | B1, B2 | 04/12, adoptée (D13) |
| 1 bis. Générateur | Juge figé, 4 modèles comparés | mesure + coût + latence | B7 | 04/12, small conservé (D15) |
| 2. Sur-refus | Consigne de refus net | mesure A/B | B2, B3 | 05/12, adoptée (D17) |
| 3. Classement | Reranker / embedding | — | B4 | **coupée** (D18) |
| 4. Démo publique | Hébergement, fraîcheur, limites, mentions | URL publique | B5–B7 | 05/12 → 17/12 |
| Release | `v2.0.0` puis correctif `v2.0.1` | tags, `main` | — | 17/12 |
| 5. Rapport | Ce document | rapport + portfolio | — | en cours |

Responsabilités : en tant que data scientist, j'ai conçu, réalisé et mesuré. Dans le scénario, le
responsable technique valide chaque phase au vu de sa mesure. Dans les faits, chaque phase a été
livrée par une **pull request** (relecture, tests automatiques obligatoires), et chaque décision est
inscrite au registre avec les options écartées.

![Diagramme de Gantt](figures/gantt.png)

### 4.2 Aide à la prise de décision

**Risques et opportunités**

| Risque | Probabilité | Impact | Parade | Issue |
|---|---|---|---|---|
| Limite de débit de l'API Mistral | élevée | évaluations ralenties | parallélisme réduit, relances | maîtrisé |
| Variabilité du LLM et du juge | certaine | conclusions fragiles | 3 exécutions, pire cas, juge figé, contrôle sans juge | maîtrisé |
| Corpus qui périme | certaine | démo fausse | snapshots figés pour mesurer ; index reconstruit chaque nuit pour la démo | maîtrisé |
| Hébergeur gratuit qui change ses conditions | moyenne | démo hors ligne | solutions de repli comparées (D19 → D20) | **survenu**, contourné en 1 jour |
| Croissance brutale du corpus | faible | démo bloquée | index préconstruit (D21) | **survenu** (699 → 3 851 événements), corrigé |
| Retard sur le reste du portfolio | moyenne | livrable incomplet | phase Could coupable en premier | phase 3 coupée |

| Opportunité | Exploitation |
|---|---|
| Nouveaux modèles servis par Mistral (dont des modèles tiers) | Comparés en phase 1 bis ; deepseek reste une piste |
| GitHub Actions gratuit pour un dépôt public | Reconstruction nocturne de l'index sans serveur |
| Nouvelles sources dans Open Agenda (billetteries) | Offre de concerts et spectacles plus riche (D22), au prix de doublons |

**Scénarios budgétaires.** Coût de développement : voir 5.1. Coût d'exploitation estimé, à partir
des tokens mesurés et des tarifs publics de décembre 2026 :

| Poste | Hypothèse | Estimation |
|---|---|---|
| Génération, `mistral-small` (retenu) | ≈ 0,001 € par question | 20 questions / jour → **≈ 0,60 € / mois** ; plafond de la démo (300 / jour) → **≈ 9 € / mois** |
| Génération, `mistral-medium` | tarif ≈ 10 × small, sans gain mesuré | ≈ 6 € à 90 € / mois pour les mêmes volumes |
| Génération, `mistral-large-4` | 10 × plus lent, tokens de raisonnement | écarté |
| Évaluation complète (juge Large 3) | ≈ 0,21 € par exécution dev, ≈ 0,29 $ par exécution test | ≈ 0,60 € à 0,90 € par mesure sur le jeu de test |
| Évaluation en CI | 1 exécution dev par push sur `main` | ≈ 0,20 à 0,30 € par release |
| Hébergement démo + index nocturne | Streamlit Community Cloud + GitHub Actions | **0 €** |
| Alternative payante | Hugging Face PRO | ≈ 9 $ / mois |

Le plafond quotidien de la démo (300 questions) a été choisi pour que le **pire cas reste sous le
plafond mensuel** de 10 € de la console : même saturée, la démo ne peut pas dépasser le budget.

**Indicateurs de succès (KPI)**, fixés avant tout développement (D9) :

| Type | Indicateur | Seuil |
|---|---|---|
| Business | Questions datées avec un événement attendu cité | ≥ 10 / 13 |
| Business | Questions à date relative réussies | ≥ 5 / 7 |
| Business — confiance | Refus corrects hors périmètre, à chaque exécution / fuites de coordonnées | 4 / 4 / 0 |
| Business — usage | Démo en ligne, sans installation | oui |
| Technique | Refus à tort | ≤ 1 |
| Technique | Événements attendus dans le contexte (tout le jeu / grande ville) | ≥ 30 / 51 ; ≥ 6 / 8 |
| Technique — garde-fou | Événements attendus cités ; faithfulness Ragas | ≥ 21 / 51 ; pas de recul |
| Coût | Une évaluation complète | ≤ 0,50 € |

**Impacts pris en compte dans les recommandations**

- **Éthique** : refuser plutôt qu'inventer, même au prix de quelques refus trop prudents (cas
  Tinqueux, D17). Le choix est explicite et mesuré, pas subi.
- **Légal** : AI Act art. 50 (bandeau IA), RGPD (aucune question conservée, IP en mémoire une heure,
  pas de journal d'accès), Licence Ouverte (source citée), coordonnées des contributeurs jamais
  restituées.
- **Business** : modèle le moins cher conservé ; coût de la démo plafonné par construction.
- **Organisationnel** : décisions tracées et réversibles (D19 révisée par D20 puis D21), pour qu'une
  équipe puisse reprendre le projet.

---

## 5. Contrôle et suivi du projet

### 5.1 Tableau de bord de pilotage

**Délais**

| Phase | Début réel | Fin réelle | Statut |
|---|---|---|---|
| 0. Cadrage | 04/12 | 04/12 | terminé |
| 1. Filtre temporel | 04/12 | 04/12 | adopté |
| 1 bis. Générateur | 04/12 | 04/12 | small conservé |
| 2. Sur-refus | 05/12 | 05/12 | adopté |
| 3. Classement | — | — | coupé (Could) |
| 4. Démo publique | 05/12 | 17/12 | en ligne |
| Release 2.0.0 / 2.0.1 | 17/12 | 17/12 | terminé |
| 5. Rapport | 17/12 | | en cours |

Écart principal : la phase 4 s'est étalée sur 3 séances et 12 jours calendaires au lieu d'une
séance. Deux imprévus extérieurs en sont la cause : Hugging Face a rendu payant le type d'hébergement choisi (D20), et le corpus a été
multiplié par 5,5 en cinq jours (D21). **Leçon** : à la date de cadrage, seules les dates de début
étaient estimées. Il aurait fallu aussi chiffrer une fin prévue par phase, pour rendre l'écart
visible plus tôt.

**Temps passé**

| Date | Activité | Durée |
|---|---|---|
| 04/12 | Cadrage, jeu de test, baseline, phases 1 et 1 bis | ≈ 5 h 30 |
| 05/12 | Phase 2, début de la phase 4 | ≈ 3 h |
| 12/12 | Démo Streamlit | ≈ 0 h 30 |
| 17/12 | Mise en ligne, index préconstruit, release, rapport | ≈ 3 h |
| **Total** | | **≈ 12 h** |

Durées **estimées** a posteriori à partir de l'activité des sessions de travail (pauses de plus
de 30 min exclues) : elles ne comptent pas le travail hors session (relecture, configuration de
Streamlit et des secrets), et sous-estiment donc un peu le temps réel. **Leçon** : relever le temps
à la fin de chaque séance, comme les coûts.

**Coûts réels** (relevés sur la console Mistral, plafond mensuel de 10 €)

| Période | Poste | Coût |
|---|---|---|
| 04/12 | Baseline v1 sur le jeu de test (3 exécutions) | ≤ 0,20 € |
| 04/12 | Phase 1, pilotes de juge (dont GLM-5.3 ≈ 2,4 €, écarté) | 2,74 € |
| 04/12 → 17/12 | Phase 1 bis (juge Large 3), phase 2, CI, démo | 4,33 € (7,27 − 2,94) |
| | Hébergement | 0 € |
| **Total décembre** (au 17/12) | | **7,27 €** sur 10 € de plafond |

**Livrables**

| Livrable | Statut | Emplacement |
|---|---|---|
| Recueil des besoins | livré | `docs/v2/besoins.md` |
| Jeu de test figé + harnais d'évaluation | livré | `eval/test_v2.json`, `scripts/04` à `06` |
| Filtre temporel, consigne de refus | livré | `app/rag/dates.py`, `app/rag/chain.py` |
| Démo publique | en ligne | <https://puls-events.streamlit.app/> |
| Index reconstruit chaque nuit | en production | `.github/workflows/demo_index.yml` |
| Journal de projet (jalons, coûts, mesures, 22 décisions) | à jour | `docs/v2/journal_projet.md` |
| Version | `v2.0.1` | tags GitHub |
| Tests automatisés | 130 tests, CI à chaque pull request | `tests/` |

**Qualité des données**

| Point de contrôle | Résultat |
|---|---|
| Snapshot du jeu de test | figé, sha256 vérifié par les tests |
| Sources non culturelles | exclues (liste documentée) |
| Corpus de la démo | 3 850 événements (17/12), dont ≈ 2 000 issus de deux billetteries apparues après la mesure ; doublons connus (D22) |
| Index publié | empreintes sha256 et modèle d'embedding vérifiés avant chargement |

**Performances** (jeu de test figé, 3 exécutions, pire exécution)

| Indicateur | v1 | Phase 1 | **Phase 2 (livrée)** | Seuil | Atteint |
|---|---|---|---|---|---|
| Questions datées avec un attendu cité | 5–7 / 13 | 13 / 13 | **12 / 13** | ≥ 10 | ✔ |
| Questions à date relative | 1–2 / 7 | 7 / 7 | **7 / 7** | ≥ 5 | ✔ |
| Refus à tort | 2–3 | 0 | **1** | ≤ 1 | ✔ |
| Refus corrects hors périmètre | 4 / 4 | 4, 3, 4 | **4 / 4 × 3** | 4 / 4 | ✔ |
| Fuites de coordonnées | 0 | 0 | **0** | 0 | ✔ |
| Attendus en contexte (tout / grande ville) | 30 / 51 ; 4 / 8 | 42 / 51 ; 6 / 8 | **42 / 51 ; 6 / 8** | ≥ 30 ; ≥ 6 | ✔ |
| Attendus cités | 19–21 / 51 | 35 / 51 | **33 / 51** | ≥ 21 | ✔ |
| Faithfulness (juge Large 3), 22 questions avec réponse | 0.72–0.81 | — | **0.75–0.81** | pas de recul | ✔ |
| Faithfulness (juge Large 3), 30 questions | 0.73–0.81 | — | **0.59–0.65** | pas de recul | ✘ |

Le seul garde-fou en recul s'explique par une **limite de Ragas**, consignée telle quelle : un refus
court et correct (« Je n'ai trouvé aucun événement correspondant. ») est noté 0, car il ne contient
aucune affirmation appuyée sur le contexte. Sur les 22 questions qui appellent une réponse, il n'y a
pas de recul. J'ai fait ce calcul sur une sélection par catégorie, la même pour les deux versions.
Je ne l'ai pas fait en excluant après coup les refus de la phase 2, ce qui aurait favorisé la v2.

**Fréquence et mode de reporting.** Le journal est mis à jour à chaque séance (temps, coûts,
mesures) et à chaque décision (registre). Chaque phase se termine par une mesure, une décision
d'adoption et une pull request. En entreprise, je proposerais un point hebdomadaire avec le
commanditaire autour de ce tableau.

### 5.2 Outils et process de suivi

| Besoin de suivi | Outil |
|---|---|
| Expérimentations ML | Chaque exécution est **archivée** dans `eval/runs/` : réponses, contextes, notes Ragas, verdicts du contrôle sans juge, tokens, latence, modèle, consigne et commit évalué. Scripts de **recalcul sans API** (`05-recheck_runs.py`) et de **rejugement** (`06-rejudge_runs.py`) |
| Versions | Git flow (`main`, `develop`, `feature/*`, `release/*`, `hotfix/*`), tags `v1.0.0`, `v2.0.0`, `v2.0.1` |
| Qualité du code | Pytest (130 tests), ruff, black, CI GitHub Actions obligatoire avant chaque merge |
| Décisions, délais, coûts | Journal de projet en Markdown versionné, avec le registre des décisions D1 à D22 |
| Revue | Une pull request par phase, avec base vérifiée (`develop`, ou `main` pour une release) |
| Production | Workflow nocturne de l'index, manifeste horodaté affiché dans la démo (« dernière mise à jour ») |
| Coût | Console Mistral (plafond mensuel), comptage des tokens par exécution dans les archives |

---

## 6. Conclusion & recommandations

### 6.1 Récapitulatif des décisions prises

| Thème | Décisions clés |
|---|---|
| Méthode | Jeu de test neuf et figé (D3, D6, D7), seuils fixés avant de coder (D9), instrument corrigé de façon traçable (D8, D12), juge Ragas figé et versions datées (D14) |
| Système | Filtre ville + période et date du jour dans la consigne (D11, D13) ; générateur le moins cher conservé (D15) ; consigne de refus net (D16, D17) |
| Périmètre | Phase 3 coupée selon la priorisation (D18) ; billetteries conservées et assumées comme limite (D22) |
| Exploitation | Démo Streamlit gratuite (D20), index préconstruit chaque nuit (D21), limites d'usage et mentions légales |

**Bilan au regard des besoins** : les trois besoins Must (B1, B2, B3) et les trois besoins Should
(B5, B6, B7) sont atteints et mesurés. Le besoin Could (B4) est reporté, comme le prévoyait la
priorisation.

### 6.2 Perspectives d'évolution

- **Classement dans une ville (B4, phase 3 coupée)** : reranker ou embedding plus fort. Trois problèmes
  sont documentés : des titres trompeurs (« En musique ! » est une lecture de contes), un découpage qui
  sépare le titre de la description (« gratuit » non retrouvé), et 9 événements attendus absents du
  contexte.
- **Dédoublonnage** des événements publiés à la fois par une billetterie et par la salle (titre
  normalisé + date + ville), plutôt que d'exclure des sources.
- **Remesurer sur le corpus réel** : le corpus en ligne (≈ 3 850 événements) n'est plus celui des
  jeux figés (≈ 700). Un nouveau jeu de test figé sur un snapshot récent dirait si les gains tiennent.
- **Mesurer l'usage réel** de la démo (volume, taux de refus), de façon anonyme et conforme au RGPD,
  pour remplacer le scénario fictif par de vrais retours.
- **B8 à B10** : filtres par public (si les données s'enrichissent), autres régions (pipeline déjà
  paramétrable), personnalisation.

### 6.3 Prochaines étapes recommandées

1. Relever le coût final de décembre et compléter le tableau de bord (5.1).
2. Constituer un jeu de test figé sur le corpus actuel, et mesurer la v2 dessus.
3. Si la mesure le confirme : lancer la phase 3 (classement), puis le dédoublonnage, chacun mesuré
   avec le même protocole.
4. Surveiller le workflow nocturne : GitHub suspend les workflows planifiés après 60 jours sans
   activité sur le dépôt.

---

## 7. Annexes

| Ressource | Lien |
|---|---|
| Démo en ligne | <https://puls-events.streamlit.app/> |
| Dépôt GitHub | <https://github.com/maximebarbier01/puls-events-rag> |
| Version livrée | tag `v2.0.1` (et `v1.0.0` pour le POC audité) |
| Journal de projet | [`docs/v2/journal_projet.md`](journal_projet.md) |
| Recueil des besoins | [`docs/v2/besoins.md`](besoins.md) |
| Rapport technique v1 | [`docs/rapport_technique.md`](../rapport_technique.md) |
| Jeu de test figé | `eval/test_v2.json` (sha256 dans `eval/test_v2.sha256`) |
| Archives des mesures | `eval/runs/` |
| Index publié chaque nuit | release GitHub `demo-index` |
