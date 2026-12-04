# Recueil et analyse des besoins — Puls-Events RAG v2

Source de la section 1 du rapport de conduite de projet.

> **Cadre assumé.** Le projet est personnel. Les parties prenantes et l'entretien de cadrage ci-dessous
> prolongent le **scénario fictif** de la mission OpenClassrooms Puls-Events (D4 du journal). Ce qui
> n'est **pas** fictif : les limites mesurées de la v1 (rapport technique v1, section 7) et le contenu
> des données Open Agenda. Chaque besoin est relié à l'une de ces preuves. Limite à assumer : aucun
> utilisateur réel n'a validé ces besoins.

---

## 1. Contexte de l'organisation

| Élément | Situation |
|---|---|
| Organisation | Puls-Events, start-up qui développe une plateforme de recommandations culturelles personnalisées |
| Enjeu data | Recommander des événements **réels et à venir**, sans jamais en inventer : la confiance est le produit |
| Existant | POC RAG livré (tag `v1.0.0`) : Open Agenda Grand Est → FAISS (MiniLM) → Mistral, API FastAPI, Docker, CI, évaluation Ragas |
| Maturité data & ML | **Forces** : pipeline scripté et reproductible, évaluation figée, tests et CI. **Faiblesses** : pas de prise en compte des dates, réponses « aucun événement » à tort, pas de mise en ligne, corpus qui périme sans reconstruction |

## 2. Parties prenantes

| Partie prenante | Rôle dans le projet | Attente principale | Influence |
|---|---|---|---|
| Jérémy, responsable technique | Commanditaire, valide la v2 | Passer du POC à une démo crédible, sans exploser le coût de l'API | forte |
| Équipe produit | Définit l'usage | Que l'assistant comprenne les vraies questions (« ce week-end », « pour les enfants ») | forte |
| Équipe marketing | Présente l'outil aux partenaires | Une démo accessible en ligne, à jour | moyenne |
| Utilisateurs finaux (grand public Grand Est) | Posent les questions | Une réponse juste et rapide, ou un « je ne sais pas » honnête | indirecte |
| Organisateurs d'événements (via Open Agenda) | Fournissent les données | Que leurs événements soient correctement restitués | faible |
| Moi (data scientist) | Conception, réalisation, mesure | Gains mesurés, pas affirmés | — |

## 3. Méthode de recueil

1. **Analyse documentaire** : rapport technique v1 (sections 7 et 8), résultats Ragas archivés, README.
2. **Entretien de cadrage fictif avec Jérémy** (compte rendu en section 4) : priorités, contraintes de coût.
3. **Analyse des données** du snapshot figé (2 682 événements bruts, 24/09/2026) pour vérifier qu'un
   besoin est **techniquement servable** avant de le retenir (ex. : taux de remplissage des champs âge).

## 4. Compte rendu de l'entretien de cadrage (fictif)

*Participants : Jérémy (responsable technique), Maxime. Objet : suites du POC.*

- Le POC a convaincu sur le refus d'inventer. Les retours internes portent sur deux irritants :
  l'assistant **ne comprend pas les dates** (« ce week-end » renvoie n'importe quelle date) et il
  **répond trop souvent qu'il n'y a rien** alors que l'événement existe.
- Le marketing veut **montrer l'outil en ligne** à des partenaires, avec des événements à jour.
- Contrainte : rester sur un modèle peu coûteux ; tout surcoût (modèle plus gros, reranker payant)
  doit être justifié par un gain mesuré.
- Hors sujet pour cette version : comptes utilisateurs, historique, personnalisation.

## 5. Besoins identifiés

Preuves : **[M]** limite mesurée en v1 (rapport v1, section 7) ; **[D]** constat sur les données ; **[E]** entretien.

| ID | Besoin | Dimension | Preuve |
|---|---|---|---|
| B1 | Comprendre les questions temporelles (« ce week-end », « en octobre », « demain ») | fonctionnel | [M] aucun filtre de date ; « demain » interprété avec une mauvaise année faute de date courante ; [E] |
| B2 | Ne pas répondre « aucun événement » quand il y en a un | qualité | [M] réponse de refus sur 7 questions sur 14, dont Nancy et Bar-le-Duc avec l'événement présent dans le contexte ; [E] |
| B3 | Continuer à refuser d'inventer (non-régression) | qualité, confiance | [M] refus corrects 3/3 en v1 : à préserver quand on corrige B2 |
| B4 | Mieux classer les événements dans une grande ville | qualité | [M] Strasbourg compte 107 événements, classement MiniLM imparfait, précision de contexte 0.38 |
| B5 | Démo accessible en ligne | usage | [E] marketing ; [M] v1 démontrée uniquement en local (Docker) |
| B6 | Corpus à jour pour la démo | opérationnel | [M] corpus « à venir uniquement » qui périme chaque jour, reconstruction manuelle |
| B7 | Coût d'usage maîtrisé | coût | [E] ; [M] limite de débit du tier gratuit Mistral (429) |
| B8 | Filtrer par public ou condition (enfants, gratuit, accessible) | fonctionnel | [D] champs peu remplis : âge min 10 %, conditions 32 %, accessibilité 9 % des événements bruts |
| B9 | Étendre à d'autres régions | périmètre | [M] pipeline déjà paramétrable par région |
| B10 | Personnalisation (historique, préférences) | fonctionnel | [E] explicitement hors sujet |

## 6. Contraintes

| Type | Contrainte |
|---|---|
| Réglementaire | **AI Act, article 50** : l'utilisateur doit savoir qu'il échange avec une IA (obligations de transparence applicables depuis août 2026) → mention visible dans la démo |
| Réglementaire | **RGPD** : une question peut contenir des données personnelles → pas de stockage des questions dans la démo, ou journalisation minimale et documentée |
| Données | Licence d'utilisation du jeu Open Agenda à vérifier et à citer dans la démo |
| Données | Champs `contributor_email` / `contributor_contactnumber` présents dans le brut : ne jamais les exposer dans les réponses |
| Opérationnelle | Débit limité de l'API Mistral ; hébergement de la démo gratuit ou quasi gratuit |
| Méthode | Toute amélioration n'est retenue que si elle est mesurée sur le jeu de test v2 figé (D3) |

## 7. Hiérarchisation

### Matrice impact × effort

Impact = gain attendu pour les utilisateurs et la crédibilité de la démo. Effort = estimation avant réalisation.

| | Effort faible | Effort moyen | Effort fort |
|---|---|---|---|
| **Impact fort** | B3 (garde-fou de non-régression) | B1 (dates), B2 (sur-refus), B5 (démo) | |
| **Impact moyen** | B6 (reconstruction planifiée) | B4 (classement), B7 (suivi coût) | |
| **Impact faible** | | B8 (données trop peu remplies) | B9 (autres régions), B10 (personnalisation) |

### MoSCoW

| Priorité | Besoins | Phase |
|---|---|---|
| **Must** | B1, B2, B3 | 1, 2 (B3 vérifié à chaque phase) |
| **Should** | B5, B6, B7 | 4 (B7 suivi dans le journal tout du long) |
| **Could** | B4 | 3 — première phase coupée en cas de retard |
| **Won't (v2)** | B8, B9, B10 | perspectives du rapport |

B8 est écarté **sur une mesure** : avec 10 % des événements renseignés sur l'âge, un filtre « pour
les enfants » écarterait l'immense majorité des événements adaptés mais non renseignés.

## 8. Critères de succès (à chiffrer après la baseline)

Les seuils seront fixés **après** la mesure de la v1 sur le jeu de test v2 et **avant** toute
amélioration, puis notés dans le journal.

| Besoin | Indicateur | Seuil |
|---|---|---|
| B1 | Part des questions temporelles avec au moins un événement attendu cité | à fixer |
| B2 | Nombre de refus à tort (événement attendu présent dans le contexte) | à fixer |
| B3 | Refus corrects sur les questions hors périmètre / sans réponse | 100 % (aucune régression) |
| B4 | Context precision sur les questions « grande ville » | à fixer |
| B5 | Démo en ligne, accessible sans installation | oui / non |
| B7 | Coût API d'une évaluation complète et d'une question en démo | à relever |
