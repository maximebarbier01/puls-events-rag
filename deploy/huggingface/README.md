---
title: Puls-Events
emoji: 🎭
colorFrom: purple
colorTo: indigo
sdk: docker
app_port: 8000
pinned: false
short_description: Assistant IA d'événements culturels à venir (Grand Est)
---

# Puls-Events — démo

Assistant qui recommande des événements culturels **à venir** dans le Grand Est, à partir des
données publiques Open Agenda (Licence Ouverte v1.0). Système RAG : FAISS + MiniLM pour la
recherche, Mistral pour la rédaction de la réponse.

**Vous échangez avec une intelligence artificielle** : les réponses peuvent contenir des erreurs.
Les questions ne sont pas conservées.

Code source, évaluation et journal de projet : dépôt GitHub `maximebarbier01/puls-events-rag`.

Ce Space est déployé automatiquement depuis la branche `main` du dépôt GitHub
(`.github/workflows/deploy_space.yml`) : ne pas le modifier directement.
