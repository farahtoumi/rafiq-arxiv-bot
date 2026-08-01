# 🤖 Rafiq-ArXiv-Bot

Bot Telegram de veille scientifique en Intelligence Artificielle, basé sur une architecture **RAG (Retrieval-Augmented Generation)**. Le bot répond aux questions des utilisateurs (arabe, français, anglais) en s'appuyant sur une base vectorielle de résumés d'articles arXiv, et cite systématiquement ses sources.

> Ce projet réutilise et adapte l'architecture RAG de mon projet [Rafiq-AI](#) (Qdrant + embeddings multilingues + LLM), appliquée ici à un cas d'usage concret : un assistant conversationnel accessible via Telegram.

## 🎯 Fonctionnalités

- 💬 Compréhension multilingue (arabe / français / anglais) via des embeddings multilingues
- 🔍 Recherche vectorielle sémantique dans une base de résumés d'articles arXiv (Qdrant)
- 🧠 Génération de réponses sourcées via LLM (OpenRouter/Qwen par défaut, Anthropic Claude en option)
- 🗂️ Mémoire de conversation par utilisateur (historique des derniers échanges)
- 🛡️ Gestion d'erreurs robuste : retries automatiques sur les appels API, jamais de réponse vide, jamais de crash silencieux
- 🚀 Déploiement via webhook FastAPI, compatible hébergement gratuit (Render / Railway)

## 🏗️ Architecture

```
                    ┌─────────────────┐
   Utilisateur ───▶ │   Telegram API   │
                    └────────┬─────────┘
                             │ webhook (HTTPS POST)
                             ▼
                    ┌─────────────────┐
                    │  FastAPI (main.py) │
                    └────────┬─────────┘
                             ▼
                    ┌─────────────────────┐
                    │  telegram_bot.py     │  (orchestration)
                    └──────┬───────┬──────┘
                           │       │
              1. retrieval │       │ 3. génération
                           ▼       ▼
              ┌─────────────┐   ┌──────────────────┐
              │   Qdrant     │   │  OpenRouter/Qwen  │
              │ (vecteurs)   │   │  ou Anthropic API │
              └──────┬──────┘   └──────────────────┘
                     ▲
                     │ 2. embeddings de la question
                     │    (sentence-transformers)
                     │
        ┌────────────┴────────────┐
        │   scripts/ingest.py       │
        │   (ingestion offline)     │
        │  arXiv API ─▶ chunks      │
        │  ─▶ embeddings ─▶ Qdrant  │
        └───────────────────────────┘
```

**Pipeline RAG en 3 étapes (par message utilisateur) :**
1. **Retrieval** — la question est vectorisée puis comparée aux vecteurs indexés dans Qdrant (similarité cosinus) pour récupérer les extraits d'articles les plus pertinents.
2. **Augmentation** — les extraits récupérés + l'historique de conversation sont injectés dans le prompt.
3. **Génération** — le LLM génère une réponse sourcée à partir de ce contexte enrichi.

## 🛠️ Stack technique

| Composant | Choix | Pourquoi |
|---|---|---|
| Backend | FastAPI | Léger, async, standard pour un webhook |
| Bot | python-telegram-bot v21 | Librairie de référence, bien maintenue |
| Vector DB | Qdrant (Cloud free tier) | Déjà utilisé dans mes projets précédents, API simple |
| Embeddings | `sentence-transformers` (paraphrase-multilingual-MiniLM-L12-v2) | Multilingue (ar/fr/en), léger, tourne en CPU |
| LLM | OpenRouter (Qwen 2.5 72B) — switchable vers Anthropic Claude | Coût maîtrisé, cohérent avec mon stack existant |
| Source de données | API arXiv | Gratuite, pas de scraping, données structurées |
| Déploiement | Render / Railway (free tier) | Gratuit, simple, HTTPS automatique |

## 📁 Structure du projet

```
rafiq-arxiv-bot/
├── app/
│   ├── main.py              # App FastAPI + endpoint webhook
│   ├── telegram_bot.py      # Handlers Telegram + orchestration RAG
│   ├── config.py            # Configuration centralisée (variables d'env)
│   ├── rag/
│   │   ├── embeddings.py    # Wrapper sentence-transformers
│   │   ├── ingestion.py     # Pipeline arXiv -> chunks -> Qdrant
│   │   ├── retrieval.py     # Recherche vectorielle
│   │   └── generation.py    # Appel LLM (OpenRouter/Anthropic)
│   └── utils/
│       ├── memory.py        # Mémoire de conversation par utilisateur
│       └── logger.py        # Logging centralisé
├── scripts/
│   └── ingest.py            # Script standalone pour peupler Qdrant
├── data/
│   └── arxiv_queries.txt    # Sujets de veille (une requête arXiv par ligne)
├── requirements.txt
├── .env.example
└── README.md
```

## 🚀 Installation locale

### 1. Prérequis
- Python 3.11+
- Un compte [Qdrant Cloud](https://cloud.qdrant.io) (free tier, aucune carte bancaire requise)
- Un compte [OpenRouter](https://openrouter.ai) (quelques dollars de crédit gratuit à l'inscription) ou une clé [Anthropic API](https://console.anthropic.com)
- Un bot Telegram créé via [@BotFather](#créer-le-bot-telegram)

### 2. Cloner et installer les dépendances

```bash
git clone https://github.com/<ton-username>/rafiq-arxiv-bot.git
cd rafiq-arxiv-bot
python3 -m venv venv
source venv/bin/activate  # Windows : venv\Scripts\activate
pip install -r requirements.txt
```

### 3. Configurer les variables d'environnement

```bash
cp .env.example .env
```

Remplis `.env` avec tes propres clés (voir chaque section ci-dessous pour savoir où les récupérer).

### 4. Peupler la base de connaissances Qdrant

```bash
python -m scripts.ingest
```

Ce script va chercher ~15 papiers arXiv récents pour chaque requête définie dans `data/arxiv_queries.txt`, les découper en chunks, les vectoriser et les indexer dans Qdrant. Prend 2-5 minutes selon le nombre de requêtes.

### 5. Lancer le serveur en local (pour tester)

```bash
uvicorn app.main:app --reload --port 8000
```

Pour tester le webhook en local sans déployer, utilise [ngrok](https://ngrok.com) :
```bash
ngrok http 8000
```
Puis configure le webhook Telegram avec l'URL ngrok (voir section webhook ci-dessous).

## 🤖 Créer le bot Telegram

1. Ouvre Telegram et cherche **@BotFather**
2. Envoie `/newbot`, choisis un nom et un username (doit finir par `bot`, ex: `rafiq_arxiv_bot`)
3. BotFather te donne un **token** (format `123456789:AAExemple...`) → mets-le dans `TELEGRAM_BOT_TOKEN` dans `.env`
4. (Optionnel) `/setdescription` et `/setuserpic` pour personnaliser le bot

## 🌐 Déploiement (Render — gratuit)

1. Pousse ton projet sur GitHub
2. Sur [render.com](https://render.com), crée un nouveau **Web Service**, connecte ton repo
3. Configuration :
   - **Build command** : `pip install -r requirements.txt`
   - **Start command** : `uvicorn app.main:app --host 0.0.0.0 --port $PORT`
4. Ajoute toutes les variables de `.env` dans l'onglet **Environment** de Render
5. Une fois déployé, note l'URL publique (ex: `https://rafiq-arxiv-bot.onrender.com`)
6. Mets à jour `PUBLIC_BASE_URL` dans les variables d'environnement Render avec cette URL, puis redéploie

> 💡 Railway fonctionne de façon quasi identique (build/start command équivalents), si tu préfères cette plateforme.

### Configurer le webhook Telegram

Une fois déployé, exécute cette commande (remplace les valeurs) pour dire à Telegram où envoyer les messages :

```bash
curl -F "url=https://rafiq-arxiv-bot.onrender.com/webhook/<WEBHOOK_SECRET_PATH>" \
     "https://api.telegram.org/bot<TELEGRAM_BOT_TOKEN>/setWebhook"
```

Vérifie que le webhook est bien configuré :
```bash
curl "https://api.telegram.org/bot<TELEGRAM_BOT_TOKEN>/getWebhookInfo"
```

> ⚠️ Note sur le free tier Render : le service se met en veille après 15 min d'inactivité et met ~30-60s à se réveiller au premier message. Pour une démo en entretien, envoie un message "test" quelques minutes avant pour réveiller le service.

## 💬 Utilisation

- `/start` ou `/help` — message de bienvenue
- `/reset` — efface l'historique de conversation
- N'importe quel message texte — le bot cherche dans sa base de connaissances arXiv et répond avec sources

**Exemple :**
> **Toi :** What are the main challenges of retrieval augmented generation?
> **Bot :** [réponse sourcée citant les papiers arXiv pertinents avec titres et liens]

## 📸 Démo

*(captures d'écran à ajouter ici)*

## 🔮 Améliorations possibles

- Parsing du PDF complet des papiers (pas seulement l'abstract) pour un contexte plus riche
- Ingestion automatique périodique (cron job) pour garder la base à jour
- Migration de la mémoire de conversation vers Redis pour la persistance entre redéploiements
- Ajout de boutons inline Telegram pour affiner la recherche (par catégorie arXiv, par date)
- Tests unitaires (pytest) sur les modules `retrieval` et `generation`

## 📄 Licence

MIT — libre d'utilisation et d'adaptation.

---

Projet réalisé par [Ton Nom] — Master Recherche en Intelligence Artificielle, ISITCOM, Tunisie.
