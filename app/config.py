"""
Configuration centralisée du projet.

Pourquoi un fichier config.py dédié plutôt que de lire os.environ un peu partout ?
- Un seul endroit à consulter pour savoir quelles variables le projet attend.
- On échoue vite et clairement (au démarrage) si une variable obligatoire manque,
  plutôt que de crasher plus tard au milieu d'une requête utilisateur.
- Facilite les tests (on peut instancier Settings avec des valeurs custom).
"""

import os
from dataclasses import dataclass, field
from dotenv import load_dotenv

# Charge le fichier .env s'il existe (en local). Sur Render/Railway, les variables
# d'environnement sont injectées directement par la plateforme, load_dotenv() ne fait
# alors rien de spécial (pas de fichier .env présent) mais ne casse rien non plus.
load_dotenv()


def _require(name: str) -> str:
    """Lit une variable d'env obligatoire, lève une erreur explicite si absente."""
    value = os.getenv(name)
    if not value:
        raise RuntimeError(
            f"Variable d'environnement manquante : {name}. "
            f"Vérifie ton fichier .env (voir .env.example)."
        )
    return value


@dataclass
class Settings:
    # Telegram
    telegram_bot_token: str = field(default_factory=lambda: _require("TELEGRAM_BOT_TOKEN"))
    public_base_url: str = field(default_factory=lambda: os.getenv("PUBLIC_BASE_URL", ""))
    webhook_secret_path: str = field(
        default_factory=lambda: os.getenv("WEBHOOK_SECRET_PATH", "webhook")
    )

    # Qdrant
    qdrant_url: str = field(default_factory=lambda: _require("QDRANT_URL"))
    qdrant_api_key: str = field(default_factory=lambda: os.getenv("QDRANT_API_KEY", ""))
    qdrant_collection_name: str = field(
        default_factory=lambda: os.getenv("QDRANT_COLLECTION_NAME", "arxiv_papers")
    )

    # LLM
    llm_provider: str = field(default_factory=lambda: os.getenv("LLM_PROVIDER", "openrouter"))
    openrouter_api_key: str = field(default_factory=lambda: os.getenv("OPENROUTER_API_KEY", ""))
    openrouter_model: str = field(
        default_factory=lambda: os.getenv("OPENROUTER_MODEL", "qwen/qwen-2.5-72b-instruct")
    )
    anthropic_api_key: str = field(default_factory=lambda: os.getenv("ANTHROPIC_API_KEY", ""))
    anthropic_model: str = field(
        default_factory=lambda: os.getenv("ANTHROPIC_MODEL", "claude-sonnet-4-6")
    )

    # Embeddings
    embedding_model: str = field(
        default_factory=lambda: os.getenv(
            "EMBEDDING_MODEL", "paraphrase-multilingual-MiniLM-L12-v2"
        )
    )

    # RAG
    top_k: int = field(default_factory=lambda: int(os.getenv("TOP_K", "4")))
    max_history_turns: int = field(
        default_factory=lambda: int(os.getenv("MAX_HISTORY_TURNS", "4"))
    )


# Instance unique importée partout ailleurs dans le projet (pattern singleton simple)
settings = Settings()
