"""
Wrapper autour de sentence-transformers.

Pourquoi paraphrase-multilingual-MiniLM-L12-v2 ?
- Supporte >50 langues dont arabe, français, anglais (besoin explicite du projet).
- Petit modèle (~470 Mo), rapide en CPU -> tourne sans souci sur un free tier
  Render/Railway (pas de GPU nécessaire).
- Dimension des vecteurs : 384 (important pour la config de la collection Qdrant).
"""

from functools import lru_cache
from sentence_transformers import SentenceTransformer

from app.config import settings
from app.utils.logger import get_logger

logger = get_logger(__name__)

EMBEDDING_DIM = 384  # dimension de sortie de paraphrase-multilingual-MiniLM-L12-v2


@lru_cache(maxsize=1)
def get_embedder() -> SentenceTransformer:
    """
    Charge le modèle une seule fois (lru_cache) : le chargement prend quelques
    secondes, on ne veut pas le refaire à chaque requête utilisateur.
    """
    logger.info(f"Chargement du modèle d'embeddings : {settings.embedding_model}")
    return SentenceTransformer(settings.embedding_model)


def embed_text(text: str) -> list[float]:
    """Encode un texte unique en vecteur."""
    model = get_embedder()
    vector = model.encode(text, normalize_embeddings=True)
    return vector.tolist()


def embed_batch(texts: list[str]) -> list[list[float]]:
    """Encode une liste de textes en une seule passe (plus efficace que texte par texte)."""
    model = get_embedder()
    vectors = model.encode(texts, normalize_embeddings=True, show_progress_bar=True)
    return vectors.tolist()
