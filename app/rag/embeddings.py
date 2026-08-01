"""
Wrapper autour de l'API d'embeddings Jina AI (https://jina.ai/embeddings).

Pourquoi ce changement (encore) ?
- sentence-transformers (PyTorch) : trop lourd en RAM, crashait au démarrage sur
  le free tier Render (512 Mo).
- fastembed (ONNX) : plus léger, mais encore trop pour tenir de façon stable aux
  côtés de FastAPI + python-telegram-bot sur 512 Mo -> crash en boucle observé
  en production (process tué, redémarré, jamais de réponse envoyée à temps).
- Solution retenue : externaliser complètement l'embedding via un appel HTTP à
  l'API Jina AI. Aucun modèle n'est chargé en mémoire dans le process web ->
  empreinte mémoire du service quasi nulle pour cette partie du pipeline.
  Contrepartie : dépendance réseau supplémentaire (déjà le cas pour le LLM et
  Qdrant Cloud, donc cohérent avec le reste de l'architecture) et clé API à gérer.

Modèle utilisé : jina-embeddings-v3
- Multilingue (89 langues, dont arabe/français/anglais).
- Supporte le "Matryoshka Representation Learning" : on peut tronquer la
  dimension de sortie sans perte de qualité significative. On utilise 512
  (bon compromis stockage Qdrant / qualité, largement suffisant pour ce projet).
- Paramètre "task" : jina-embeddings-v3 utilise des adaptateurs différents selon
  qu'on encode une question (retrieval.query) ou un document (retrieval.passage),
  ce qui améliore la qualité du retrieval par rapport à un encodage neutre.

⚠️ Changer de modèle d'embeddings change l'espace vectoriel : il faut relancer
une ingestion complète (scripts/ingest.py) après ce changement.
"""

import httpx
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type

from app.config import settings
from app.utils.logger import get_logger

logger = get_logger(__name__)

JINA_API_URL = "https://api.jina.ai/v1/embeddings"
MODEL_NAME = "jina-embeddings-v3"
EMBEDDING_DIM = 512  # dimension choisie via troncature Matryoshka (défaut du modèle : 1024)


@retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=1, max=8),
    retry=retry_if_exception_type((httpx.HTTPError, httpx.TimeoutException)),
    reraise=True,
)
def _call_jina_api(texts: list[str], task: str) -> list[list[float]]:
    """
    Appelle l'API Jina pour encoder une liste de textes.
    task = "retrieval.query" pour une question, "retrieval.passage" pour un document.
    """
    response = httpx.post(
        JINA_API_URL,
        headers={
            "Authorization": f"Bearer {settings.jina_api_key}",
            "Content-Type": "application/json",
        },
        json={
            "model": MODEL_NAME,
            "task": task,
            "dimensions": EMBEDDING_DIM,
            "normalized": True,  # nécessaire pour une similarité cosinus correcte
            "input": texts,
        },
        timeout=30.0,
    )
    response.raise_for_status()
    data = response.json()
    # Les résultats reviennent dans le même ordre que les textes envoyés
    return [item["embedding"] for item in data["data"]]


def embed_text(text: str) -> list[float]:
    """Encode une question utilisateur."""
    vectors = _call_jina_api([text], task="retrieval.query")
    return vectors[0]


def embed_batch(texts: list[str]) -> list[list[float]]:
    """Encode une liste de textes (chunks de documents) en un seul appel API."""
    return _call_jina_api(texts, task="retrieval.passage")