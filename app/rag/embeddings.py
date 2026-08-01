"""
Wrapper autour de fastembed (au lieu de sentence-transformers/PyTorch).

Pourquoi ce changement ?
- sentence-transformers embarque PyTorch, très gourmand en RAM (300-500 Mo rien
  que pour l'import), ce qui dépassait la limite du free tier Render (512 Mo)
  et empêchait le serveur de démarrer dans les temps.
- fastembed utilise ONNX Runtime : même résultat (embeddings multilingues),
  empreinte mémoire bien plus légère, démarrage plus rapide. Idéal pour un
  déploiement gratuit.

Modèle choisi : intfloat/multilingual-e5-small
- Multilingue (couvre arabe/français/anglais, besoin du projet).
- Dimension 384 (identique à l'ancien modèle MiniLM, donc EMBEDDING_DIM ne change pas).
- Léger et rapide, adapté à un free tier.

Particularité des modèles E5 : ils sont "asymétriques" et attendent un préfixe
différent selon qu'on encode une question (query) ou un document (passage) —
c'est documenté sur la fiche du modèle et améliore significativement la qualité
du retrieval par rapport à l'absence de préfixe.

⚠️ Changer de modèle d'embeddings change l'espace vectoriel : les anciens vecteurs
indexés dans Qdrant (avec l'ancien modèle) ne sont plus comparables aux nouveaux.
Il faut relancer une ingestion complète (scripts/ingest.py) après ce changement.
"""

from functools import lru_cache
from fastembed import TextEmbedding

from app.utils.logger import get_logger

logger = get_logger(__name__)

MODEL_NAME = "intfloat/multilingual-e5-small"
EMBEDDING_DIM = 384  # dimension de sortie de multilingual-e5-small


@lru_cache(maxsize=1)
def get_embedder() -> TextEmbedding:
    """
    Charge le modèle une seule fois (lru_cache). fastembed télécharge le modèle
    ONNX au premier appel (mis en cache localement ensuite).
    """
    logger.info(f"Chargement du modèle d'embeddings (fastembed) : {MODEL_NAME}")
    return TextEmbedding(model_name=MODEL_NAME)


def embed_text(text: str) -> list[float]:
    """Encode une question utilisateur (préfixe 'query:' requis par les modèles E5)."""
    model = get_embedder()
    vector = list(model.query_embed(text))[0]
    return vector.tolist()


def embed_batch(texts: list[str]) -> list[list[float]]:
    """Encode une liste de documents/chunks (préfixe 'passage:' requis par les modèles E5)."""
    model = get_embedder()
    vectors = list(model.passage_embed(texts))
    return [v.tolist() for v in vectors]