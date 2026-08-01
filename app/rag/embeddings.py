"""
Wrapper autour de fastembed (au lieu de sentence-transformers/PyTorch).

Pourquoi ce changement ?
- sentence-transformers embarque PyTorch, très gourmand en RAM (300-500 Mo rien
  que pour l'import), ce qui dépassait la limite du free tier Render (512 Mo)
  et empêchait le serveur de démarrer dans les temps.
- fastembed utilise ONNX Runtime : même résultat (embeddings multilingues),
  empreinte mémoire bien plus légère, démarrage plus rapide. Idéal pour un
  déploiement gratuit.

Modèle choisi : sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2
- C'est exactement le même modèle que la version initiale du projet (celle basée
  sur sentence-transformers), mais exécuté ici via le runtime ONNX de fastembed
  au lieu de PyTorch -> mêmes embeddings, mêmes performances de retrieval,
  empreinte mémoire nettement plus légère.
- Multilingue (arabe/français/anglais), dimension 384.
- Contrairement aux modèles E5, ce modèle n'a pas besoin de préfixe "query:"/
  "passage:" différencié : on utilise la méthode générique `embed()`.

⚠️ Changer de modèle d'embeddings change l'espace vectoriel : les anciens vecteurs
indexés dans Qdrant (avec l'ancien modèle) ne sont plus comparables aux nouveaux.
Il faut relancer une ingestion complète (scripts/ingest.py) après ce changement.
"""

from functools import lru_cache
from fastembed import TextEmbedding

from app.utils.logger import get_logger

logger = get_logger(__name__)

MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
EMBEDDING_DIM = 384  # dimension de sortie de ce modèle


@lru_cache(maxsize=1)
def get_embedder() -> TextEmbedding:
    """
    Charge le modèle une seule fois (lru_cache). fastembed télécharge le modèle
    ONNX au premier appel (mis en cache localement ensuite).
    """
    logger.info(f"Chargement du modèle d'embeddings (fastembed) : {MODEL_NAME}")
    return TextEmbedding(model_name=MODEL_NAME)


def embed_text(text: str) -> list[float]:
    """Encode un texte unique (question utilisateur)."""
    model = get_embedder()
    vector = list(model.embed([text]))[0]
    return vector.tolist()


def embed_batch(texts: list[str]) -> list[list[float]]:
    """Encode une liste de textes (chunks de documents) en une seule passe."""
    model = get_embedder()
    vectors = list(model.embed(texts))
    return [v.tolist() for v in vectors]