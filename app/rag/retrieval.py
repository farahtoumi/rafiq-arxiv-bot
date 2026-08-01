"""
Retrieval : étant donné une question utilisateur, retourne les chunks les plus
pertinents depuis Qdrant.
"""

from dataclasses import dataclass

from app.config import settings
from app.rag.embeddings import embed_text
from app.rag.ingestion import get_qdrant_client
from app.utils.logger import get_logger

logger = get_logger(__name__)


@dataclass
class RetrievedChunk:
    text: str
    title: str
    authors: list[str]
    url: str
    published: str
    score: float


def retrieve(
    query: str, top_k: int | None = None, min_score: float = 0.35
) -> list[RetrievedChunk]:
    """
    Vectorise la question et interroge Qdrant pour récupérer les chunks les plus
    proches sémantiquement. Retourne une liste vide (et non une exception) en cas
    de problème réseau, pour laisser l'appelant décider comment réagir proprement.

    min_score : seuil de similarité cosinus en dessous duquel un chunk est considéré
    comme du bruit (non pertinent) et écarté, plutôt que d'être envoyé au LLM comme
    contexte trompeur. 0.35 est un point de départ raisonnable pour ce modèle
    d'embeddings ; à ajuster avec scripts/debug_retrieval.py selon tes observations.
    """
    top_k = top_k or settings.top_k
    client = get_qdrant_client()

    try:
        query_vector = embed_text(query)
        results = client.query_points(
            collection_name=settings.qdrant_collection_name,
            query=query_vector,
            limit=top_k,
        ).points
    except Exception:
        logger.exception("Erreur lors de la recherche vectorielle Qdrant")
        return []

    chunks = []
    discarded = 0
    for point in results:
        if point.score < min_score:
            discarded += 1
            continue
        payload = point.payload or {}
        chunks.append(
            RetrievedChunk(
                text=payload.get("text", ""),
                title=payload.get("title", "Titre inconnu"),
                authors=payload.get("authors", []),
                url=payload.get("url", ""),
                published=payload.get("published", ""),
                score=point.score,
            )
        )
    logger.info(
        f"{len(chunks)} chunks retenus (score >= {min_score}), "
        f"{discarded} écartés comme non pertinents, pour la requête : '{query}'"
    )
    return chunks


def format_context(chunks: list[RetrievedChunk]) -> str:
    """Formate les chunks récupérés en un bloc de contexte lisible pour le prompt LLM."""
    if not chunks:
        return ""
    blocks = []
    for i, chunk in enumerate(chunks, start=1):
        authors = ", ".join(chunk.authors[:3]) + (" et al." if len(chunk.authors) > 3 else "")
        blocks.append(
            f"[Source {i}] {chunk.title} ({chunk.published}) - {authors}\n"
            f"{chunk.text}\n"
            f"Lien: {chunk.url}"
        )
    return "\n\n".join(blocks)