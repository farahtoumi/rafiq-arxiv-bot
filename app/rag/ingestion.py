"""
Pipeline d'ingestion : récupère des papiers arXiv, les découpe en chunks,
les vectorise, et les indexe dans Qdrant.

Étapes :
1. fetch_arxiv_papers()  -> interroge l'API arXiv (via le package `arxiv`)
2. chunk_paper()         -> découpe l'abstract (et titre) en chunks exploitables
3. build_points()        -> associe chaque chunk à son vecteur + métadonnées
4. index_points()        -> upsert dans Qdrant

Pourquoi indexer sur les abstracts et pas le PDF complet ?
- Simplicité et rapidité pour un MVP : les abstracts arXiv sont déjà denses en
  information et évitent le parsing PDF (mise en page complexe, formules, etc.)
- Extension naturelle plus tard : ajouter un vrai parsing PDF avec la même pipeline.
"""

import uuid
import arxiv
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct

from app.config import settings
from app.rag.embeddings import embed_batch, EMBEDDING_DIM
from app.utils.logger import get_logger

logger = get_logger(__name__)


def get_qdrant_client() -> QdrantClient:
    return QdrantClient(url=settings.qdrant_url, api_key=settings.qdrant_api_key or None)


def ensure_collection(client: QdrantClient) -> None:
    """Crée la collection Qdrant si elle n'existe pas déjà (idempotent)."""
    collections = [c.name for c in client.get_collections().collections]
    if settings.qdrant_collection_name not in collections:
        logger.info(f"Création de la collection Qdrant '{settings.qdrant_collection_name}'")
        client.create_collection(
            collection_name=settings.qdrant_collection_name,
            vectors_config=VectorParams(size=EMBEDDING_DIM, distance=Distance.COSINE),
        )
    else:
        logger.info(f"Collection '{settings.qdrant_collection_name}' déjà existante")


def fetch_arxiv_papers(query: str, max_results: int = 15) -> list[dict]:
    """
    Interroge l'API arXiv pour une requête donnée.
    Retourne une liste de dicts avec les métadonnées utiles.
    """
    logger.info(f"Recherche arXiv pour la requête : '{query}' (max {max_results} résultats)")
    search = arxiv.Search(
        query=query,
        max_results=max_results,
        sort_by=arxiv.SortCriterion.SubmittedDate,
    )
    papers = []
    client = arxiv.Client()
    for result in client.results(search):
        papers.append(
            {
                "id": result.entry_id.split("/")[-1],  # ex: 2401.12345v1
                "title": result.title.strip(),
                "summary": result.summary.strip().replace("\n", " "),
                "authors": [a.name for a in result.authors],
                "published": result.published.strftime("%Y-%m-%d"),
                "url": result.entry_id,
                "categories": result.categories,
            }
        )
    logger.info(f"{len(papers)} papiers récupérés pour '{query}'")
    return papers


def chunk_paper(paper: dict, chunk_size: int = 800, overlap: int = 100) -> list[str]:
    """
    Découpe le texte (titre + abstract) en chunks avec overlap.
    Pour un abstract (souvent <2000 caractères), ça produit généralement 1 à 3 chunks.
    L'overlap évite de couper une idée en plein milieu entre deux chunks.
    """
    full_text = f"{paper['title']}. {paper['summary']}"
    if len(full_text) <= chunk_size:
        return [full_text]

    chunks = []
    start = 0
    while start < len(full_text):
        end = start + chunk_size
        chunks.append(full_text[start:end])
        start = end - overlap  # on recule un peu pour créer le chevauchement
    return chunks


def build_points(papers: list[dict]) -> list[PointStruct]:
    """Transforme une liste de papiers en points Qdrant (vecteur + payload)."""
    all_chunks = []
    chunk_metadata = []  # garde la correspondance chunk -> paper + index du chunk

    for paper in papers:
        chunks = chunk_paper(paper)
        for i, chunk in enumerate(chunks):
            all_chunks.append(chunk)
            chunk_metadata.append({"paper": paper, "chunk_index": i, "chunk_text": chunk})

    logger.info(f"Génération des embeddings pour {len(all_chunks)} chunks")
    vectors = embed_batch(all_chunks)

    points = []
    for vector, meta in zip(vectors, chunk_metadata):
        paper = meta["paper"]
        points.append(
            PointStruct(
                id=str(uuid.uuid4()),
                vector=vector,
                payload={
                    "text": meta["chunk_text"],
                    "title": paper["title"],
                    "authors": paper["authors"],
                    "url": paper["url"],
                    "published": paper["published"],
                    "categories": paper["categories"],
                    "arxiv_id": paper["id"],
                },
            )
        )
    return points


def index_points(client: QdrantClient, points: list[PointStruct]) -> None:
    if not points:
        logger.warning("Aucun point à indexer.")
        return
    client.upsert(collection_name=settings.qdrant_collection_name, points=points)
    logger.info(f"{len(points)} points indexés dans Qdrant.")


def run_ingestion(queries: list[str], max_results_per_query: int = 15) -> None:
    """Point d'entrée principal : orchestre tout le pipeline pour une liste de requêtes arXiv."""
    client = get_qdrant_client()
    ensure_collection(client)

    for query in queries:
        papers = fetch_arxiv_papers(query, max_results=max_results_per_query)
        if not papers:
            logger.warning(f"Aucun résultat pour la requête '{query}', on passe à la suivante.")
            continue
        points = build_points(papers)
        index_points(client, points)

    logger.info("Ingestion terminée.")
