"""
Script à exécuter une fois (ou périodiquement) pour peupler la base Qdrant avec des
papiers arXiv récents sur des sujets liés au RAG / LLM / NLP multilingue.

Usage :
    python -m scripts.ingest

Pour ajouter/modifier les sujets de veille, édite la liste QUERIES ci-dessous ou
le fichier data/arxiv_queries.txt (une requête par ligne).
"""

import sys
from pathlib import Path

# Permet d'exécuter ce script directement (python scripts/ingest.py) en plus de
# python -m scripts.ingest, en ajoutant la racine du projet au PYTHONPATH.
sys.path.append(str(Path(__file__).resolve().parent.parent))

from app.rag.ingestion import run_ingestion
from app.utils.logger import get_logger

logger = get_logger(__name__)

QUERIES_FILE = Path(__file__).resolve().parent.parent / "data" / "arxiv_queries.txt"

DEFAULT_QUERIES = [
    "retrieval augmented generation",
    "large language models survey",
    "multilingual NLP embeddings",
    "vector database semantic search",
    "conversational AI agents",
]


def load_queries() -> list[str]:
    if QUERIES_FILE.exists():
        lines = [
            line.strip()
            for line in QUERIES_FILE.read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.startswith("#")
        ]
        if lines:
            return lines
    logger.info("Fichier data/arxiv_queries.txt vide ou absent, utilisation des requêtes par défaut.")
    return DEFAULT_QUERIES


if __name__ == "__main__":
    queries = load_queries()
    logger.info(f"Lancement de l'ingestion pour {len(queries)} requêtes : {queries}")
    run_ingestion(queries, max_results_per_query=15)
