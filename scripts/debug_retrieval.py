"""
Script de debug : affiche les chunks récupérés par Qdrant pour une question donnée,
avec leur score de similarité. Utile pour diagnostiquer pourquoi le bot renvoie
un contexte non pertinent.

Usage :
    python -m scripts.debug_retrieval "ta question ici"
"""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))

from app.rag.retrieval import retrieve

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage : python -m scripts.debug_retrieval \"ta question\"")
        sys.exit(1)

    question = sys.argv[1]
    chunks = retrieve(question, top_k=10)  # top_k élargi pour bien voir le classement

    print(f"\n{'='*80}")
    print(f"Question : {question}")
    print(f"{'='*80}\n")

    for i, chunk in enumerate(chunks, start=1):
        print(f"[{i}] score={chunk.score:.4f} | {chunk.title}")
        print(f"    {chunk.text[:150]}...")
        print()