"""
Mémoire de conversation par utilisateur.

Choix technique : stockage en mémoire (dict Python), pas de base de données.
- Pour un projet portfolio/MVP, c'est largement suffisant et ça évite une dépendance
  supplémentaire (Redis, Postgres...).
- Limite assumée : si le process redémarre (redeploy), l'historique est perdu.
  C'est un compromis raisonnable pour une démo ; en production on remplacerait
  cette classe par une implémentation Redis (interface identique, donc migration facile).
"""

from collections import defaultdict, deque
from dataclasses import dataclass


@dataclass
class Turn:
    question: str
    answer: str


class ConversationMemory:
    def __init__(self, max_turns: int = 4):
        # max_turns = nombre d'échanges (question/réponse) gardés par utilisateur
        self._max_turns = max_turns
        # defaultdict(deque) : chaque user_id a sa propre file, bornée en taille
        # -> pas besoin de gérer manuellement la purge des vieux messages
        self._store: dict[int, deque[Turn]] = defaultdict(
            lambda: deque(maxlen=self._max_turns)
        )

    def add_turn(self, user_id: int, question: str, answer: str) -> None:
        self._store[user_id].append(Turn(question=question, answer=answer))

    def get_history(self, user_id: int) -> list[Turn]:
        return list(self._store.get(user_id, []))

    def clear(self, user_id: int) -> None:
        self._store.pop(user_id, None)

    def format_for_prompt(self, user_id: int) -> str:
        """Formate l'historique en texte lisible pour l'injecter dans le prompt LLM."""
        history = self.get_history(user_id)
        if not history:
            return ""
        lines = []
        for turn in history:
            lines.append(f"Utilisateur: {turn.question}")
            lines.append(f"Assistant: {turn.answer}")
        return "\n".join(lines)
