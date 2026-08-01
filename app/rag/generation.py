"""
Génération : construit le prompt (contexte + historique + question) et appelle le LLM.

Choix technique : deux providers supportés (OpenRouter/Qwen par défaut, Anthropic en
option) derrière une interface commune `generate_answer()`. Ça permet de switcher
via une seule variable d'env (LLM_PROVIDER) sans toucher au reste du code -- utile
pour comparer les modèles dans le README du portfolio.

Gestion d'erreurs : `tenacity` retry 2 fois en cas d'erreur réseau/timeout avant
d'abandonner. Si tout échoue, on renvoie un message d'erreur clair à l'utilisateur
plutôt qu'une exception non gérée (contrainte explicite du projet : pas de crash silencieux).
"""

import httpx
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type

from app.config import settings
from app.utils.logger import get_logger

logger = get_logger(__name__)

SYSTEM_PROMPT = """Tu es un assistant de veille scientifique spécialisé en Intelligence \
Artificielle. Tu réponds aux questions de l'utilisateur en te basant UNIQUEMENT sur les \
extraits d'articles arXiv fournis dans le contexte ci-dessous.

Règles strictes :
- Si le contexte ne contient pas l'information nécessaire, dis clairement que tu ne sais \
pas plutôt que d'inventer une réponse.
- Cite systématiquement tes sources en mentionnant le titre du papier entre parenthèses.
- Réponds dans la même langue que la question de l'utilisateur (arabe, français ou anglais).
- Sois concis mais précis, adapté à un usage sur Telegram (pas de blocs trop longs)."""


def _build_user_prompt(question: str, context: str, history: str) -> str:
    parts = []
    if history:
        parts.append(f"Historique récent de la conversation :\n{history}\n")
    if context:
        parts.append(f"Contexte (extraits d'articles arXiv) :\n{context}\n")
    else:
        parts.append("Contexte : aucun extrait pertinent trouvé dans la base de connaissances.\n")
    parts.append(f"Question de l'utilisateur : {question}")
    return "\n".join(parts)


class GenerationError(Exception):
    """Levée quand tous les providers/tentatives ont échoué."""


@retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=1, max=8),
    retry=retry_if_exception_type((httpx.HTTPError, httpx.TimeoutException)),
    reraise=True,
)
def _call_openrouter(system_prompt: str, user_prompt: str) -> str:
    if not settings.openrouter_api_key:
        raise GenerationError("OPENROUTER_API_KEY manquante.")
    response = httpx.post(
        "https://openrouter.ai/api/v1/chat/completions",
        headers={"Authorization": f"Bearer {settings.openrouter_api_key}"},
        json={
            "model": settings.openrouter_model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": 0.3,
            "max_tokens": 800,
        },
        timeout=30.0,
    )
    response.raise_for_status()
    data = response.json()
    return data["choices"][0]["message"]["content"].strip()


@retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=1, max=8),
    retry=retry_if_exception_type((httpx.HTTPError, httpx.TimeoutException)),
    reraise=True,
)
def _call_anthropic(system_prompt: str, user_prompt: str) -> str:
    if not settings.anthropic_api_key:
        raise GenerationError("ANTHROPIC_API_KEY manquante.")
    response = httpx.post(
        "https://api.anthropic.com/v1/messages",
        headers={
            "x-api-key": settings.anthropic_api_key,
            "anthropic-version": "2023-06-01",
        },
        json={
            "model": settings.anthropic_model,
            "system": system_prompt,
            "messages": [{"role": "user", "content": user_prompt}],
            "max_tokens": 800,
        },
        timeout=30.0,
    )
    response.raise_for_status()
    data = response.json()
    return data["content"][0]["text"].strip()


def generate_answer(question: str, context: str, history: str) -> str:
    """
    Point d'entrée principal. Retourne toujours une chaîne (jamais d'exception qui
    remonte jusqu'au handler Telegram) : en cas d'échec, retourne un message d'erreur
    clair et loggue le détail technique côté serveur.
    """
    user_prompt = _build_user_prompt(question, context, history)

    try:
        if settings.llm_provider == "anthropic":
            return _call_anthropic(SYSTEM_PROMPT, user_prompt)
        return _call_openrouter(SYSTEM_PROMPT, user_prompt)
    except Exception:
        logger.exception("Échec de la génération LLM après retries")
        return (
            "⚠️ Désolé, je n'arrive pas à générer une réponse pour le moment "
            "(problème technique côté serveur). Réessaie dans quelques instants."
        )
