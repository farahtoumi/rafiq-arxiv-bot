"""
Point d'entrée FastAPI. Expose :
- POST /webhook/{secret_path} : reçoit les updates Telegram (configuré via BotFather + setWebhook)
- GET  /health                : endpoint de santé pour les plateformes d'hébergement (Render/Railway)

Pourquoi un webhook plutôt que du polling (bot.run_polling()) ?
- Les hébergeurs web (Render, Railway) exposent un service HTTP écoutant sur un port ;
  un webhook s'intègre naturellement à ce modèle et évite de garder une connexion
  longue ouverte en polling, ce qui est plus économe en ressources sur un free tier.
"""

from contextlib import asynccontextmanager

from fastapi import FastAPI, Request, HTTPException
from telegram import Update

from app.config import settings
from app.telegram_bot import build_application
from app.utils.logger import get_logger

logger = get_logger(__name__)

telegram_app = build_application()


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Initialise l'application python-telegram-bot au démarrage du serveur FastAPI,
    # et la ferme proprement à l'arrêt (libère les ressources réseau).
    await telegram_app.initialize()
    await telegram_app.start()
    logger.info("Application Telegram initialisée et démarrée.")
    yield
    await telegram_app.stop()
    await telegram_app.shutdown()
    logger.info("Application Telegram arrêtée proprement.")


app = FastAPI(title="Rafiq ArXiv Bot", lifespan=lifespan)


@app.get("/health")
async def health() -> dict:
    return {"status": "ok"}


@app.post(f"/webhook/{{secret_path}}")
async def telegram_webhook(secret_path: str, request: Request) -> dict:
    # Vérifie que le chemin secret correspond, pour éviter que n'importe qui sur
    # internet puisse poster de fausses updates sur cet endpoint.
    if secret_path != settings.webhook_secret_path:
        raise HTTPException(status_code=404, detail="Not found")

    try:
        payload = await request.json()
    except Exception:
        logger.exception("Payload webhook invalide (JSON illisible)")
        raise HTTPException(status_code=400, detail="Invalid payload")

    update = Update.de_json(payload, telegram_app.bot)
    await telegram_app.process_update(update)
    return {"ok": True}
