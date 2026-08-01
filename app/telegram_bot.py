"""
Handlers Telegram : reçoit les messages, orchestre le pipeline RAG
(retrieval -> génération), gère la mémoire de conversation et les erreurs.
"""

from telegram import Update
from telegram.ext import Application, CommandHandler, MessageHandler, ContextTypes, filters
from telegram.constants import ChatAction

from app.config import settings
from app.rag.retrieval import retrieve, format_context
from app.rag.generation import generate_answer
from app.utils.memory import ConversationMemory
from app.utils.logger import get_logger

logger = get_logger(__name__)

# Une seule instance de mémoire partagée par tous les handlers (process unique).
memory = ConversationMemory(max_turns=settings.max_history_turns)

WELCOME_MESSAGE = (
    "👋 Salut ! Je suis *Rafiq-ArXiv-Bot*, ton assistant de veille scientifique en IA.\n\n"
    "Pose-moi une question sur des sujets liés au RAG, aux LLM, au NLP... en arabe, "
    "français ou anglais, et je cherche les articles arXiv les plus pertinents pour "
    "te répondre avec sources à l'appui.\n\n"
    "Commandes utiles :\n"
    "/reset — effacer l'historique de notre conversation\n"
    "/help — afficher ce message"
)


async def start_handler(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    await update.message.reply_text(WELCOME_MESSAGE, parse_mode="Markdown")


async def help_handler(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    await update.message.reply_text(WELCOME_MESSAGE, parse_mode="Markdown")


async def reset_handler(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    user_id = update.effective_user.id
    memory.clear(user_id)
    await update.message.reply_text("🧹 Historique de conversation effacé.")


async def message_handler(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """
    Handler principal : appelé pour chaque message texte qui n'est pas une commande.
    Pipeline complet : retrieval -> génération -> réponse -> mise à jour mémoire.
    """
    user_id = update.effective_user.id
    question = update.message.text.strip()

    if not question:
        # Garde-fou : évite d'envoyer une requête vide au pipeline RAG.
        await update.message.reply_text("Je n'ai pas bien compris, peux-tu reformuler ?")
        return

    # Affiche "en train d'écrire..." pendant le traitement -> meilleure UX,
    # l'utilisateur sait que le bot travaille (le pipeline peut prendre quelques secondes).
    await context.bot.send_chat_action(chat_id=update.effective_chat.id, action=ChatAction.TYPING)

    try:
        chunks = retrieve(question)
        context_text = format_context(chunks)
        history_text = memory.format_for_prompt(user_id)

        answer = generate_answer(question=question, context=context_text, history=history_text)

        # Garde-fou supplémentaire : ne jamais envoyer un message vide à Telegram
        # (contrainte explicite du projet : pas de réponse vide).
        if not answer or not answer.strip():
            answer = "⚠️ Je n'ai pas réussi à formuler une réponse, peux-tu reformuler ta question ?"

        memory.add_turn(user_id, question, answer)
        await update.message.reply_text(answer)

    except Exception:
        # Filet de sécurité final : quoi qu'il arrive dans le pipeline (bug, timeout
        # réseau non rattrapé...), l'utilisateur reçoit toujours une réponse.
        logger.exception(f"Erreur inattendue en traitant le message de l'utilisateur {user_id}")
        await update.message.reply_text(
            "⚠️ Une erreur inattendue s'est produite. L'équipe technique a été notifiée "
            "(via les logs), réessaie dans un instant."
        )


def build_application() -> Application:
    """Construit l'application python-telegram-bot avec tous les handlers enregistrés."""
    application = Application.builder().token(settings.telegram_bot_token).build()

    application.add_handler(CommandHandler("start", start_handler))
    application.add_handler(CommandHandler("help", help_handler))
    application.add_handler(CommandHandler("reset", reset_handler))
    application.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, message_handler))

    return application
