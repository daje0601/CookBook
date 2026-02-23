"""
Claude Code Telegram Remote Bot

Telegram을 통해 서버에서 실행 중인 Claude Code CLI와 대화할 수 있게 해주는 봇.
각 사용자별로 독립적인 Claude Code 세션을 유지합니다.
"""

import asyncio
import json
import logging
import os
import signal
import time
from dataclasses import dataclass, field
from pathlib import Path

from telegram import Update
from telegram.ext import (
    Application,
    CommandHandler,
    MessageHandler,
    filters,
)
from telegram.constants import ParseMode, ChatAction

from session import ClaudeCodeSession

logging.basicConfig(
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    level=logging.INFO,
)
logger = logging.getLogger(__name__)

# ──────────────────────────────────────────────
# Configuration
# ──────────────────────────────────────────────
TELEGRAM_TOKEN = os.environ.get("TELEGRAM_BOT_TOKEN", "")
ALLOWED_USER_IDS: list[int] = json.loads(os.environ.get("ALLOWED_USER_IDS", "[]"))
WORKING_DIR = os.environ.get("CLAUDE_WORKING_DIR", os.getcwd())
SESSION_TIMEOUT = int(os.environ.get("SESSION_TIMEOUT", "3600"))  # seconds
MAX_MESSAGE_LENGTH = 4096  # Telegram message limit


@dataclass
class UserState:
    session: ClaudeCodeSession
    last_active: float = field(default_factory=time.time)


class ClaudeCodeBot:
    def __init__(self):
        self.sessions: dict[int, UserState] = {}

    def _is_authorized(self, user_id: int) -> bool:
        if not ALLOWED_USER_IDS:
            return True  # no whitelist = allow all
        return user_id in ALLOWED_USER_IDS

    def _get_or_create_session(self, user_id: int) -> ClaudeCodeSession:
        now = time.time()

        if user_id in self.sessions:
            state = self.sessions[user_id]
            # expire stale sessions
            if now - state.last_active > SESSION_TIMEOUT:
                logger.info("Session expired for user %s, creating new one", user_id)
                state.session.terminate()
                del self.sessions[user_id]
            else:
                state.last_active = now
                return state.session

        session = ClaudeCodeSession(working_dir=WORKING_DIR)
        self.sessions[user_id] = UserState(session=session, last_active=now)
        return session

    # ── Handlers ──────────────────────────────

    async def cmd_start(self, update: Update, context) -> None:
        user = update.effective_user
        if not self._is_authorized(user.id):
            await update.message.reply_text("You are not authorized to use this bot.")
            return

        await update.message.reply_text(
            f"Hello {user.first_name}!\n\n"
            "I'm a bridge to Claude Code running on a remote server.\n\n"
            "Commands:\n"
            "/new - Start a new conversation (reset session)\n"
            "/status - Check current session status\n"
            "/stop - Terminate current session\n\n"
            "Just send me any message and I'll forward it to Claude Code!"
        )

    async def cmd_new(self, update: Update, context) -> None:
        user_id = update.effective_user.id
        if not self._is_authorized(user_id):
            return

        if user_id in self.sessions:
            self.sessions[user_id].session.terminate()
            del self.sessions[user_id]

        await update.message.reply_text(
            "Session reset. Send a message to start a new conversation."
        )

    async def cmd_status(self, update: Update, context) -> None:
        user_id = update.effective_user.id
        if not self._is_authorized(user_id):
            return

        if user_id in self.sessions:
            state = self.sessions[user_id]
            alive = state.session.is_alive()
            elapsed = int(time.time() - state.last_active)
            await update.message.reply_text(
                f"Session active: {alive}\n"
                f"Last activity: {elapsed}s ago\n"
                f"Working dir: {WORKING_DIR}"
            )
        else:
            await update.message.reply_text("No active session.")

    async def cmd_stop(self, update: Update, context) -> None:
        user_id = update.effective_user.id
        if not self._is_authorized(user_id):
            return

        if user_id in self.sessions:
            self.sessions[user_id].session.terminate()
            del self.sessions[user_id]
            await update.message.reply_text("Session terminated.")
        else:
            await update.message.reply_text("No active session.")

    async def handle_message(self, update: Update, context) -> None:
        user_id = update.effective_user.id
        if not self._is_authorized(user_id):
            await update.message.reply_text("You are not authorized.")
            return

        text = update.message.text
        if not text:
            return

        # Show "typing" while Claude Code processes
        await update.message.chat.send_action(ChatAction.TYPING)

        session = self._get_or_create_session(user_id)

        try:
            # Run the blocking call in a thread so we don't freeze the bot
            response = await asyncio.get_event_loop().run_in_executor(
                None, session.send_message, text
            )
        except Exception as e:
            logger.error("Error communicating with Claude Code: %s", e)
            # If process died, clean up and let the user know
            if user_id in self.sessions:
                self.sessions[user_id].session.terminate()
                del self.sessions[user_id]
            await update.message.reply_text(
                f"Error from Claude Code session:\n```\n{e}\n```\n"
                "Session has been reset. Send a new message to start again.",
                parse_mode=ParseMode.MARKDOWN,
            )
            return

        if not response:
            await update.message.reply_text("(empty response from Claude Code)")
            return

        # Split long messages to respect Telegram's limit
        chunks = self._split_message(response)
        for chunk in chunks:
            try:
                await update.message.reply_text(
                    chunk, parse_mode=ParseMode.MARKDOWN
                )
            except Exception:
                # Fallback without markdown if parsing fails
                await update.message.reply_text(chunk)

    @staticmethod
    def _split_message(text: str) -> list[str]:
        if len(text) <= MAX_MESSAGE_LENGTH:
            return [text]

        chunks = []
        while text:
            if len(text) <= MAX_MESSAGE_LENGTH:
                chunks.append(text)
                break

            # Try to split at a newline
            split_pos = text.rfind("\n", 0, MAX_MESSAGE_LENGTH)
            if split_pos == -1:
                split_pos = MAX_MESSAGE_LENGTH

            chunks.append(text[:split_pos])
            text = text[split_pos:].lstrip("\n")

        return chunks

    def shutdown(self):
        for user_id, state in self.sessions.items():
            logger.info("Terminating session for user %s", user_id)
            state.session.terminate()
        self.sessions.clear()


def main():
    if not TELEGRAM_TOKEN:
        print("ERROR: Set TELEGRAM_BOT_TOKEN environment variable.")
        print("  export TELEGRAM_BOT_TOKEN='your-bot-token-here'")
        return

    bot = ClaudeCodeBot()

    app = Application.builder().token(TELEGRAM_TOKEN).build()

    app.add_handler(CommandHandler("start", bot.cmd_start))
    app.add_handler(CommandHandler("new", bot.cmd_new))
    app.add_handler(CommandHandler("status", bot.cmd_status))
    app.add_handler(CommandHandler("stop", bot.cmd_stop))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, bot.handle_message))

    def signal_handler(sig, frame):
        logger.info("Shutting down...")
        bot.shutdown()

    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)

    logger.info("Bot started. Working dir: %s", WORKING_DIR)
    logger.info(
        "Authorized users: %s",
        ALLOWED_USER_IDS if ALLOWED_USER_IDS else "ALL (no whitelist)",
    )

    app.run_polling(allowed_updates=Update.ALL_TYPES)


if __name__ == "__main__":
    main()
