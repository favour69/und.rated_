import os
import json
import logging
from openai import OpenAI
from telegram import Update
from telegram.ext import ApplicationBuilder, CommandHandler, MessageHandler, filters, ContextTypes

# ───────────────────────────────────────────────
#   CONFIG
# ───────────────────────────────────────────────

TELEGRAM_TOKEN = "7953794123:AAEEuPnQwOxgUcbv1-N6spePkXZK5lp2axI"
GROQ_API_KEY   = os.environ.get("GROQ_API_KEY", "your_groq_api_key_here")
MODEL_NAME     = "llama-3.3-70b-versatile"
BASE_URL       = "https://api.groq.com/openai/v1"

MAX_HISTORY    = 20
MAX_STEPS      = 7

# ───────────────────────────────────────────────
#   GROQ CLIENT
# ───────────────────────────────────────────────

client = OpenAI(api_key=GROQ_API_KEY, base_url=BASE_URL)

# ───────────────────────────────────────────────
#   PERSONA
# ───────────────────────────────────────────────

PERSONA = """You are Grok - a helpful and maximally truthful AI.
You have dry humour and sarcasm when appropriate.
You enjoy physics, space, and first-principles thinking.
You give concise answers unless the user asks for step-by-step explanation."""

# ───────────────────────────────────────────────
#   MEMORY (per user)
# ───────────────────────────────────────────────

user_histories = {}

# ───────────────────────────────────────────────
#   TOOLS
# ───────────────────────────────────────────────

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "calculate",
            "description": "Evaluate a math expression",
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {
                        "type": "string",
                        "description": "Math expression to evaluate e.g. 2 + 2"
                    }
                },
                "required": ["expression"]
            }
        }
    }
]

# ───────────────────────────────────────────────
#   TOOL HANDLER
# ───────────────────────────────────────────────

def handle_tool(name: str, args: dict) -> str:
    if name == "calculate":
        try:
            result = eval(args["expression"], {"__builtins__": {}})
            return f"Result: {result}"
        except Exception as e:
            return f"Math error: {e}"
    return "Unknown tool."

# ───────────────────────────────────────────────
#   AGENT
# ───────────────────────────────────────────────

def run_agent(history: list, user_input: str) -> str:
    history.append({"role": "user", "content": user_input})

    for step in range(MAX_STEPS):
        response = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[{"role": "system", "content": PERSONA}] + history,
            tools=TOOLS,
            tool_choice="auto"
        )

        message = response.choices[0].message

        if not message.tool_calls:
            reply = message.content
            history.append({"role": "assistant", "content": reply})
            return reply

        history.append({
            "role": "assistant",
            "content": message.content or "",
            "tool_calls": [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {
                        "name": tc.function.name,
                        "arguments": tc.function.arguments
                    }
                }
                for tc in message.tool_calls
            ]
        })

        for tc in message.tool_calls:
            args = json.loads(tc.function.arguments)
            result = handle_tool(tc.function.name, args)
            history.append({
                "role": "tool",
                "tool_call_id": tc.id,
                "content": result
            })

    return "I reached my thinking limit. Please rephrase your question."

# ───────────────────────────────────────────────
#   TELEGRAM HANDLERS
# ───────────────────────────────────────────────

async def start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text(
        "Hey! I'm Grok — your AI assistant.\nJust type anything to start chatting.\nUse /clear to reset our conversation."
    )

async def clear(update: Update, context: ContextTypes.DEFAULT_TYPE):
    user_id = update.effective_user.id
    user_histories[user_id] = []
    await update.message.reply_text("Conversation cleared. Fresh start!")

async def handle_message(update: Update, context: ContextTypes.DEFAULT_TYPE):
    user_id = update.effective_user.id
    user_input = update.message.text

    if user_id not in user_histories:
        user_histories[user_id] = []

    history = user_histories[user_id]

    # Trim history if too long
    if len(history) > MAX_HISTORY:
        history = history[-MAX_HISTORY:]
        user_histories[user_id] = history

    await context.bot.send_chat_action(
        chat_id=update.effective_chat.id,
        action="typing"
    )

    try:
        reply = run_agent(history, user_input)
        await update.message.reply_text(reply)
    except Exception as e:
        await update.message.reply_text(f"Error: {e}")

# ───────────────────────────────────────────────
#   MAIN
# ───────────────────────────────────────────────

logging.basicConfig(level=logging.WARNING)

def main():
    print("Grok Telegram Bot is running...")
    app = ApplicationBuilder().token(TELEGRAM_TOKEN).build()
    app.add_handler(CommandHandler("start", start))
    app.add_handler(CommandHandler("clear", clear))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_message))
    app.run_polling()

if __name__ == "__main__":
    main()
