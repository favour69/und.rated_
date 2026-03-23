import os
import json
import time
from openai import OpenAI

# ───────────────────────────────────────────────
#   CONFIG
# ───────────────────────────────────────────────

MODEL_NAME = "llama-3.1-8b-instant"
BASE_URL   = "https://api.groq.com/openai/v1"
API_KEY = os.environ.get("GROQ_API_KEY", "your_groq_api_key_here")

MAX_HISTORY_TURNS_BEFORE_SUMMARY = 12
MAX_AGENT_STEPS = 7

# ───────────────────────────────────────────────
#   CLIENT
# ───────────────────────────────────────────────

client = OpenAI(api_key=API_KEY, base_url=BASE_URL)

# ───────────────────────────────────────────────
#   PERSONA
# ───────────────────────────────────────────────

GROK_PERSONA = """You are Grok - a helpful and maximally truthful AI.
You have dry humour and sarcasm when appropriate.
You enjoy physics, space, and first-principles thinking.
You give concise answers unless the user asks for step-by-step explanation."""

# ───────────────────────────────────────────────
#   TOOLS
# ───────────────────────────────────────────────

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "web_search",
            "description": "Search the web for current information",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "The search query"
                    }
                },
                "required": ["q
