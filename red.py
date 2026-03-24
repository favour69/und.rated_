import os
import json
import time
from openai import OpenAI

# ───────────────────────────────────────────────
#   CONFIG
# ───────────────────────────────────────────────

MODEL_NAME = "llama-3.1-8b-instant"
BASE_URL   = "https://api.groq.com/openai/v1"
API_KEY    = os.environ.get("GROQ_API_KEY", "your_groq_api_key_here")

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
                "required": ["query"]
            }
        }
    },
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
#   TOOL HANDLERS
# ───────────────────────────────────────────────

def handle_tool(name: str, args: dict) -> str:
    if name == "web_search":
        return f"Web search is not available. Answer from training knowledge about: {args['query']}"
    
    elif name == "calculate":
        try:
            result = eval(args["expression"], {"__builtins__": {}})
            return f"Result: {result}"
        except Exception as e:
            return f"Math error: {e}"
    
    return "Unknown tool."

# ───────────────────────────────────────────────
#   SUMMARIZER
# ───────────────────────────────────────────────

def summarize_history(history: list) -> list:
    print("[Summarizing old messages to save memory...]")
    conversation_text = ""
    for msg in history:
        role = msg["role"]
        content = msg.get("content") or ""
        conversation_text += f"{role}: {content}\n"

    summary_response = client.chat.completions.create(
        model=MODEL_NAME,
        messages=[
            {"role": "user", "content": f"Summarize this conversation briefly:\n\n{conversation_text}"}
        ]
    )
    summary = summary_response.choices[0].message.content
    return [{"role": "system", "content": f"Earlier conversation summary: {summary}"}]

# ───────────────────────────────────────────────
#   AGENT LOOP
# ───────────────────────────────────────────────

def run_agent(history: list, user_input: str) -> str:
    history.append({"role": "user", "content": user_input})

    for step in range(MAX_AGENT_STEPS):
        response = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[{"role": "system", "content": GROK_PERSONA}] + history,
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
#   MAIN CHAT LOOP
# ───────────────────────────────────────────────

def main():
    print("\n  Grok Agent — type 'exit' to quit\n")
    history = []

    while True:
        try:
            user_input = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye.")
            break

        if not user_input:
            continue
        if user_input.lower() in ("exit", "quit", "bye"):
            print("Bye.")
            break

        if len(history) >= MAX_HISTORY_TURNS_BEFORE_SUMMARY * 2:
            history = summarize_history(history)

        try:
            reply = run_agent(history, user_input)
            print(f"Grok: {reply}\n")
        except Exception as e:
            print(f"[Error]: {e}\n")

if __name__ == "__main__":
    main()
