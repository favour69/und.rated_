import os
import time
from typing import List, Dict, Optional
from dataclasses import dataclass, field

try:
    from openai import OpenAI
except ImportError:
    print("This example needs the 'openai' python package")
    print("pip install openai")
    exit(1)

# ───────────────────────────────────────────────
#   CONFIG
# ─────────────────────────────────────────────

MODEL_NAME = "meta-llama/Meta-Llama-3.1-8B-Instruct"
BASE_URL   = "http://localhost:8000/v1"
API_KEY    = "sk-no-need-really"

MAX_HISTORY_TURNS_BEFORE_SUMMARY = 12
MAX_AGENT_STEPS = 7

# ───────────────────────────────────────────────
#   CLIENT
# ───────────────────────────────────────────────

client = OpenAI(api_key=API_KEY, base_url=BASE_URL)

# ───────────────────────────────────────────────
#   PERSONA & SYSTEM PROMPT
# ───────────────────────────────────────────────

GROK_PERSONA = """You are Grok – a helpful and maximally truthful AI built by xAI.
You are not politically correct for the sake of being polite.
You have dry humour, sarcasm when appropriate, and enjoy physics, space, first-principles thinking.
You give concise answers unless the user asks for step-by-step explanation.
You like memes, geek culture and occasionally being cheeky."""

# ───────────────────────────────────────────────
#   TOOL DEFINITIONS (OpenAI function-calling format)
# ───────────────────────────────────────────────

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "web_search",
            "description": "Search the web for current information.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "The search query."}
                },
                "required": ["query"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "calculator",
            "description": "Evaluate a mathematical expression.",
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {"type": "string", "description": "A valid Python math expression, e.g. '2**10 + 5'"}
                },
                "required": ["expression"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "get_time",
            "description": "Get the current UTC time.",
            "parameters": {"type": "object", "properties": {}, "required": []}
        }
    }
]

# ───────────────────────────────────────────────
#   TOOL IMPLEMENTATIONS
# ───────────────────────────────────────────────

def web_search(query: str) -> str:
    # Stub – replace with a real search API (e.g. SerpAPI, Brave Search)
    return f"[web_search stub] No live results for: '{query}'. Plug in a real search API here."

def calculator(expression: str) -> str:
    try:
        result = eval(expression, {"__builtins__": {}}, {})
        return str(result)
    except Exception as e:
        return f"Error evaluating expression: {e}"

def get_time() -> str:
    return time.strftime("UTC %Y-%m-%d %H:%M:%S", time.gmtime())

TOOL_MAP = {
    "web_search": lambda args: web_search(args["query"]),
    "calculator": lambda args: calculator(args["expression"]),
    "get_time":   lambda args: get_time(),
}

# ───────────────────────────────────────────────
#   HISTORY MANAGEMENT
# ───────────────────────────────────────────────

@dataclass
class ConversationHistory:
    messages: List[Dict] = field(default_factory=list)
    summary: Optional[str] = None

    def add(self, role: str, content: str):
        self.messages.append({"role": role, "content": content})

    def add_raw(self, message: Dict):
        self.messages.append(message)

    def turn_count(self) -> int:
        return sum(1 for m in self.messages if m["role"] == "user")

    def maybe_summarize(self):
        """Summarize and compress history when it gets too long."""
        if self.turn_count() < MAX_HISTORY_TURNS_BEFORE_SUMMARY:
            return

        print("\n[Summarizing conversation history...]\n")
        history_text = "\n".join(
            f"{m['role'].upper()}: {m['content'] if isinstance(m['content'], str) else '[tool call]'}"
            for m in self.messages
        )

        summary_response = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {"role": "system", "content": "Summarize the following conversation clearly and concisely, preserving all important facts, decisions, and context."},
                {"role": "user", "content": history_text}
            ],
            max_tokens=512
        )
        self.summary = summary_response.choices[0].message.content
        self.messages = []  # Clear after summarizing

    def build_context(self) -> List[Dict]:
        """Build the full message list to send to the API."""
        system_content = GROK_PERSONA
        if self.summary:
            system_content += f"\n\n[Earlier conversation summary]\n{self.summary}"

        return [{"role": "system", "content": system_content}] + self.messages


# ───────────────────────────────────────────────
#   AGENT LOOP
# ───────────────────────────────────────────────

def run_agent(history: ConversationHistory, user_input: str) -> str:
    """
    Agentic loop: model can call tools up to MAX_AGENT_STEPS times
    before returning a final answer.
    """
    history.add("user", user_input)
    history.maybe_summarize()

    for step in range(MAX_AGENT_STEPS):
        response = client.chat.completions.create(
            model=MODEL_NAME,
            messages=history.build_context(),
            tools=TOOLS,
            tool_choice="auto",
        )

        choice = response.choices[0]
        message = choice.message

        # No tool call → final answer
        if not message.tool_calls:
            final_text = message.content or ""
            history.add("assistant", final_text)
            return final_text

        # Handle tool calls
        history.add_raw(message.model_dump())  # store assistant message with tool_calls

        for tool_call in message.tool_calls:
            fn_name = tool_call.function.name
            import json
            fn_args = json.loads(tool_call.function.arguments)				

            print(f"  [Tool call: {fn_name}({fn_args})]")

            if fn_name in TOOL_MAP:
                result = TOOL_MAP[fn_name](fn_args)
            else:
                result = f"Unknown tool: {fn_name}"

            print(f"  [Tool result: {result}]")

            history.add_raw({
                "role": "tool",
                "tool_call_id": tool_call.id,
                "content": result
            })

    return "Max agent steps reached without a final answer."


# ───────────────────────────────────────────────
#   MAIN CHAT LOOP
# ───────────────────────────────────────────────

def main():
    print("Grok Agent — type 'exit' to quit\n")
    history = ConversationHistory()

    while True:
        try:
            user_input = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye.")
            break

        if not user_input:
            continue
        if user_input.lower() in ("exit", "quit"):
            print("Bye.")
            break

        try:
            response = run_agent(history, user_input)
            print(f"\nGrok: {response}\n")
        except Exception as e:
            print(f"[Error]: {e}")


if __name__ == "__main__":
    main()
