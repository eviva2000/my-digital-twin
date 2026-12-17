from openai import OpenAI
from context import TWIN_SYSTEM_PROMPT
from tools import tools, handle_tool_calls
from styles import CSS, JS, EXAMPLES
from dotenv import load_dotenv
import gradio as gr

load_dotenv(override=True)

MODEL_NAME = "gpt-5.4-mini"

# How many earlier chat messages (user + assistant) are sent to the model.
# 10 messages = the last 5 exchanges.
MAX_HISTORY_MESSAGES = 10

openai = OpenAI()

system = [{"role": "system", "content": TWIN_SYSTEM_PROMPT}]


def trim_history(history):
    """Keep the most recent messages, starting on a user message."""
    recent = list(history[-MAX_HISTORY_MESSAGES:])
    while recent and recent[0].get("role") != "user":
        recent.pop(0)
    return recent


def log_usage(usage, call_number, totals):
    """Print one call's token usage and add it to the turn's totals."""
    details = usage.prompt_tokens_details
    cached = (details.cached_tokens or 0) if details else 0
    totals["in"] += usage.prompt_tokens
    totals["cached"] += cached
    totals["out"] += usage.completion_tokens
    print(
        f"[tokens] call {call_number}: in={usage.prompt_tokens} "
        f"(cached={cached}) out={usage.completion_tokens}",
        flush=True,
    )


def chat(message, history):
    trimmed = trim_history(history)
    messages = system + trimmed + [{"role": "user", "content": message}]
    totals = {"in": 0, "cached": 0, "out": 0}
    calls = 1
    response = openai.chat.completions.create(model=MODEL_NAME, messages=messages, tools=tools)
    log_usage(response.usage, calls, totals)
    while response.choices[0].finish_reason == "tool_calls":
        message = response.choices[0].message
        tool_calls = message.tool_calls
        results = handle_tool_calls(tool_calls)
        messages.append(message)
        messages.extend(results)
        calls += 1
        response = openai.chat.completions.create(model=MODEL_NAME, messages=messages, tools=tools)
        log_usage(response.usage, calls, totals)
    print(
        f"[tokens] turn total: {calls} calls, in={totals['in']} "
        f"(cached={totals['cached']}) out={totals['out']}, "
        f"history sent={len(trimmed)}/{len(history)} messages",
        flush=True,
    )
    return response.choices[0].message.content


if __name__ == "__main__":
    gr.ChatInterface(
        chat,
        examples=EXAMPLES,
        title="Digital Twin",
        description="Talk to my AI twin about my career",
        chatbot=gr.Chatbot(show_label=False),
    ).launch(css=CSS, js=JS, theme=gr.themes.Base())
