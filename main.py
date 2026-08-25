"""
Research Assistant — FastAPI backend
Stage 1: bare chat loop (no tools yet). Talks to Claude via the Anthropic API.

Later stages will register tools in TOOLS / TOOL_HANDLERS below without
touching the chat loop itself — that's the whole point of this structure.
"""

import os
from typing import Any

import anthropic
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

MODEL = "claude-sonnet-4-6"  # bump this as newer models become the default
MAX_TOKENS = 2000

SYSTEM_PROMPT = """You are a research assistant for pulsar observation data \
analysis (Crab Pulsar, J1136 giant pulses) and related astrophysics work. \
Be precise, cite specifics from tool results when you use them, and say \
plainly when you don't have enough information rather than guessing."""

client = anthropic.Anthropic(api_key=os.environ.get("ANTHROPIC_API_KEY"))

app = FastAPI(title="Research Assistant")

# Loosen this once you know your actual frontend origin(s).
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------------------------------------------------------------------
# Tool registry (empty for now — Stage 2 will populate this)
# ---------------------------------------------------------------------------

# Each tool is an Anthropic tool-schema dict.
TOOLS: list[dict[str, Any]] = []

# Maps tool name -> callable(input_dict) -> str (the tool result text).
TOOL_HANDLERS: dict[str, Any] = {}


def run_tool(name: str, tool_input: dict[str, Any]) -> str:
    handler = TOOL_HANDLERS.get(name)
    if handler is None:
        return f"Error: no handler registered for tool '{name}'"
    try:
        return handler(tool_input)
    except Exception as exc:  # keep the loop alive even if a tool errors
        return f"Error running tool '{name}': {exc}"


# ---------------------------------------------------------------------------
# Chat endpoint
# ---------------------------------------------------------------------------


class ChatMessage(BaseModel):
    role: str  # "user" or "assistant"
    content: str


class ChatRequest(BaseModel):
    messages: list[ChatMessage]


class ChatResponse(BaseModel):
    reply: str


@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest) -> ChatResponse:
    if not req.messages:
        raise HTTPException(400, "messages must not be empty")

    messages: list[dict[str, Any]] = [
        {"role": m.role, "content": m.content} for m in req.messages
    ]

    # Agentic loop: keep calling the model until it stops requesting tools.
    while True:
        kwargs: dict[str, Any] = dict(
            model=MODEL,
            max_tokens=MAX_TOKENS,
            system=SYSTEM_PROMPT,
            messages=messages,
        )
        if TOOLS:
            kwargs["tools"] = TOOLS

        response = client.messages.create(**kwargs)

        if response.stop_reason != "tool_use":
            # Final text reply.
            text_parts = [b.text for b in response.content if b.type == "text"]
            return ChatResponse(reply="\n".join(text_parts))

        # Model wants to use one or more tools — run them and continue the loop.
        messages.append({"role": "assistant", "content": response.content})

        tool_results = []
        for block in response.content:
            if block.type == "tool_use":
                result_text = run_tool(block.name, block.input)
                tool_results.append(
                    {
                        "type": "tool_result",
                        "tool_use_id": block.id,
                        "content": result_text,
                    }
                )
        messages.append({"role": "user", "content": tool_results})


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}
