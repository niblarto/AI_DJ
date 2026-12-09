"""Ollama tool-calling with mcp-searxng, for the Coach's web search.

The service starts mcp-searxng (stdio) per request, hands its search/read tools
to the local Qwen model through Ollama's tool-calling API, and runs the loop:
the model decides what to search, may read a page, and finally answers.

Setup (once):  npm install --prefix E:\\Code\\AI_DJ\\tools mcp-searxng
               pip install mcp
"""

from __future__ import annotations

import asyncio
import datetime
import os
import re
import shutil
from pathlib import Path

import requests

from .llm import COACH_NUM_CTX, OLLAMA_URL, OllamaError
from .websearch import SEARXNG_URL

MCP_SCRIPT = Path(os.environ.get(
    "MCP_SEARXNG_SCRIPT",
    Path(__file__).resolve().parent.parent / "tools" / "node_modules" / "mcp-searxng" / "dist" / "cli.js",
))
NODE = os.environ.get("MCP_SEARXNG_NODE") or shutil.which("node") or r"C:\Program Files\nodejs\node.exe"

# Only these two of mcp-searxng's tools are offered; a 9B model does better
# with a short menu.
TOOLS = ("searxng_web_search", "web_url_read")
MAX_ROUNDS = 4            # model turns that may call tools before it must answer
MAX_TOOL_CHARS = 6000     # per tool result fed back to the model

_HINT_COMMON = (
    "Use short, specific queries (search again with a different query if the first results are weak). "
    "Read a page with web_url_read only if the snippets aren't enough. Then answer, citing sources inline as "
    "[1], [2]... in the order you used them, and tie what you found back to this athlete's own numbers. "
    "If the searches find nothing useful, say so."
)

# The user pressed the 🌐 button: searching is mandatory.
SEARCH_HINT_REQUIRED = (
    "\n\n### WEB SEARCH\n"
    "You have tools to search the web (searxng_web_search) and read a page (web_url_read). Today is {today}.\n"
    "The user pressed the web-search button, so you MUST call searxng_web_search at least once before answering - "
    "never answer from memory alone. " + _HINT_COMMON
)

# Normal chat: the tools are there and the model decides.
SEARCH_HINT_AUTO = (
    "\n\n### WEB SEARCH\n"
    "You CAN search the internet: you have tools to search the web (searxng_web_search) and read a page (web_url_read). "
    "Today is {today}. Never say you can't browse or search - call the tool instead.\n"
    "Search whenever the question depends on information outside the training data above: race results, event details, "
    "news, anything dated recently or after your training, products, current guidance or research, facts you aren't sure of, "
    "or when the user asks you to look something up. Do NOT search for questions the training data answers "
    "(the athlete's own runs, times, paces, zones, plans - anything about \"my\"/\"me\"/\"I\") or for casual conversation: "
    "check the training data first and answer from it directly, without searching. " + _HINT_COMMON
)


class McpSearchError(RuntimeError):
    pass


def _ollama_tool(tool) -> dict:
    return {
        "type": "function",
        "function": {
            "name": tool.name,
            "description": (tool.description or "")[:600],
            "parameters": tool.input_schema,
        },
    }


def _sources_from(name: str, args: dict, text: str) -> list[dict]:
    if name == "web_url_read":
        url = args.get("url")
        return [{"title": url, "url": url}] if url else []
    out = []
    for block in re.split(r"\n\n(?=Title: )", text):
        title = re.search(r"^Title: (.+)$", block, re.M)
        url = re.search(r"^URL: (\S+)$", block, re.M)
        if title and url:
            out.append({"title": title.group(1).strip(), "url": url.group(1)})
    return out


def _ollama_chat(model: str, messages: list[dict], tools: list[dict] | None, temperature: float, timeout: int, think: bool = False) -> dict:
    payload = {
        "model": model,
        "messages": messages,
        "stream": False,
        # Thinking on for reports (slower, careful with numbers); off for chat.
        "think": think,
        "options": {"temperature": temperature, "num_ctx": COACH_NUM_CTX, "num_predict": 8192 if think else 2048},
    }
    if tools:
        payload["tools"] = tools
    from .llm import release_llampere
    release_llampere()  # give the GPU back to Ollama if Qwen4 had it
    try:
        resp = requests.post(f"{OLLAMA_URL}/api/chat", json=payload, timeout=timeout)
    except requests.ConnectionError as e:
        raise OllamaError(f"Cannot reach Ollama at {OLLAMA_URL} - is it running?") from e
    if resp.status_code == 404:
        raise OllamaError(f"Model '{model}' not found - run: ollama pull {model}")
    if resp.status_code == 400 and "tools" in resp.text.lower():
        raise McpSearchError(f"Model '{model}' doesn't support tool calling")
    resp.raise_for_status()
    return resp.json().get("message") or {}


async def _run(system: str, messages: list[dict], model: str, temperature: float, timeout: int, required: bool, think: bool) -> dict:
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    if not MCP_SCRIPT.exists():
        raise McpSearchError(f"mcp-searxng not installed ({MCP_SCRIPT}) - run: npm install --prefix tools mcp-searxng")
    params = StdioServerParameters(command=NODE, args=[str(MCP_SCRIPT)], env={"SEARXNG_URL": SEARXNG_URL})

    sources: list[dict] = []
    calls: list[str] = []
    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            tools = [_ollama_tool(t) for t in (await session.list_tools()).tools if t.name in TOOLS]
            if not tools:
                raise McpSearchError("mcp-searxng exposed no search tools")

            convo = [
                {
                    "role": "system",
                    "content": system + (SEARCH_HINT_REQUIRED if required else SEARCH_HINT_AUTO).format(
                        today=datetime.date.today().strftime("%A %d %B %Y")
                    ),
                },
                *messages,
            ]
            for round_no in range(MAX_ROUNDS + 1):
                # Last round: no tools offered, so the model has to answer.
                msg = await asyncio.to_thread(
                    _ollama_chat, model, convo, tools if round_no < MAX_ROUNDS else None, temperature, timeout, think
                )
                tool_calls = msg.get("tool_calls") or []
                if not tool_calls and not calls:
                    # Answered without searching despite the instruction: nudge once.
                    if required and round_no == 0:
                        convo.append(msg)
                        convo.append({"role": "user", "content": "Before answering, call searxng_web_search with a good query for my question."})
                        continue
                if not tool_calls:
                    reply = (msg.get("content") or "").strip()
                    if not reply:
                        raise OllamaError("Model returned an empty reply")
                    seen, uniq = set(), []
                    for s in sources:
                        if s["url"] not in seen:
                            seen.add(s["url"])
                            uniq.append(s)
                    return {"reply": reply, "sources": uniq, "calls": calls}

                convo.append(msg)
                for call in tool_calls:
                    fn = call.get("function") or {}
                    name, args = fn.get("name", ""), fn.get("arguments") or {}
                    if name not in TOOLS:
                        text = f"Unknown tool '{name}'. Available: {', '.join(TOOLS)}."
                    else:
                        calls.append(f"{name}({args.get('query') or args.get('url') or ''})")
                        try:
                            res = await session.call_tool(name, args)
                            text = "\n".join(c.text for c in res.content if getattr(c, "text", None))
                            if res.is_error:
                                text = f"Tool error: {text}"
                            else:
                                # only what the model actually sees (it truncates below)
                                sources.extend(_sources_from(name, args, text[:MAX_TOOL_CHARS]))
                        except Exception as e:  # tell the model, let it recover
                            text = f"Tool error: {e}"
                    convo.append({"role": "tool", "tool_name": name, "content": text[:MAX_TOOL_CHARS]})
    raise McpSearchError("tool loop ended without an answer")


def chat_text_with_search(
    system: str, messages: list[dict], model: str, temperature: float = 0.6, timeout: int = 300, required: bool = True, think: bool = False
) -> dict:
    """One Coach reply where the model can call mcp-searxng's tools.
    required=True forces at least one search (the 🌐 button); False leaves it
    to the model (normal chat). Returns {"reply", "sources", "calls"}.
    Raises McpSearchError/OllamaError."""
    from .llm import _PROMPT_LOG_CHARS, _log_llm_call
    import time

    last_user = next((m["content"] for m in reversed(messages) if m.get("role") == "user"), "")
    entry = {
        "ts": datetime.datetime.now().isoformat(timespec="seconds"),
        "model": model,
        "kind": "coach",
        "system": system[:_PROMPT_LOG_CHARS],
        "prompt": ("[Coach + web tools] " if required else "[Coach + optional web tools] ") + last_user[:_PROMPT_LOG_CHARS],
    }
    start = time.monotonic()
    try:
        out = asyncio.run(_run(system, messages, model, temperature, timeout, required, think))
    except Exception as e:
        entry.update(ok=False, error=str(e)[:300], durationMs=int((time.monotonic() - start) * 1000))
        _log_llm_call(entry)
        raise
    entry.update(ok=True, durationMs=int((time.monotonic() - start) * 1000), tools=out["calls"])
    _log_llm_call(entry)
    return out
