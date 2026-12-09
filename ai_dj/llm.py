"""Chat-JSON client for the three backends the mixer can use: a local Ollama
model, the Claude API, or the Gemini API. All expose the same
chat_json(system, user, model, temperature) -> dict shape, so callers
(selector.py) don't need to know which backend is live.
"""

import json
import os
import sqlite3
import threading

import requests

OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434")
DEFAULT_MODEL = os.environ.get("AI_DJ_MODEL", "qwen3.5:9b")

# llamAmpere (llama.cpp fork, OpenAI-compatible llama-server) running the
# Qwen4-35B-A3B 10GB model. Any model name starting with "qwen4" or
# "llamampere" routes here instead of Ollama. See README "llamAmpere".
LLAMPERE_URL = os.environ.get("LLAMPERE_URL", "http://127.0.0.1:8080")
LLAMPERE_PREFIXES = ("qwen4", "llamampere")

# Claude models selectable from Settings. Sonnet 5 is the default per
# SKILL.md guidance for cost-sensitive production workloads; Opus is offered
# for users who want the ceiling.
CLAUDE_MODELS = {
    "claude-sonnet-5": "Sonnet 5",
    "claude-opus-4-8": "Opus 4.8",
    "claude-haiku-4-5": "Haiku 4.5",
}
DEFAULT_CLAUDE_MODEL = "claude-sonnet-5"
DEFAULT_CLAUDE_EFFORT = "medium"
CLAUDE_EFFORTS = ("low", "medium", "high", "xhigh", "max")

# Gemini models selectable from Settings — Flash tier only: gemini-2.5-pro
# has no free-tier access, and these two cover fast/cheap vs a bit more
# capable while staying on the free tier.
# Gemini 2.5 was withdrawn for new API users (404 "no longer available"), so
# the 3.x Flash models are offered; the 2.5 IDs stay listed so older saved
# settings still route to Gemini.
GEMINI_MODELS = {
    "gemini-3.8-flash": "Flash 3.8",
    "gemini-3.5-flash-lite": "Flash 3.5 Lite",
    "gemini-2.5-flash": "Flash 2.5 (retired)",
    "gemini-2.5-flash-lite": "Flash 2.5 Lite (retired)",
}
DEFAULT_GEMINI_MODEL = "gemini-3.8-flash"

# Rough $/1M token pricing for the session cost estimate shown in Settings —
# not billing-accurate (no cache discount applied), just a ballpark. Gemini
# free-tier calls cost $0; these are the paid-tier rates for reference if
# usage moves off the free tier.
_CLAUDE_PRICING = {
    "claude-sonnet-5": (3.00, 15.00),
    "claude-opus-4-8": (5.00, 25.00),
    "claude-haiku-4-5": (1.00, 5.00),
}
_GEMINI_PRICING = {
    "gemini-2.5-flash": (0.30, 2.50),
    "gemini-2.5-flash-lite": (0.10, 0.40),
}
_PRICING = {**_CLAUDE_PRICING, **_GEMINI_PRICING}


class OllamaError(RuntimeError):
    pass


class ClaudeError(RuntimeError):
    pass


class GeminiError(RuntimeError):
    pass


def is_claude_model(model: str) -> bool:
    return model in CLAUDE_MODELS


def is_gemini_model(model: str) -> bool:
    return model in GEMINI_MODELS


# ── Usage tracking (hosted providers: Claude, Gemini) ────────────────────────
# Persisted to a row in the Running app's shared pacesync.db (kv_config
# table, key "ai_dj_usage") rather than kept in memory: mixes run as a
# short-lived `ai_dj_bridge.py` subprocess per mix (no long-running service
# process to hold counters across calls) when built on the Pi directly, so a
# durable store is the only thing that accumulates across mixes. "Session"
# here means "since this was last cleared", not a provider-account concept —
# the mixer calls the API with a key, which has no claude.ai/aistudio-style
# session limit; token/cost counters are what applies. Keyed by model, since
# each has different per-token pricing.
#
# _usage_lock only ever protected concurrent threads within one process —
# moot here since each mix build is its own fresh subprocess anyway; SQLite's
# busy_timeout (set on both this and the Node side) is what actually
# protects a write here from colliding with the Running app's own reads.

_usage_lock = threading.Lock()
_usage_db_path = os.environ.get(
    "AI_DJ_DB_PATH",
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "pacesync.db"),
)
_USAGE_KEY = "ai_dj_usage"


def _usage_connect() -> sqlite3.Connection:
    conn = sqlite3.connect(_usage_db_path, timeout=5)
    conn.execute("PRAGMA busy_timeout = 5000")
    # Idempotent — matches lib/db.ts's schema exactly, in case this
    # subprocess runs before the Node app has ever opened the DB.
    conn.execute("CREATE TABLE IF NOT EXISTS kv_config (key TEXT PRIMARY KEY, value_json TEXT NOT NULL)")
    return conn


def _save_usage(usage: dict[str, dict]) -> None:
    conn = _usage_connect()
    try:
        conn.execute(
            "INSERT INTO kv_config (key, value_json) VALUES (?, ?) "
            "ON CONFLICT(key) DO UPDATE SET value_json = excluded.value_json",
            (_USAGE_KEY, json.dumps(usage)),
        )
        conn.commit()
    finally:
        conn.close()


def _record_usage(model: str, input_tokens: int, output_tokens: int):
    with _usage_lock:
        usage = get_usage()
        u = usage.setdefault(model, {"input_tokens": 0, "output_tokens": 0, "requests": 0, "errors": 0})
        u["input_tokens"] += input_tokens
        u["output_tokens"] += output_tokens
        u["requests"] += 1
        try:
            _save_usage(usage)
        except sqlite3.Error:
            pass  # usage tracking is best-effort — never fail the mix over it


def _record_error(model: str, message: str):
    # A failed call (rate limit, quota, network) never reaches _record_usage
    # since there's no response to read tokens from — without this, a model
    # that's 429ing all day silently shows "no calls made" in Settings.
    with _usage_lock:
        usage = get_usage()
        u = usage.setdefault(model, {"input_tokens": 0, "output_tokens": 0, "requests": 0, "errors": 0})
        u["errors"] += 1
        u["last_error"] = message[:300]
        try:
            _save_usage(usage)
        except sqlite3.Error:
            pass


def get_usage() -> dict[str, dict]:
    try:
        conn = _usage_connect()
        try:
            row = conn.execute("SELECT value_json FROM kv_config WHERE key = ?", (_USAGE_KEY,)).fetchone()
        finally:
            conn.close()
        return json.loads(row[0]) if row else {}
    except (sqlite3.Error, FileNotFoundError, json.JSONDecodeError):
        return {}


# Back-compat alias — earlier code/routes referred to this as Claude-only
# before Gemini usage was tracked in the same file.
get_claude_usage = get_usage


def estimate_cost_usd(model: str, usage: dict) -> float:
    in_price, out_price = _PRICING.get(model, (0.0, 0.0))
    return (usage["input_tokens"] / 1_000_000) * in_price + (usage["output_tokens"] / 1_000_000) * out_price


# ── Ollama backend ────────────────────────────────────────────────────────────

def _chat_json_ollama(system: str, user: str, model: str, temperature: float, timeout: int) -> tuple[dict, str]:
    release_llampere()
    try:
        resp = requests.post(
            f"{OLLAMA_URL}/api/chat",
            json={
                "model": model,
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                "format": "json",
                "stream": False,
                # Reasoning models (qwen3.5, deepseek-r1, etc.) route their
                # output into message.thinking instead of message.content by
                # default — with a hidden reasoning budget eating num_predict,
                # content comes back empty. think:false forces direct output.
                "think": False,
                # num_ctx: the default 4096 truncates large candidate-pool prompts,
                # which makes the model loop; num_predict caps runaway JSON output.
                # 9728 is the measured ceiling for mistral-nemo:12b to stay 100% on a
                # 10GB GPU (10240 already spills ~7% to CPU) - see README Setup notes.
                "options": {
                    "temperature": temperature,
                    "num_ctx": 9728,
                    "num_predict": 4096,
                },
            },
            timeout=timeout,
        )
    except requests.ConnectionError as e:
        raise OllamaError(
            f"Cannot reach Ollama at {OLLAMA_URL} - is it running? (`ollama serve` "
            "or launch the Ollama app)"
        ) from e

    if resp.status_code == 404:
        raise OllamaError(f"Model '{model}' not found - run: ollama pull {model}")
    resp.raise_for_status()

    content = resp.json().get("message", {}).get("content", "")
    try:
        return json.loads(content), content
    except json.JSONDecodeError as e:
        raise OllamaError(f"Model returned non-JSON output: {content[:200]!r}") from e


# ── llamAmpere backend (OpenAI-compatible llama-server) ───────────────────────

def is_llampere_model(model: str) -> bool:
    return (model or "").lower().startswith(LLAMPERE_PREFIXES)


# Qwen3.5 stays the default; set AI_DJ_MODEL=qwen4-35b-a3b to make Qwen4 the
# service default (the Pi's Settings model choice overrides it per request).


def _strip_think(text: str) -> str:
    import re
    text = re.sub(r"<think>.*?</think>", "", text or "", flags=re.S)
    # Unterminated block (output cut off while thinking): drop it all.
    if "<think>" in text:
        text = text.split("<think>", 1)[0]
    return text.strip()


# The 3080 can't hold Ollama's model and llama-server at once, so the two are
# swapped on demand: a qwen4 request starts llama-server (after unloading
# Ollama's models); the next Ollama request stops it again.
LLAMPERE_DIR = os.environ.get("LLAMPERE_DIR", r"C:\LLM\llamampere")
LLAMPERE_MODEL_FILE = os.environ.get("LLAMPERE_MODEL_FILE", r"C:\LLM\models\qwen4\Qwen4-35B-A3B-ATX-10GB-3.1bpw.gguf")
LLAMPERE_MODEL_NAME = "qwen4-35b-a3b"
_llampere_lock = threading.Lock()


def llampere_installed() -> bool:
    return os.path.exists(LLAMPERE_MODEL_FILE)


def _llampere_up() -> bool:
    try:
        return requests.get(f"{LLAMPERE_URL}/health", timeout=2).status_code == 200
    except requests.RequestException:
        return False


def _llampere_running() -> bool:
    try:
        requests.get(f"{LLAMPERE_URL}/health", timeout=2)
        return True  # any HTTP answer (even 503 while loading) means a server is there
    except requests.RequestException:
        return False


LLAMPERE_AUTOSTART = os.environ.get("LLAMPERE_AUTOSTART", "1") == "1"


def _unload_ollama():
    """Free the GPU: unload whatever Ollama has resident and wait for it."""
    import time

    try:
        for m in requests.get(f"{OLLAMA_URL}/api/ps", timeout=3).json().get("models", []):
            requests.post(f"{OLLAMA_URL}/api/generate", json={"model": m["name"], "keep_alive": 0}, timeout=15)
        for _ in range(20):
            if not requests.get(f"{OLLAMA_URL}/api/ps", timeout=3).json().get("models"):
                break
            time.sleep(1)
        time.sleep(3)
    except Exception:
        pass


def _ensure_llampere(boot_timeout: int = 300):
    """Make sure llama-server is answering. It can't be launched from the
    LocalSystem service (CUDA out-of-memory in session 0), so by default the
    user starts C:/LLM/start-qwen4.ps1; set LLAMPERE_AUTOSTART=1 to have the
    service try anyway (works when the service runs as the desktop user)."""
    import subprocess
    import time

    with _llampere_lock:
        if _llampere_up():
            return
        proc = None
        if not _llampere_running():
            if not llampere_installed():
                raise OllamaError(f"Qwen4 model file not found at {LLAMPERE_MODEL_FILE}")
            _unload_ollama()
            if not LLAMPERE_AUTOSTART:
                raise OllamaError("Qwen4 isn't running - Ollama has been unloaded; start C:/LLM/start-qwen4.ps1 on the PC, then retry")
            import glob

            flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) | getattr(subprocess, "DETACHED_PROCESS", 0)
            exes = glob.glob(os.path.join(LLAMPERE_DIR, "**", "llama-server.exe"), recursive=True)
            if not exes:
                raise OllamaError(f"llama-server.exe not found under {LLAMPERE_DIR}")
            ple = os.path.join(os.path.dirname(LLAMPERE_MODEL_FILE), "qwen4_ple_q8_0.gguf")
            cmd = [exes[0], "-m", LLAMPERE_MODEL_FILE, "--ple", ple, "-c", "131072", "-np", "1",
                   "-fa", "on", "-ctk", "sjkvarn4", "-ctv", "sjkvarn4", "--cpu-moe", "--moe-cache", "auto",
                   "--host", "127.0.0.1", "--port", LLAMPERE_URL.rsplit(":", 1)[-1].strip("/")]
            log = open(os.path.join(LLAMPERE_DIR, "..", "llama-server.log"), "wb")
            proc = subprocess.Popen(cmd, cwd=os.path.dirname(exes[0]), creationflags=flags, close_fds=True,
                                    stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
        deadline = time.monotonic() + boot_timeout
        while time.monotonic() < deadline:
            if _llampere_up():
                return
            if proc is not None and proc.poll() is not None:
                raise OllamaError(f"llama-server exited during startup (code {proc.returncode}) - see C:/LLM/llama-server.log")
            time.sleep(2)
        raise OllamaError("llamAmpere did not become ready in time (model still loading, or it failed to start)")


def release_llampere():
    """Stop llama-server (if running) so Ollama can have the GPU back."""
    import subprocess

    with _llampere_lock:
        if not _llampere_running():
            return
        subprocess.run(["taskkill", "/IM", "llama-server.exe", "/F"], capture_output=True,
                       creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))


def _llampere_post(messages: list[dict], temperature: float, max_tokens: int, think: bool,
                   json_mode: bool, timeout: int) -> str:
    body = {
        "model": "qwen4",  # llama-server serves its one loaded model whatever the name
        "messages": messages,
        "temperature": temperature,
        "top_p": 0.95,
        "top_k": 20,
        "max_tokens": max_tokens,
        "stream": False,
        # Qwen-style switch; servers that don't know it ignore it, and
        # _strip_think removes any <think> block that still appears.
        "chat_template_kwargs": {"enable_thinking": bool(think)},
    }
    if json_mode:
        body["response_format"] = {"type": "json_object"}
    _ensure_llampere()
    try:
        resp = requests.post(f"{LLAMPERE_URL}/v1/chat/completions", json=body, timeout=timeout)
    except requests.ConnectionError as e:
        raise OllamaError(
            f"Cannot reach llamAmpere at {LLAMPERE_URL} - is the llama-server running? "
            "(start C:\\LLM\\start-qwen4.ps1)"
        ) from e
    if resp.status_code >= 400:
        raise OllamaError(f"llamAmpere error {resp.status_code}: {resp.text[:200]}")
    msg = (resp.json().get("choices") or [{}])[0].get("message", {})
    return _strip_think(msg.get("content") or "")


def _chat_json_llampere(system: str, user: str, temperature: float, timeout: int) -> tuple[dict, str]:
    content = _llampere_post(
        [{"role": "system", "content": system}, {"role": "user", "content": user}],
        temperature, 4096, False, True, timeout,
    )
    try:
        return json.loads(content), content
    except json.JSONDecodeError:
        # Tolerate prose or code fences around the object.
        a, b = content.find("{"), content.rfind("}")
        if a >= 0 and b > a:
            try:
                return json.loads(content[a:b + 1]), content
            except json.JSONDecodeError:
                pass
        raise OllamaError(f"Model returned non-JSON output: {content[:200]!r}")


def _chat_text_llampere(system: str, messages: list[dict], temperature: float, timeout: int, think: bool) -> str:
    text = _llampere_post(
        [{"role": "system", "content": system}, *messages],
        1.0 if think else temperature, 12288 if think else 2048, think, False, timeout,
    )
    if not text:
        raise OllamaError("Model returned an empty reply")
    return text


# ── Claude backend ────────────────────────────────────────────────────────────

_claude_client = None
_claude_client_lock = threading.Lock()


def _get_claude_client():
    global _claude_client
    with _claude_client_lock:
        if _claude_client is None:
            try:
                import anthropic
            except ImportError as e:
                raise ClaudeError("anthropic package not installed - run: pip install anthropic") from e
            api_key = os.environ.get("ANTHROPIC_API_KEY")
            if not api_key:
                from .claude_config import load_claude_api_key
                api_key = load_claude_api_key()
            if not api_key:
                raise ClaudeError("No Claude API key configured (Settings -> AI DJ -> Claude)")
            _claude_client = anthropic.Anthropic(api_key=api_key)
    return _claude_client


def _chat_json_claude(system: str, user: str, model: str, effort: str, timeout: int) -> tuple[dict, str]:
    client = _get_claude_client()
    try:
        response = client.messages.create(
            model=model,
            max_tokens=4096,
            system=system,
            messages=[{"role": "user", "content": user}],
            output_config={
                "effort": effort,
                "format": {
                    "type": "json_schema",
                    "schema": {"type": "object"},
                },
            },
            timeout=timeout,
        )
    except Exception as e:
        _record_error(model, str(e))
        raise ClaudeError(f"Claude API request failed: {e}") from e

    _record_usage(model, response.usage.input_tokens, response.usage.output_tokens)

    if response.stop_reason == "refusal":
        _record_error(model, "safety refusal")
        raise ClaudeError("Claude declined the request (safety refusal)")

    text = next((b.text for b in response.content if b.type == "text"), "")
    try:
        return json.loads(text), text
    except json.JSONDecodeError as e:
        raise ClaudeError(f"Claude returned non-JSON output: {text[:200]!r}") from e


# ── Gemini backend ────────────────────────────────────────────────────────────

_gemini_client = None
_gemini_client_lock = threading.Lock()


def _get_gemini_client():
    global _gemini_client
    with _gemini_client_lock:
        if _gemini_client is None:
            try:
                from google import genai
            except ImportError as e:
                raise GeminiError("google-genai package not installed - run: pip install google-genai") from e
            api_key = os.environ.get("GEMINI_API_KEY")
            if not api_key:
                from .gemini_config import load_gemini_api_key
                api_key = load_gemini_api_key()
            if not api_key:
                raise GeminiError("No Gemini API key configured (Settings -> AI DJ -> Gemini)")
            _gemini_client = genai.Client(api_key=api_key)
    return _gemini_client


def _chat_json_gemini(system: str, user: str, model: str, timeout: int) -> tuple[dict, str]:
    client = _get_gemini_client()
    try:
        from google.genai import types
        response = client.models.generate_content(
            model=model,
            contents=user,
            config=types.GenerateContentConfig(
                system_instruction=system,
                response_mime_type="application/json",
                http_options=types.HttpOptions(timeout=timeout * 1000),  # ms
            ),
        )
    except Exception as e:
        _record_error(model, str(e))
        raise GeminiError(f"Gemini API request failed: {e}") from e

    usage = response.usage_metadata
    if usage is not None:
        _record_usage(model, usage.prompt_token_count or 0, usage.candidates_token_count or 0)

    text = response.text
    if not text:
        raise GeminiError("Gemini returned an empty response (possibly blocked by safety filters)")
    try:
        return json.loads(text), text
    except json.JSONDecodeError as e:
        raise GeminiError(f"Gemini returned non-JSON output: {text[:200]!r}") from e


# ── Dispatch ──────────────────────────────────────────────────────────────────

# ── LLM call log ──────────────────────────────────────────────────────────────
# Rolling log of every prompt sent during tracklist creation, shown at the
# bottom of the Settings AI DJ card (same idea as the GarminDB sync log).
# Written wherever the call runs: Claude/Gemini mixes run on the Pi so their
# entries land next to the app; Ollama calls run on the remote service PC,
# so those entries stay on that machine.

_LLM_LOG_PATH = os.environ.get(
    "AI_DJ_LLM_LOG_FILE",
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "ai-dj-llm-log.json"),
)
_LLM_LOG_MAX = 50
_PROMPT_LOG_CHARS = 4000


def get_llm_log() -> list[dict]:
    try:
        with open(_LLM_LOG_PATH, encoding="utf-8") as f:
            log = json.load(f)
        return log if isinstance(log, list) else []
    except (FileNotFoundError, json.JSONDecodeError):
        return []


def _log_llm_call(entry: dict):
    with _usage_lock:
        try:
            with open(_LLM_LOG_PATH, encoding="utf-8") as f:
                log = json.load(f)
            if not isinstance(log, list):
                log = []
        except (FileNotFoundError, json.JSONDecodeError):
            log = []
        log.append(entry)
        try:
            with open(_LLM_LOG_PATH, "w", encoding="utf-8") as f:
                json.dump(log[-_LLM_LOG_MAX:], f)
        except OSError:
            pass  # logging is best-effort — never fail the mix over it


def chat_json(
    system: str,
    user: str,
    model: str = DEFAULT_MODEL,
    temperature: float = 0.2,
    timeout: int = 300,
    effort: str = DEFAULT_CLAUDE_EFFORT,
    on_call=None,
) -> dict:
    """Send a chat request and return the parsed JSON reply.

    `model` selects the backend: a Claude model ID (see CLAUDE_MODELS) routes
    to the Claude API using `effort`; a Gemini model ID (see GEMINI_MODELS)
    routes to the Gemini API; anything else is treated as an Ollama model
    tag and uses `temperature`.

    `on_call`, if given, is invoked once with the full (untruncated) exchange
    — `{"system", "user", "ok", "response"|"error"}` — after the call
    completes. Separate from the file-based call log above (which truncates
    to `_PROMPT_LOG_CHARS` and never records the response text), so a caller
    that wants full prompt/response visibility doesn't need to read that
    file.
    """
    import datetime
    import time

    entry = {
        "ts": datetime.datetime.now().isoformat(timespec="seconds"),
        "model": model,
        "system": system[:_PROMPT_LOG_CHARS] + ("…" if len(system) > _PROMPT_LOG_CHARS else ""),
        "prompt": user[:_PROMPT_LOG_CHARS] + ("…" if len(user) > _PROMPT_LOG_CHARS else ""),
    }
    start = time.monotonic()
    try:
        if is_claude_model(model):
            result, raw_text = _chat_json_claude(system, user, model, effort, timeout)
        elif is_gemini_model(model):
            result, raw_text = _chat_json_gemini(system, user, model, timeout)
        elif is_llampere_model(model):
            result, raw_text = _chat_json_llampere(system, user, temperature, timeout)
        else:
            result, raw_text = _chat_json_ollama(system, user, model, temperature, timeout)
    except Exception as e:
        entry.update(ok=False, error=str(e)[:300], durationMs=int((time.monotonic() - start) * 1000))
        _log_llm_call(entry)
        if on_call:
            on_call({"system": system, "user": user, "ok": False, "error": str(e)})
        raise
    entry.update(ok=True, durationMs=int((time.monotonic() - start) * 1000))
    _log_llm_call(entry)
    if on_call:
        on_call({"system": system, "user": user, "ok": True, "response": raw_text})
    return result


# ── Plain-text multi-turn chat (PaceSync Coach) ───────────────────────────────
# The mixer only ever needs one-shot JSON replies (chat_json above); the
# Coach page needs a running conversation answered in prose. Same three
# backends, same API keys and usage counters, same call log.
#
# messages: [{"role": "user"|"assistant", "content": str}, ...] — oldest
# first, ending with the user's newest message.

COACH_NUM_CTX = 16384


def _chat_text_ollama(system: str, messages: list[dict], model: str, temperature: float, timeout: int, think: bool = False) -> str:
    release_llampere()
    try:
        resp = requests.post(
            f"{OLLAMA_URL}/api/chat",
            json={
                "model": model,
                "messages": [{"role": "system", "content": system}, *messages],
                "stream": False,
                # Thinking on for coach reports (slower, but careful with
                # numbers and comparisons); off for chat replies.
                "think": think,
                # Training context + a conversation runs well past the 4096
                # default. The coach prompt is the only thing loaded at the
                # time, so a bigger window than the mixer's 9728 fits.
                # Thinking tokens count towards num_predict, hence the bigger cap.
                "options": {"temperature": temperature, "num_ctx": COACH_NUM_CTX, "num_predict": 8192 if think else 2048},
            },
            timeout=timeout,
        )
    except requests.ConnectionError as e:
        raise OllamaError(f"Cannot reach Ollama at {OLLAMA_URL} - is it running?") from e
    if resp.status_code == 404:
        raise OllamaError(f"Model '{model}' not found - run: ollama pull {model}")
    resp.raise_for_status()
    text = (resp.json().get("message", {}).get("content") or "").strip()
    if not text:
        raise OllamaError("Model returned an empty reply")
    return text


def _chat_text_claude(system: str, messages: list[dict], model: str, effort: str, timeout: int) -> str:
    client = _get_claude_client()
    try:
        response = client.messages.create(
            model=model,
            max_tokens=4096,
            system=system,
            messages=messages,
            output_config={"effort": effort},
            timeout=timeout,
        )
    except Exception as e:
        _record_error(model, str(e))
        raise ClaudeError(f"Claude API request failed: {e}") from e
    _record_usage(model, response.usage.input_tokens, response.usage.output_tokens)
    if response.stop_reason == "refusal":
        _record_error(model, "safety refusal")
        raise ClaudeError("Claude declined the request (safety refusal)")
    text = "".join(b.text for b in response.content if b.type == "text").strip()
    if not text:
        raise ClaudeError("Claude returned an empty reply")
    return text


def _chat_text_gemini(system: str, messages: list[dict], model: str, timeout: int) -> str:
    client = _get_gemini_client()
    try:
        from google.genai import types
        contents = [
            types.Content(role="model" if m["role"] == "assistant" else "user", parts=[types.Part(text=m["content"])])
            for m in messages
        ]
        response = client.models.generate_content(
            model=model,
            contents=contents,
            config=types.GenerateContentConfig(
                system_instruction=system,
                http_options=types.HttpOptions(timeout=timeout * 1000),
            ),
        )
    except Exception as e:
        _record_error(model, str(e))
        raise GeminiError(f"Gemini API request failed: {e}") from e
    usage = response.usage_metadata
    if usage is not None:
        _record_usage(model, usage.prompt_token_count or 0, usage.candidates_token_count or 0)
    text = (response.text or "").strip()
    if not text:
        raise GeminiError("Gemini returned an empty reply (possibly blocked by safety filters)")
    return text


def chat_text_gemini_web(system: str, messages: list[dict], model: str, timeout: int = 240) -> dict:
    """One Gemini reply with Google Search grounding, for the Coach's web
    search button. Returns {"reply": str, "sources": [{"title", "url"}]}."""
    client = _get_gemini_client()
    try:
        from google.genai import types
        contents = [
            types.Content(role="model" if m["role"] == "assistant" else "user", parts=[types.Part(text=m["content"])])
            for m in messages
        ]
        response = client.models.generate_content(
            model=model,
            contents=contents,
            config=types.GenerateContentConfig(
                system_instruction=system,
                tools=[types.Tool(google_search=types.GoogleSearch())],
                http_options=types.HttpOptions(timeout=timeout * 1000),
            ),
        )
    except Exception as e:
        _record_error(model, str(e))
        raise GeminiError(f"Gemini API request failed: {e}") from e
    usage = response.usage_metadata
    if usage is not None:
        _record_usage(model, usage.prompt_token_count or 0, usage.candidates_token_count or 0)
    text = (response.text or "").strip()
    if not text:
        raise GeminiError("Gemini returned an empty reply (possibly blocked by safety filters)")
    sources: list[dict] = []
    seen: set[str] = set()
    try:
        meta = response.candidates[0].grounding_metadata
        for chunk in (meta.grounding_chunks or []) if meta else []:
            web = getattr(chunk, "web", None)
            if web and web.uri and web.uri not in seen:
                seen.add(web.uri)
                sources.append({"title": web.title or web.uri, "url": web.uri})
    except Exception:
        pass
    return {"reply": text, "sources": sources}


def chat_text(
    system: str,
    messages: list[dict],
    model: str = DEFAULT_MODEL,
    temperature: float = 0.6,
    timeout: int = 300,
    effort: str = DEFAULT_CLAUDE_EFFORT,
    think: bool = False,
) -> str:
    """Multi-turn chat returning the assistant's prose reply. `model` picks
    the backend exactly as chat_json does. `think` turns on the local model's
    reasoning (Ollama only)."""
    import datetime
    import time

    last_user = next((m["content"] for m in reversed(messages) if m.get("role") == "user"), "")
    entry = {
        "ts": datetime.datetime.now().isoformat(timespec="seconds"),
        "model": model,
        "kind": "coach",
        "system": system[:_PROMPT_LOG_CHARS] + ("…" if len(system) > _PROMPT_LOG_CHARS else ""),
        "prompt": "[Coach] " + last_user[:_PROMPT_LOG_CHARS],
    }
    start = time.monotonic()
    try:
        if is_claude_model(model):
            text = _chat_text_claude(system, messages, model, effort, timeout)
        elif is_gemini_model(model):
            text = _chat_text_gemini(system, messages, model, timeout)
        elif is_llampere_model(model):
            text = _chat_text_llampere(system, messages, temperature, timeout, think)
        else:
            text = _chat_text_ollama(system, messages, model, temperature, timeout, think)
    except Exception as e:
        entry.update(ok=False, error=str(e)[:300], durationMs=int((time.monotonic() - start) * 1000))
        _log_llm_call(entry)
        raise
    entry.update(ok=True, durationMs=int((time.monotonic() - start) * 1000))
    _log_llm_call(entry)
    return text


# ── Embeddings (PaceSync Coach memory) ────────────────────────────────────────
# bge-large (the model ai-running-coach used) through Ollama on this PC.
# Ollama puts it on the GPU when there's room next to the chat model and
# falls back to CPU by itself when there isn't.

COACH_EMBED_MODEL = os.environ.get("COACH_EMBED_MODEL", "bge-large")


def embed_texts(texts: list[str], model: str = COACH_EMBED_MODEL, timeout: int = 60) -> list[list[float]]:
    try:
        resp = requests.post(
            f"{OLLAMA_URL}/api/embed",
            json={"model": model, "input": texts, "truncate": True},
            timeout=timeout,
        )
    except requests.ConnectionError as e:
        raise OllamaError(f"Cannot reach Ollama at {OLLAMA_URL} - is it running?") from e
    if resp.status_code == 404:
        raise OllamaError(f"Model '{model}' not found - run: ollama pull {model}")
    resp.raise_for_status()
    vectors = resp.json().get("embeddings") or []
    if len(vectors) != len(texts):
        raise OllamaError(f"Expected {len(texts)} embeddings, got {len(vectors)}")
    return vectors
