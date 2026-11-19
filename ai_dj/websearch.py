"""Web search for the local model, via a self-hosted SearXNG instance.

The Coach page's 🌐 button sends "web": true to /coach/chat; the service
searches SearXNG for the user's question and puts the results in the system
prompt, so the Qwen model answers from them and cites [1], [2]...

SearXNG must have the json format enabled (search.formats in settings.yml).
"""

from __future__ import annotations

import os
import re

import requests

SEARXNG_URL = os.environ.get("SEARXNG_URL", "http://192.168.0.100:8080").rstrip("/")
MAX_RESULTS = 6
MAX_CONTENT_CHARS = 1200


class SearchError(RuntimeError):
    pass


def searxng_search(query: str, max_results: int = MAX_RESULTS, timeout: int = 20) -> list[dict]:
    """[{"title", "url", "content"}] for `query`. Raises SearchError."""
    try:
        resp = requests.get(
            f"{SEARXNG_URL}/search",
            params={"q": query[:400], "format": "json", "language": "en"},
            timeout=timeout,
        )
    except requests.RequestException as e:
        raise SearchError(f"Cannot reach SearXNG at {SEARXNG_URL}: {e.__class__.__name__}") from e
    if resp.status_code == 403:
        raise SearchError("SearXNG refused the request - enable the json format in its settings.yml")
    if not resp.ok:
        raise SearchError(f"SearXNG returned HTTP {resp.status_code}")
    try:
        raw = resp.json().get("results") or []
    except ValueError as e:
        raise SearchError("SearXNG returned non-JSON output") from e

    results, seen = [], set()
    for r in raw:
        url = r.get("url")
        if not url or url in seen:
            continue
        seen.add(url)
        content = re.sub(r"\s+", " ", r.get("content") or "").strip()[:MAX_CONTENT_CHARS]
        results.append({"title": (r.get("title") or url).strip(), "url": url, "content": content})
        if len(results) >= max_results:
            break
    return results


def results_block(results: list[dict]) -> str:
    """The search results as a block to append to the system prompt."""
    if not results:
        return "\n\n### WEB SEARCH RESULTS\n(The search returned nothing useful; say so and answer from what you know.)"
    items = "\n\n".join(f"[{i}] {r['title']}\n{r['url']}\n{r['content']}" for i, r in enumerate(results, 1))
    return (
        "\n\n### WEB SEARCH RESULTS (searched just now for the user's question)\n"
        f"{items}\n\n"
        "Use these results for evidence and specifics, cite them inline as [1], [2]..., "
        "prefer the more authoritative sources, and say if they disagree."
    )
