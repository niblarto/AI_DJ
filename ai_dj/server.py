"""HTTP service exposing the workout-mix builder to the Running app.

The Running app (on the Pi) POSTs a workout plus its library CSV; this
service returns an ordered, pace-matched setlist of Spotify URIs. Run it
wherever Ollama lives (the Windows PC), or anywhere with --no-llm since the
distance-chain fallback needs no GPU:

    python -m ai_dj.server [--port 8765] [--no-llm]

POST /mix
    {
      "title": "Steady into Tempo",
      "segments": ["1mi warm up ...", "1.5mi at 8:35/mi", ...],
      "csv": "<Exportify CSV text>",
      "easyPace": "9:15",              // optional
      "useLlm": true,                  // optional
      "cadenceBuckets": {"555": 171}   // optional: sec/mi pace bucket -> SPM,
                                       // from the caller's GarminDB (the
                                       // service host has no Garmin data)
    }
->  {
      "trackUris": ["spotify:track:...", ...],
      "totalSec": 2457,
      "timeline": [{"segment", "targetBpm", "tracks": [{uri, name, artist,
                    startsAt, tempo, camelot, energy}]}]
    }

GET /health -> {"ok": true, "llm": true|false, "claude": true|false}
GET /usage -> {"models": {"claude-sonnet-5": {"inputTokens", "outputTokens", "requests", "estimatedCostUsd"}, ...}}
POST /settings/claude-key {"apiKey": "sk-ant-..."} -> {"ok": true}
"""

import argparse
import io
import json
import queue
import sys
import threading

import pandas as pd
from flask import Flask, Response, jsonify, request

from bpm_matcher.camelot import to_camelot

from .llm import (
    CLAUDE_MODELS,
    DEFAULT_CLAUDE_EFFORT,
    DEFAULT_MODEL,
    estimate_cost_usd,
    get_claude_usage,
    get_llm_log,
    is_claude_model,
)
from .workout import DEFAULT_EASY_PACE, build_flow_mix, build_workout_playlist, max_projected_duration, parse_workout

app = Flask(__name__)
app.config["USE_LLM"] = True
app.config["MODEL"] = DEFAULT_MODEL


def _load_library(csv_text: str) -> pd.DataFrame:
    df = pd.read_csv(io.StringIO(csv_text))
    df = df.dropna(subset=["Tempo"]).drop_duplicates(subset=["Track URI"]).reset_index(drop=True)
    df["Camelot"] = [to_camelot(k, m) for k, m in zip(df["Key"], df["Mode"])]
    return df


def _parse_pace(text: str | None) -> float:
    if not text:
        return DEFAULT_EASY_PACE
    m, s = str(text).split(":")
    return int(m) * 60 + int(s)


@app.get("/health")
def health():
    llm_ok = False
    if app.config["USE_LLM"]:
        try:
            import requests as rq

            from .llm import OLLAMA_URL

            llm_ok = rq.get(f"{OLLAMA_URL}/api/tags", timeout=3).ok
        except Exception:
            pass

    claude_ok = False
    try:
        from .llm import _get_claude_client
        _get_claude_client()
        claude_ok = True
    except Exception:
        pass

    return jsonify({"ok": True, "llm": llm_ok, "claude": claude_ok, "claudeModels": CLAUDE_MODELS})


_activation = {"model": None, "state": "idle", "error": None}
_activation_lock = threading.Lock()


def _activate_worker(model: str):
    """Switch the GPU to `model`: Qwen4 -> (unload Ollama, start llama-server);
    anything else -> (stop llama-server, preload the Ollama model)."""
    import requests as rq

    from .llm import OLLAMA_URL, _ensure_llampere, is_llampere_model, release_llampere

    try:
        if is_llampere_model(model):
            _ensure_llampere()
        else:
            release_llampere()
            if app.config["USE_LLM"]:
                rq.post(f"{OLLAMA_URL}/api/generate", json={"model": model, "keep_alive": "30m"}, timeout=300).raise_for_status()
        state, err = "ready", None
    except Exception as e:
        state, err = "error", str(e)[:300]
    with _activation_lock:
        if _activation["model"] == model:
            _activation.update(state=state, error=err)


@app.post("/activate-model")
def activate_model():
    """Called by the Running app when the default model changes in Settings:
    reconfigures the GPU (start/stop llama-server, load the Ollama model) in
    the background. Poll GET /activate-model for progress."""
    body = request.get_json(silent=True) or {}
    model = (body.get("model") or app.config["MODEL"]).strip()
    from .llm import is_claude_model, is_gemini_model

    if is_claude_model(model) or is_gemini_model(model):
        return jsonify({"model": model, "state": "ready", "error": None})
    with _activation_lock:
        _activation.update(model=model, state="loading", error=None)
    threading.Thread(target=_activate_worker, args=(model,), daemon=True).start()
    return jsonify({"model": model, "state": "loading", "error": None}), 202


@app.get("/activate-model")
def activation_status():
    with _activation_lock:
        return jsonify(dict(_activation))


@app.post("/settings/claude-key")
def set_claude_key():
    """Saves the Claude API key sent by the Running app's Settings page.
    Also drops the cached client so the next request picks up the new key."""
    body = request.get_json(force=True) or {}
    api_key = (body.get("apiKey") or "").strip()
    if not api_key:
        return jsonify({"error": "apiKey required"}), 400

    from . import claude_config, llm
    claude_config.save_claude_api_key(api_key)
    with llm._claude_client_lock:
        llm._claude_client = None
    return jsonify({"ok": True})


@app.get("/llm-log")
def llm_log():
    """Prompts sent to the LLM on this host (Ollama mixes run here) — merged
    with the Pi's own log by the Running app's Settings page."""
    return jsonify({"entries": get_llm_log()})


@app.get("/usage")
def usage():
    """Claude API token usage per model since this service process started,
    for the Settings page's usage bars — see lib/ai-dj-config.ts / SettingsClient."""
    by_model = get_claude_usage()
    return jsonify({
        "models": {
            model: {
                "inputTokens": u["input_tokens"],
                "outputTokens": u["output_tokens"],
                "requests": u["requests"],
                "estimatedCostUsd": round(estimate_cost_usd(model, u), 4),
            }
            for model, u in by_model.items()
        },
    })


@app.get("/models")
def models():
    """Installed Ollama models on this host, for the Running app's Settings
    -> LLM Testing tab (which needs to build a multi-model dropdown from
    wherever Ollama actually lives, since it isn't the Pi this app runs on)."""
    try:
        import requests as rq

        from .llm import OLLAMA_URL

        from .llm import LLAMPERE_MODEL_NAME, llampere_installed

        try:
            resp = rq.get(f"{OLLAMA_URL}/api/tags", timeout=5)
            resp.raise_for_status()
            data = resp.json()
        except Exception:
            if not llampere_installed():
                raise
            data = {"models": []}  # Ollama is off but Qwen4 can still be offered
        extra = []
        if llampere_installed():
            extra.append({"name": LLAMPERE_MODEL_NAME, "sizeBytes": 13949677952, "capabilities": ["completion"]})
        return jsonify({
            "models": extra + [
                {"name": m["name"], "sizeBytes": m.get("size"), "capabilities": m.get("capabilities") or ["completion"]}
                for m in data.get("models", [])
                # nomic-embed-text and similar embedding-only models report
                # "embedding" as their only capability (no "completion") and
                # can't answer a chat prompt at all - exclude them from the
                # comparison picker.
                if "completion" in (m.get("capabilities") or ["completion"])
            ],
        })
    except Exception as e:
        return jsonify({"error": str(e), "models": []}), 200


# ── GPU monitor ───────────────────────────────────────────────────────────────
# A light sampler keeps the last 30 minutes of VRAM readings so the app can ask
# "what was the peak over the last N seconds" while a mix or Coach reply runs.
_gpu_samples: list[tuple[float, int, int, int]] = []  # (time, usedMiB, totalMiB, util%)
_gpu_lock = threading.Lock()
_gpu_thread_started = False


def _gpu_sampler():
    import subprocess
    import time

    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    while True:
        try:
            out = subprocess.run(
                ["nvidia-smi", "--query-gpu=memory.used,memory.total,utilization.gpu", "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=5, creationflags=flags,
            ).stdout.strip().splitlines()[0]
            used, total, util = (int(float(x)) for x in out.split(","))
            now = time.time()
            with _gpu_lock:
                _gpu_samples.append((now, used, total, util))
                cutoff = now - 1800
                while _gpu_samples and _gpu_samples[0][0] < cutoff:
                    _gpu_samples.pop(0)
        except Exception:
            pass
        time.sleep(1.5)


@app.get("/gpu-status")
def gpu_status():
    """Live VRAM, peak VRAM over the last `seconds`, and GPU->CPU spill for the
    loaded model, for the Coach page and mix progress bars."""
    import time

    global _gpu_thread_started
    if not _gpu_thread_started:
        _gpu_thread_started = True
        threading.Thread(target=_gpu_sampler, daemon=True).start()
    try:
        seconds = max(5, min(1800, int(request.args.get("seconds", "120"))))
    except ValueError:
        seconds = 120
    with _gpu_lock:
        window = [s for s in _gpu_samples if s[0] >= time.time() - seconds]
        last = _gpu_samples[-1] if _gpu_samples else None
    out: dict = {"gpu": None, "backend": "none", "models": []}
    if last:
        out["gpu"] = {
            "usedMiB": last[1], "totalMiB": last[2], "utilPercent": last[3],
            "peakMiB": max((s[1] for s in window), default=last[1]),
            "sampledAgoSec": round(time.time() - last[0], 1),
        }
    try:
        import requests as rq

        from .llm import OLLAMA_URL, _llampere_up

        if _llampere_up():
            out["backend"] = "llamampere"
            # --cpu-moe keeps the routed experts in system RAM by design; the
            # attention layers, KV cache and an expert cache sit in VRAM.
            out["models"] = [{"name": "qwen4-35b-a3b", "expertsInRam": True}]
        else:
            ps = rq.get(f"{OLLAMA_URL}/api/ps", timeout=3).json().get("models", [])
            if ps:
                out["backend"] = "ollama"
            for m in ps:
                size, vram = m.get("size") or 0, m.get("size_vram") or 0
                gpu_pct = round(vram / size * 100) if size else 0
                out["models"].append({"name": m["name"], "gpuPercent": gpu_pct, "cpuPercent": 100 - gpu_pct})
    except Exception:
        pass
    return jsonify(out)


@app.get("/model-status")
def model_status():
    """Which model (if any) is currently loaded in Ollama and its GPU/CPU
    split, for the LLM Testing tab to show offload live while a comparison
    runs - same data `ollama ps` reports, via Ollama's own HTTP API so this
    doesn't need to spawn a subprocess for something table-stakes-cheap."""
    try:
        import requests as rq

        from .llm import OLLAMA_URL

        resp = rq.get(f"{OLLAMA_URL}/api/ps", timeout=5)
        resp.raise_for_status()
        data = resp.json()
        out = []
        for m in data.get("models", []):
            size = m.get("size") or 0
            size_vram = m.get("size_vram") or 0
            gpu_pct = round((size_vram / size) * 100) if size else 0
            out.append({
                "name": m["name"],
                "sizeBytes": size,
                "gpuPercent": gpu_pct,
                "cpuPercent": 100 - gpu_pct,
            })
        return jsonify({"models": out})
    except Exception as e:
        return jsonify({"error": str(e), "models": []}), 200


_PACE_PRO_VISION_SYSTEM = """\
You extract Garmin PacePro split tables from screenshots into CSV.
The image is a table with columns: Splits, Split Distance, Split Pace,
Cumulative Distance, Cumulative Avg Pace, Elevation Change. Use ONLY the
Splits, Split Distance, and Split Pace columns - ignore Cumulative Distance,
Cumulative Avg Pace, and Elevation Change entirely.
Reply with ONLY a JSON object: {"csv": "Splits,Split Distance,Split Pace\\n1,1.72mi,8:17/mi\\n2,..."}
One row per split, in table order, numbered from 1. Distances as e.g.
"1.72mi" (no space), paces as e.g. "8:17/mi" (no space). No other keys, no
explanation, no markdown formatting in the csv string beyond the newlines
shown."""


@app.post("/vision-transcribe")
def vision_transcribe():
    """Transcribes a PacePro split-table screenshot into the same CSV shape
    pace-pro.csv uses, via whichever Ollama model the request names (the
    caller - Settings -> Pace Pro - checks that model's "vision" capability
    via GET /models before ever calling this, so a non-vision model here is
    a caller bug, not something this route needs to re-validate)."""
    body = request.get_json(silent=True) or {}
    image_b64 = body.get("imageBase64")
    model = body.get("model") or app.config["MODEL"]
    if not image_b64:
        return jsonify({"error": "imageBase64 required"}), 400

    try:
        import requests as rq

        from .llm import OLLAMA_URL

        resp = rq.post(
            f"{OLLAMA_URL}/api/chat",
            json={
                "model": model,
                "messages": [
                    {"role": "system", "content": _PACE_PRO_VISION_SYSTEM},
                    {"role": "user", "content": "Extract the split table from this image.", "images": [image_b64]},
                ],
                "stream": False,
                "format": "json",
                "think": False,
                "options": {"temperature": 0.1, "num_ctx": 9728, "num_predict": 2048},
            },
            timeout=120,
        )
        resp.raise_for_status()
        content = resp.json().get("message", {}).get("content", "")
        parsed = json.loads(content)
        csv_text = parsed.get("csv")
        if not csv_text or not isinstance(csv_text, str):
            return jsonify({"error": "Model reply had no usable csv field"}), 502
        return jsonify({"csv": csv_text})
    except json.JSONDecodeError:
        return jsonify({"error": "Model reply was not valid JSON"}), 502
    except Exception as e:
        return jsonify({"error": str(e)}), 502


_RACE_SPLITS_VISION_SYSTEM = """\
You extract a race pacing split table from a screenshot into tab-separated
text. The image is a table with 6 columns, in this order: split number,
split distance, split pace, cumulative distance, cumulative average pace,
elevation change. Extract ALL SIX columns for every row - unlike a plain
PacePro table, every column here matters.
Reply with ONLY a JSON object: {"text": "1\\t1.72 mi\\t7:57 /mi\\t1.72 mi\\t7:57 /mi\\t- 2 m\\n2\\t..."}
One row per split, in table order, numbered from 1, fields separated by a
literal tab character (\\t) within each row and a newline (\\n) between
rows. Distances as e.g. "1.72 mi", paces as e.g. "7:57 /mi", elevation as
e.g. "- 2 m" or "+ 54 m" (sign, space, number, space, m). No other keys, no
explanation, no markdown formatting in the text string beyond the
tabs/newlines shown."""


@app.post("/vision-transcribe-race-splits")
def vision_transcribe_race_splits():
    """Transcribes a full 6-column race-pacing split-table screenshot (split
    #, split distance, split pace, cumulative distance, cumulative avg pace,
    elevation change) into the tab-separated text lib/race-splits.ts's
    parsePastedSplits already parses - the Runna schedule card's race
    workouts use this (elevation/cumulative included), distinct from
    /vision-transcribe which deliberately drops those columns for the
    simpler Pace Pro page use case."""
    body = request.get_json(silent=True) or {}
    image_b64 = body.get("imageBase64")
    model = body.get("model") or app.config["MODEL"]
    if not image_b64:
        return jsonify({"error": "imageBase64 required"}), 400

    try:
        import requests as rq

        from .llm import OLLAMA_URL

        resp = rq.post(
            f"{OLLAMA_URL}/api/chat",
            json={
                "model": model,
                "messages": [
                    {"role": "system", "content": _RACE_SPLITS_VISION_SYSTEM},
                    {"role": "user", "content": "Extract the split table from this image.", "images": [image_b64]},
                ],
                "stream": False,
                "format": "json",
                "think": False,
                "options": {"temperature": 0.1, "num_ctx": 9728, "num_predict": 2048},
            },
            timeout=120,
        )
        resp.raise_for_status()
        content = resp.json().get("message", {}).get("content", "")
        parsed = json.loads(content)
        text = parsed.get("text")
        if not text or not isinstance(text, str):
            return jsonify({"error": "Model reply had no usable text field"}), 502
        return jsonify({"text": text})
    except json.JSONDecodeError:
        return jsonify({"error": "Model reply was not valid JSON"}), 502
    except Exception as e:
        return jsonify({"error": str(e)}), 502


def _build_mix_payload(body: dict, progress=None, on_llm=None) -> tuple[dict, int]:
    """Shared /mix and /mix/stream builder — returns (payload, http_status)."""
    segments_text = body.get("segments") or []
    csv_text = body.get("csv") or ""
    if not segments_text or not csv_text:
        return {"error": "segments and csv are required"}, 400

    try:
        library = _load_library(csv_text)
    except Exception as e:
        return {"error": f"Could not parse library CSV: {e}"}, 400

    segments = parse_workout(segments_text, easy_pace_sec=_parse_pace(body.get("easyPace")))
    if not segments:
        return {"error": "No runnable segments recognized in the workout"}, 400

    buckets = None
    raw_buckets = body.get("cadenceBuckets")
    if isinstance(raw_buckets, dict):
        try:
            buckets = {int(k): float(v) for k, v in raw_buckets.items()} or None
        except (TypeError, ValueError):
            buckets = None

    # Kind-aware cadence ("easy" vs "work" profiles) computed server-side by
    # lib/ai-dj-mix.ts's loadKindCadenceBuckets — this host (often a
    # different machine, e.g. a Windows PC) can't read the Next.js app's own
    # pacesync.db or GarminDB files directly, so it's sent over the wire the
    # same way the plain unfiltered `buckets` above already is. Without
    # this, every mix built via this remote-service path (config.provider
    # == "local"/Ollama) silently used the OLD unfiltered cadence lookup
    # even after ai_dj.workout.garmin_cadence_buckets_by_kind was fixed —
    # that fix lives in the on-Pi bridge's own call path, which this server
    # process never goes through.
    kind_buckets = None
    raw_kind_buckets = body.get("kindCadenceBuckets")
    if isinstance(raw_kind_buckets, dict):
        try:
            kind_buckets = {
                kind: {int(b): float(spm) for b, spm in bucket_map.items()}
                for kind, bucket_map in raw_kind_buckets.items()
                if isinstance(bucket_map, dict)
            } or None
        except (TypeError, ValueError):
            kind_buckets = None

    try:
        easy_bias = float(body.get("easyBias") or 0.0)
    except (TypeError, ValueError):
        easy_bias = 0.0

    feedback = body.get("trackFeedback")
    if not isinstance(feedback, list):
        feedback = None

    played = body.get("playedTracks")
    if not isinstance(played, list):
        played = None

    play_counts = body.get("playCounts")
    if not isinstance(play_counts, dict):
        play_counts = None

    bpm_overrides = body.get("bpmOverrides")
    if not isinstance(bpm_overrides, dict):
        bpm_overrides = None

    avoid = body.get("avoidTracks")
    if not isinstance(avoid, list):
        avoid = None

    # Caller (Running app Settings) can pick a Claude model instead of the
    # server-startup Ollama default; effort only applies to Claude.
    model = body.get("model") or app.config["MODEL"]
    effort = (body.get("effort") or DEFAULT_CLAUDE_EFFORT) if is_claude_model(model) else None

    use_llm = app.config["USE_LLM"] and body.get("useLlm", True)
    strict_pace_tolerance = bool(body.get("strictPaceTolerance"))
    segment_candidate_uris = body.get("segmentCandidateUris")
    if not isinstance(segment_candidate_uris, list):
        segment_candidate_uris = None
    favourite_uris = body.get("favouriteUris")
    if not isinstance(favourite_uris, list):
        favourite_uris = None
    try:
        playlist = build_workout_playlist(
            segments, library, model=model, use_llm=use_llm,
            cadence_buckets=buckets, kind_cadence_buckets=kind_buckets, easy_bias_sec=easy_bias, track_feedback=feedback,
            played_tracks=played, play_counts=play_counts, bpm_overrides=bpm_overrides,
            min_total_sec=max_projected_duration(segments_text), avoid_tracks=avoid,
            effort=effort, progress=progress, on_llm=on_llm,
            strict_pace_tolerance=strict_pace_tolerance,
            segment_candidate_uris=segment_candidate_uris,
            favourite_uris=favourite_uris,
        )
    except ValueError as e:
        return {"error": str(e)}, 422

    timeline = []
    # Group by contiguous block, not raw label — a repeated segment label
    # (e.g. a "1mi at 8:55/mi" step reused later in a progressive/repeat
    # workout) must not merge with its earlier, non-adjacent occurrence:
    # groupby("Segment") on the label alone did that, splicing two separate
    # chronological ranges into one out-of-order timeline entry (visible as
    # a forked BPM line on the mix chart, since track rows within the
    # merged "segment" were no longer time-ordered).
    block_id = (playlist["Segment"] != playlist["Segment"].shift()).cumsum()
    for _, group in playlist.groupby(block_id, sort=False):
        seg_label = group["Segment"].iloc[0]
        target_pace = group["Target Pace"].iloc[0] if "Target Pace" in group.columns else None
        target_bpm = group["Target BPM"].iloc[0]
        timeline.append(
            {
                "segment": seg_label,
                "targetBpm": float(target_bpm) if pd.notna(target_bpm) else None,
                "targetPaceSec": float(target_pace) if pd.notna(target_pace) else None,
                "tracks": [
                    {
                        "uri": row.get("Track URI"),
                        "name": row["Track Name"],
                        "artist": row["Artist Name(s)"],
                        "startsAt": row["Starts At"],
                        "durationSec": float(row["Duration (ms)"] / 1000),
                        "tempo": float(row["Tempo"]),
                        "camelot": row["Camelot"],
                        "energy": float(row["Energy"]),
                    }
                    for _, row in group.iterrows()
                ],
            }
        )

    llm_failures = playlist.attrs.get("llm_failures") or []
    return {
        "trackUris": [u for u in playlist["Track URI"] if isinstance(u, str)],
        "totalSec": float(playlist["Duration (ms)"].sum() / 1000),
        "timeline": timeline,
        # Segments where the model call failed (rate limit, quota, network)
        # and fell back to the deterministic distance-chain — the Running
        # app surfaces this as a warning instead of a silently lesser mix.
        "llmFailures": llm_failures,
    }, 200


def _build_flow_mix_payload(body: dict, progress=None) -> tuple[dict, int]:
    """Shared /flow-mix and /flow-mix/stream builder — returns (payload, http_status).

    Unlike /mix, this takes a fixed track-URI pool (e.g. every track in a
    selected HR zone) and just sequences it for smooth transitions instead
    of picking tracks to fit workout segments."""
    title = body.get("title") or "Flow Mix"
    track_uris = body.get("trackUris") or []
    csv_text = body.get("csv") or ""
    if not track_uris or not csv_text:
        return {"error": "trackUris and csv are required"}, 400

    try:
        library = _load_library(csv_text)
    except Exception as e:
        return {"error": f"Could not parse library CSV: {e}"}, 400

    feedback = body.get("trackFeedback")
    if not isinstance(feedback, list):
        feedback = None

    play_counts = body.get("playCounts")
    if not isinstance(play_counts, dict):
        play_counts = None

    try:
        budget_sec = float(body["durationSec"]) if body.get("durationSec") is not None else None
    except (TypeError, ValueError):
        budget_sec = None

    model = body.get("model") or app.config["MODEL"]
    effort = (body.get("effort") or DEFAULT_CLAUDE_EFFORT) if is_claude_model(model) else None
    use_llm = app.config["USE_LLM"] and body.get("useLlm", True)

    try:
        playlist = build_flow_mix(
            title, library, track_uris, model=model, use_llm=use_llm,
            track_feedback=feedback, play_counts=play_counts, effort=effort, progress=progress,
            budget_sec=budget_sec,
        )
    except ValueError as e:
        return {"error": str(e)}, 422

    timeline = [{
        "segment": title,
        "targetBpm": None,
        "targetPaceSec": None,
        "tracks": [
            {
                "uri": row.get("Track URI"),
                "name": row["Track Name"],
                "artist": row["Artist Name(s)"],
                "startsAt": row["Starts At"],
                "durationSec": float(row["Duration (ms)"] / 1000),
                "tempo": float(row["Tempo"]),
                "camelot": row["Camelot"],
                "energy": float(row["Energy"]),
            }
            for _, row in playlist.iterrows()
        ],
    }]

    llm_failures = playlist.attrs.get("llm_failures") or []
    return {
        "trackUris": [u for u in playlist["Track URI"] if isinstance(u, str)],
        "totalSec": float(playlist["Duration (ms)"].sum() / 1000),
        "timeline": timeline,
        "llmFailures": llm_failures,
    }, 200


@app.post("/flow-mix")
def flow_mix():
    payload, status = _build_flow_mix_payload(request.get_json(force=True))
    return jsonify(payload), status


@app.post("/flow-mix/stream")
def flow_mix_stream():
    """SSE variant of /flow-mix — see /mix/stream for the event shape."""
    body = request.get_json(force=True)
    q: "queue.Queue[dict]" = queue.Queue()

    def worker():
        try:
            payload, status = _build_flow_mix_payload(
                body,
                progress=lambda done, total, label, detail=None: q.put(
                    {"type": "progress", "current": done, "total": total, "segment": label, "detail": detail}
                ),
            )
            if status == 200:
                q.put({"type": "done", **payload})
            else:
                q.put({"type": "error", "error": payload.get("error", f"flow-mix failed ({status})")})
        except Exception as e:
            q.put({"type": "error", "error": str(e)})

    threading.Thread(target=worker, daemon=True).start()

    def gen():
        yield ": " + "x" * 1024 + "\n\n"
        while True:
            try:
                msg = q.get(timeout=15)
            except queue.Empty:
                yield ": hb\n\n"
                continue
            yield f"data: {json.dumps(msg)}\n\n"
            if msg["type"] in ("done", "error"):
                return

    return Response(
        gen(),
        mimetype="text/event-stream",
        headers={"Cache-Control": "no-cache, no-transform", "X-Accel-Buffering": "no"},
    )


@app.post("/mix")
def mix():
    payload, status = _build_mix_payload(request.get_json(force=True))
    return jsonify(payload), status


@app.post("/mix/stream")
def mix_stream():
    """SSE variant of /mix: streams per-segment progress while the mix builds.

    Events: {"type": "progress", "current", "total", "segment"} as each
    segment starts, then {"type": "done", ...mix} or {"type": "error", "error"}.
    The build runs in a worker thread; the generator drains its queue.
    """
    body = request.get_json(force=True)
    q: "queue.Queue[dict]" = queue.Queue()

    def worker():
        try:
            payload, status = _build_mix_payload(
                body,
                progress=lambda done, total, label, detail=None, candidate_uris=None: q.put(
                    {"type": "progress", "current": done, "total": total, "segment": label, "detail": detail,
                     "candidateUris": candidate_uris}
                ),
                on_llm=(lambda data: q.put({"type": "llm", **data})) if body.get("simulate") else None,
            )
            if status == 200:
                q.put({"type": "done", **payload})
            else:
                q.put({"type": "error", "error": payload.get("error", f"mix failed ({status})")})
        except Exception as e:  # never leave the stream hanging
            q.put({"type": "error", "error": str(e)})

    threading.Thread(target=worker, daemon=True).start()

    def gen():
        # Padding comment flushes past client-side SSE buffers
        yield ": " + "x" * 1024 + "\n\n"
        while True:
            try:
                msg = q.get(timeout=15)
            except queue.Empty:
                # Heartbeat: a segment's LLM pick can run minutes with no
                # progress event — keep bytes flowing so proxies between the
                # Pi and this service never idle the connection out.
                yield ": hb\n\n"
                continue
            yield f"data: {json.dumps(msg)}\n\n"
            if msg["type"] in ("done", "error"):
                return

    return Response(
        gen(),
        mimetype="text/event-stream",
        headers={"Cache-Control": "no-cache, no-transform", "X-Accel-Buffering": "no"},
    )


@app.post("/coach/chat")
def coach_chat():
    """PaceSync Coach on the local model: {"system", "messages": [{role,
    content}], "model"?, "think"?} -> {"reply"}. "think" turns on the model's
    reasoning (used for reports). Claude/Gemini coach chats run on the Pi
    instead (scripts/coach_bridge.py), like the mixer."""
    from .llm import chat_text

    body = request.get_json(force=True) or {}
    messages = [m for m in (body.get("messages") or []) if m.get("role") in ("user", "assistant") and m.get("content")]
    if not messages:
        return jsonify({"error": "No messages"}), 400
    model = body.get("model") or app.config["MODEL"]
    system = body.get("system") or ""
    sources: list[dict] = []
    note = None
    if body.get("web"):
        # Preferred: the model calls mcp-searxng's tools itself (Ollama
        # tool-calling). If that's unavailable, fall back to searching once for
        # the newest user message and putting the results in the prompt.
        from .mcp_search import McpSearchError, chat_text_with_search
        from .websearch import SearchError, results_block, searxng_search

        # "web": true  -> the 🌐 button: at least one search is required.
        # "web": "auto" -> normal chat: the tools are offered, the model decides.
        required = body.get("web") != "auto"
        try:
            from .llm import is_llampere_model
            if is_llampere_model(model):
                # The tool-calling loop talks to Ollama; llamAmpere models use
                # the search-once-and-inject fallback below.
                raise McpSearchError("tool calling is Ollama-only")
            out = chat_text_with_search(
                system, messages, model, timeout=900 if body.get("think") else 300, required=required, think=bool(body.get("think"))
            )
            return jsonify({"reply": out["reply"], "model": model, "sources": out["sources"], "searches": out["calls"], "mode": "tools"})
        except (McpSearchError, ImportError) as e:
            note = f"Tool calling unavailable ({e})."
        except Exception as e:
            if required:
                return jsonify({"error": str(e)}), 502
            note = f"Web tools failed ({e})."

        if required:
            # Fallback for the button: search once and put the results in the prompt.
            note += " Searched once instead."
            question = next((m["content"] for m in reversed(messages) if m["role"] == "user"), "")
            try:
                results = searxng_search(question)
            except SearchError as e:
                return jsonify({"error": f"Web search failed: {e}"}), 502
            system += results_block(results)
            sources = [{"title": r["title"], "url": r["url"]} for r in results]
        else:
            body["web"] = False  # plain chat without search; reply below carries no sources
    try:
        think = bool(body.get("think"))
        reply = chat_text(system, messages, model=model, timeout=900 if think else 300, think=think)
    except Exception as e:
        return jsonify({"error": str(e)}), 502
    out = {"reply": reply, "model": model}
    if body.get("web"):
        out.update(sources=sources, mode="prefetch", note=note)
    return jsonify(out)


@app.post("/coach/embed")
def coach_embed():
    """Coach memory embeddings: {"texts": [str]} -> {"model", "vectors"}."""
    from .llm import COACH_EMBED_MODEL, embed_texts

    texts = [str(t) for t in (request.get_json(force=True) or {}).get("texts") or [] if str(t).strip()]
    if not texts:
        return jsonify({"error": "No texts"}), 400
    try:
        return jsonify({"model": COACH_EMBED_MODEL, "vectors": embed_texts(texts)})
    except Exception as e:
        return jsonify({"error": str(e)}), 502


def main():
    global _gpu_thread_started
    parser = argparse.ArgumentParser(description="AI DJ workout-mix service.")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--no-llm", action="store_true", help="Never call Ollama; distance-chain only.")
    args = parser.parse_args()

    app.config["USE_LLM"] = not args.no_llm
    app.config["MODEL"] = args.model
    if not _gpu_thread_started:
        _gpu_thread_started = True
        threading.Thread(target=_gpu_sampler, daemon=True).start()
    print(f"AI DJ service on http://{args.host}:{args.port}  (LLM: {not args.no_llm})", file=sys.stderr)
    app.run(host=args.host, port=args.port)


if __name__ == "__main__":
    main()
