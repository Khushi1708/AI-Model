"""Web app: modern chat-style frontend + JSON API for the SE-EV pipeline.

Local:   python webapp.py   then open http://127.0.0.1:5000
Vercel:  index.py imports `app` from here (see README, "Deploy to Vercel")
"""
import json
import os
import re
import time

import numpy as np
from dotenv import load_dotenv
from flask import Flask, Response, jsonify, request, send_from_directory

from core import history_store as hs
from core.generator import ResponseGenerator
from core.pipeline import SemanticEntropyPipeline

load_dotenv()
BASE = os.path.dirname(os.path.abspath(__file__))
app = Flask(__name__, static_folder=os.path.join(BASE, "static"))
SAMPLES = int(os.getenv("SEEV_SAMPLES", 5))          # fewer samples = faster on serverless
RATE_LIMIT = int(os.getenv("RATE_LIMIT", 20))        # questions per IP per 10 minutes (per warm instance)
_hits = {}
_pipelines = {}


def _default(o):
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, (set, frozenset)):
        return sorted(o)
    return str(o)


def _pipeline(mode, model, key, online, thr):
    k = (mode, model, key, online, thr)
    if k not in _pipelines:
        if len(_pipelines) > 6:
            _pipelines.clear()
        _pipelines[k] = SemanticEntropyPipeline(mode, model or None, key or None, thr, online_mode=online,
                                                compare_models=False)
    return _pipelines[k]


@app.get("/")
def index():
    return send_from_directory(os.path.join(BASE, "static"), "index.html")


def _limited(ip):
    now = time.time()
    hits = [t for t in _hits.get(ip, []) if now - t < 600]
    _hits[ip] = hits if len(hits) >= RATE_LIMIT else hits + [now]
    return len(hits) >= RATE_LIMIT


@app.errorhandler(404)
def not_found(_):
    if request.method == "GET" and not request.path.startswith("/api/"):
        return send_from_directory(os.path.join(BASE, "static"), "index.html")
    return jsonify(error="Not found"), 404


@app.get("/api/health")
def health():
    return jsonify(ok=True)


@app.get("/api/status")
def status():
    keys = {n: bool(os.getenv(e)) for n, e in (("gemini", "GEMINI_API_KEY"), ("groq", "GROQ_API_KEY"),
                                              ("kimi", "KIMI_API_KEY"), ("openai", "OPENAI_API_KEY"),
                                              ("tavily", "TAVILY_API_KEY"))}
    return jsonify(available=[k for k, v in keys.items() if v and k != "tavily"], web=keys["tavily"],
                   auto=ResponseGenerator.resolve("auto"))


@app.post("/api/ask")
def ask():
    ip = (request.headers.get("X-Forwarded-For", "").split(",")[0].strip()) or request.remote_addr or "?"
    if _limited(ip):
        return jsonify(error="Too many questions. Please wait a few minutes and try again."), 429
    d = request.get_json(silent=True) or {}
    q = (d.get("question") or "").strip()
    if not q or len(q) > 500:
        return jsonify(error="Please enter a question (max 500 characters)."), 400
    mode = d.get("mode", "auto")
    if mode not in ("auto", "simulation", "openai", "gemini", "kimi", "groq"):
        return jsonify(error="Unknown backend."), 400
    try:
        n = max(3, min(int(d.get("samples", SAMPLES)), 12))
    except (TypeError, ValueError):
        n = SAMPLES
    p = _pipeline(mode, d.get("model"), d.get("api_key"), bool(d.get("online", True)), 0.75)
    r = p.run(q, n, 0.8)
    ent, ver, ov, cl = r["entropy"], r["verification"], r["overall_status"], r["clustering"]
    unverified = (not ver["evidence_found"]) or ver["claims"][0]["label"] == "unverified"
    level = "bad" if (ver["has_contradiction"] or ver["is_hallucination"] or ent["is_hallucination_suspect"]) \
        else ("warn" if unverified else "ok")
    out = {
        "question": q, "answer": ov["answer"], "status": ov["status"], "level": level,
        "confidence": ent["confidence_score"], "entropy": ent["normalized_entropy"], "n_samples": r["n_samples"],
        "entropy_raw": ent["raw_entropy"], "entropy_level": ent["uncertainty_level"],
        "clusters": [{"size": len(ix), "prob": cl["cluster_probabilities"][c], "rep": cl["cluster_representatives"][c]}
                     for c, ix in cl["clusters"].items()],
        "verification": {"status": ver["verification_status"], "source": ver["verification_source"],
                         "explanation": ver["explanation"], "claims": ver["claims"], "title": ver["evidence_title"],
                         "extract": ver["evidence_extract"], "url": ver["evidence_url"], "h": ver["combined_score"],
                         "tau": ver["combined_threshold"], "verified_answer": ver["verified_answer"],
                         "v_ret": ver["v_retrieval"], "v_rule": ver["v_rule"],
                         "rules": [{"name": x["name"], "triggered": x["triggered"]} for x in ver["rules"]]},
        "online": {k: r["online"][k] for k in ("enabled", "used", "provider", "answer_mode", "sources")},
        "warnings": r["warnings"], "backend": r["backend"],
    }
    return Response(json.dumps(out, default=_default), mimetype="application/json")


# ---- query history (Firestore when FIREBASE_SERVICE_ACCOUNT is set; otherwise 503 and the page uses localStorage) ----
_UUID = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}")


def _hist_guard():
    if not hs.configured():
        return jsonify(error="History storage is not configured."), 503
    if not _UUID.fullmatch(request.headers.get("X-Client-Id", "")):
        return jsonify(error="Missing or invalid client id."), 400
    return None


def _hist(fn):
    g = _hist_guard()
    if g:
        return g
    try:
        return fn(request.headers["X-Client-Id"])
    except Exception:
        return jsonify(error="History storage error."), 502


@app.get("/api/history")
def hist_list():
    return _hist(lambda u: jsonify(items=hs.items(u)))


@app.post("/api/history")
def hist_add():
    b = request.get_json(silent=True) or {}
    d = b.get("d")
    if not isinstance(d, dict) or not isinstance(d.get("question"), str) or len(json.dumps(d, default=_default)) > 300000:
        return jsonify(error="Nothing valid to save."), 400
    ts = b.get("ts")
    ts = ts if isinstance(ts, int) and 0 < ts <= int(time.time() * 1000) + 60000 else None
    return _hist(lambda u: jsonify(id=hs.add(u, str(b.get("mode", ""))[:20], d, ts)))


@app.delete("/api/history/<doc_id>")
def hist_del(doc_id):
    return _hist(lambda u: (hs.delete(u, doc_id), jsonify(ok=True))[1])


@app.delete("/api/history")
def hist_clear():
    return _hist(lambda u: (hs.clear(u), jsonify(ok=True))[1])


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=int(os.getenv("PORT", 5000)), debug=False)
