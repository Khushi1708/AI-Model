"""Optional Firestore-backed query history (Firebase Admin SDK).

Disabled unless the FIREBASE_SERVICE_ACCOUNT env var holds the service-account JSON.
Data layout: users/{client_id}/history/{auto_id} = {ts, mode, question, payload(JSON string)}.
"""
import json
import os
import sys
import time

_db = None


def _client():
    global _db
    if _db is None:
        raw = os.getenv("FIREBASE_SERVICE_ACCOUNT")
        if not raw:
            return None
        try:
            import firebase_admin
            from firebase_admin import credentials, firestore
            if not firebase_admin._apps:
                firebase_admin.initialize_app(credentials.Certificate(json.loads(raw)))
            _db = firestore.client()
        except Exception as e:  # bad JSON, missing package, auth error -> history falls back to the browser
            print("Firestore init failed:", e, file=sys.stderr)
            return None
    return _db


def configured():
    return _client() is not None


def _col(uid):
    return _client().collection("users").document(uid).collection("history")


def add(uid, mode, d, ts=None):
    ref = _col(uid).document()
    ref.set({"ts": int(ts or time.time() * 1000), "mode": mode, "question": str(d.get("question", ""))[:500],
             "payload": json.dumps(d, default=str)})
    return ref.id


def items(uid, limit=30):
    out = []
    for s in _col(uid).order_by("ts", direction="DESCENDING").limit(limit).stream():
        x = s.to_dict() or {}
        try:
            out.append({"id": s.id, "ts": x["ts"], "mode": x.get("mode", ""), "d": json.loads(x["payload"])})
        except Exception:
            continue
    return out


def delete(uid, doc_id):
    _col(uid).document(doc_id).delete()


def clear(uid):
    for s in _col(uid).stream():
        s.reference.delete()
