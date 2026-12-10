"""Evidence retrieval: curated knowledge base first, optional live Wikipedia lookup second."""
import json
import re
import urllib.parse
import urllib.request

from .embedder import TextEmbedder
from .knowledge_base import KNOWLEDGE_BASE
from .text_utils import tokenize


class EvidenceRetriever:
    def __init__(self, embedder: TextEmbedder, use_wikipedia: bool = True, timeout: float = 4.0):
        self.embedder = embedder
        self.use_wikipedia = use_wikipedia
        self.timeout = timeout
        self._kb_emb = self.embedder.embed([e["question"] for e in KNOWLEDGE_BASE])

    # ------------------------------------------------------------------ KB
    def _from_kb(self, question: str):
        q_tokens = set(tokenize(question))
        q_emb = self.embedder.embed([question])[0]
        best, best_score = None, 0.0
        for entry, emb in zip(KNOWLEDGE_BASE, self._kb_emb):
            kw = entry["keywords"]
            kw_frac = sum(1 for k in kw if k in q_tokens) / len(kw) if kw else 0.0
            cos = self.embedder.cosine(q_emb, emb)
            score = 1.0 if kw_frac == 1.0 else cos
            if score > best_score:
                best, best_score = entry, score
        if best is not None and best_score >= 0.6:
            return {
                "source": "curated", "source_label": "Curated knowledge base (offline RAG)",
                "entry_id": best["id"], "title": best["title"], "extract": best["extract"], "url": best["url"],
                "gold_answer": best["answer"], "accepted": best["accepted"], "gold_numbers": best["gold_numbers"],
                "gold_units": best["gold_units"], "false_premise": best["false_premise"],
                "match_score": round(float(best_score), 3),
            }
        return None

    # ----------------------------------------------------------- Wikipedia
    def _get_json(self, url: str):
        req = urllib.request.Request(url, headers={"User-Agent": "SE-EV-student-project/1.0"})
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            return json.loads(r.read().decode("utf-8"))

    def _from_wikipedia(self, question: str):
        try:
            q = urllib.parse.quote(re.sub(r"[?]", "", question))
            data = self._get_json(
                f"https://en.wikipedia.org/w/api.php?action=query&list=search&srsearch={q}&format=json&srlimit=1")
            hits = data.get("query", {}).get("search", [])
            if not hits:
                return None
            title = hits[0]["title"]
            summ = self._get_json(
                "https://en.wikipedia.org/api/rest_v1/page/summary/" + urllib.parse.quote(title.replace(" ", "_")))
            extract = summ.get("extract", "")
            if not extract:
                return None
            url = summ.get("content_urls", {}).get("desktop", {}).get("page", "")
            return {
                "source": "wikipedia", "source_label": "Wikipedia live retrieval", "entry_id": None,
                "title": summ.get("title", title), "extract": extract, "url": url,
                "gold_answer": None, "accepted": [], "gold_numbers": set(), "gold_units": set(),
                "false_premise": False, "match_score": 0.0,
            }
        except Exception:
            return None

    # ----------------------------------------------------------- live web (online mode)
    @staticmethod
    def _from_web(web_results):
        """Turn live web-search results into one evidence passage (lexical check only, like Wikipedia)."""
        if not web_results:
            return None
        top = web_results[:3]
        return {
            "source": "web", "source_label": "Live web search (" + ", ".join(sorted({r["source"] for r in top})) + ")",
            "entry_id": None, "title": top[0]["title"], "extract": " ".join(r["snippet"] for r in top),
            "url": top[0]["url"], "gold_answer": None, "accepted": [], "gold_numbers": set(), "gold_units": set(),
            "false_premise": False, "match_score": 0.0,
        }

    def retrieve(self, question: str, web_results=None):
        ev = self._from_kb(question)
        if ev is None and web_results:
            ev = self._from_web(web_results)
        if ev is None and self.use_wikipedia and web_results is None:
            ev = self._from_wikipedia(question)
        return ev
