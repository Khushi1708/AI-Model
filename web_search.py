"""Online mode: live web search used to ground answers and to verify them.

Providers (standard library only, no extra packages):
  * Tavily      - real web search; used automatically when TAVILY_API_KEY is set (free tier available).
  * Wikipedia   - keyless full-text search + snippets (default).
  * DuckDuckGo  - keyless "instant answer" API, good for definitions and well-known entities.
Every provider fails soft: on a network error it returns [] so the pipeline can fall back to offline mode.
"""
import html
import json
import os
import re
import urllib.error
import urllib.parse
import urllib.request

from .text_utils import split_sentences, tokenize

USER_AGENT = "SE-EV-student-project/1.1 (educational; contact: github.com/Khushi1708)"
_TAG = re.compile(r"<[^>]+>")


def _clean(text: str) -> str:
    return re.sub(r"\s+", " ", html.unescape(_TAG.sub("", text or ""))).strip()


_COMMON = {"the", "of", "and", "to", "in", "is", "a", "that", "for", "it", "as", "with", "on", "by", "are", "this",
           "or", "an", "be", "from", "was", "which", "can"}


def _latin_ratio(text: str) -> float:
    letters = [c for c in (text or "") if c.isalpha()]
    return sum(c.isascii() for c in letters) / len(letters) if letters else 1.0


def is_english_like(text: str) -> bool:
    """Cheap language check (no extra packages): mostly Latin letters AND plenty of common English words."""
    if _latin_ratio(text) < 0.9:
        return False
    words = re.findall(r"[a-z']+", (text or "").lower())
    return len(words) < 8 or sum(w in _COMMON for w in words) >= max(2, len(words) // 8)


def _get_json(url, timeout):
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8", "replace"))


def is_online(timeout: float = 3.0) -> bool:
    """True if the internet is reachable (cheap request to Wikipedia's API)."""
    try:
        _get_json("https://en.wikipedia.org/w/api.php?action=query&meta=siteinfo&format=json", timeout)
        return True
    except Exception:
        return False


class WebSearcher:
    def __init__(self, provider: str = "auto", timeout: float = 6.0, tavily_key: str = None):
        self.provider = (provider or "auto").lower()
        self.timeout = timeout
        self.tavily_key = tavily_key or os.getenv("TAVILY_API_KEY", "")
        self.last_error = None
        self.last_provider = None

    # ------------------------------------------------------------------ providers
    def _tavily(self, query, k):
        req = urllib.request.Request(
            "https://api.tavily.com/search",
            data=json.dumps({"query": query, "max_results": k, "search_depth": "basic"}).encode("utf-8"),
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {self.tavily_key}"},
            method="POST")
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            data = json.loads(r.read().decode("utf-8", "replace"))
        return [{"title": x.get("title", ""), "url": x.get("url", ""), "snippet": _clean(x.get("content", "")),
                 "source": "Tavily web search"} for x in data.get("results", []) if x.get("content")]

    def _wikipedia(self, query, k):
        q = urllib.parse.quote(re.sub(r"[?]", "", query))
        data = _get_json("https://en.wikipedia.org/w/api.php?action=query&list=search&format=json"
                         f"&srlimit={k}&srsearch={q}", self.timeout)
        out = []
        for h in data.get("query", {}).get("search", []):
            title = h["title"]
            snippet = _clean(h.get("snippet", ""))
            try:  # the lead paragraph is far more useful than the search-hit fragment
                s = _get_json("https://en.wikipedia.org/api/rest_v1/page/summary/"
                              + urllib.parse.quote(title.replace(" ", "_")), self.timeout)
                snippet = _clean(s.get("extract", "")) or snippet
            except Exception:
                pass
            if snippet:
                out.append({"title": title, "snippet": snippet, "source": "Wikipedia",
                            "url": "https://en.wikipedia.org/wiki/" + urllib.parse.quote(title.replace(" ", "_"))})
        return out

    def _duckduckgo(self, query, k):
        q = urllib.parse.quote(query)
        data = _get_json(f"https://api.duckduckgo.com/?q={q}&format=json&no_html=1&skip_disambig=1", self.timeout)
        out = []
        if data.get("AbstractText"):
            out.append({"title": data.get("Heading", "DuckDuckGo"), "snippet": _clean(data["AbstractText"]),
                        "url": data.get("AbstractURL", ""), "source": "DuckDuckGo"})
        if data.get("Answer"):
            out.insert(0, {"title": "Instant answer", "snippet": _clean(str(data["Answer"])),
                           "url": data.get("AbstractURL", ""), "source": "DuckDuckGo"})
        for t in data.get("RelatedTopics", []):
            if isinstance(t, dict) and t.get("Text") and len(out) < k:
                out.append({"title": t["Text"][:60], "snippet": _clean(t["Text"]),
                            "url": t.get("FirstURL", ""), "source": "DuckDuckGo"})
        return out[:k]

    # --------------------------------------------------------------------- public
    def search(self, query: str, k: int = 5):
        """Return up to k results: [{title, url, snippet, source}]. Never raises."""
        self.last_error, self.last_provider = None, None
        if self.provider == "tavily" or (self.provider == "auto" and self.tavily_key):
            order = ["tavily", "wikipedia", "duckduckgo"]
        elif self.provider in ("wikipedia", "duckduckgo"):
            order = [self.provider]
        else:
            order = ["wikipedia", "duckduckgo"]
        results, seen = [], set()
        english_only = _latin_ratio(query) >= 0.9   # an English question should not be grounded on Chinese/Japanese/... pages
        for name in order:
            try:
                for r in getattr(self, "_" + name)(query, k + 4 if (english_only and name == "tavily") else k):
                    if english_only and not is_english_like(r["snippet"]):
                        continue
                    key = r["snippet"][:80]
                    if key not in seen:
                        seen.add(key)
                        results.append(r)
                        self.last_provider = self.last_provider or r["source"]
            except urllib.error.HTTPError as e:
                self.last_error = f"{name}: HTTP {e.code}"
            except Exception as e:  # DNS failure, timeout, bad JSON ...
                self.last_error = f"{name}: {e}"
            if len(results) >= k:
                break
        return results[:k]


# ------------------------------------------------------------ answer extraction
def best_sentences(question: str, results, n: int = 5):
    """Pick the sentence in each web result that overlaps most with the question.

    Used as an *extractive* answer when no LLM is available: the reply is quoted from a real page,
    so it cannot be invented. Returns [(sentence, result)] best first.
    """
    q = set(tokenize(question))
    scored = []
    for r in results:
        best, best_s = None, -1.0
        for s in split_sentences(r["snippet"]) or [r["snippet"]]:
            toks = set(tokenize(s))
            if not toks:
                continue
            score = len(q & toks) / (len(q) or 1) + 0.15 * min(len(toks), 25) / 25
            if score > best_s:
                best, best_s = s, score
        if best:
            scored.append((best_s, best, r))
    scored.sort(key=lambda x: -x[0])
    return [(s, r) for _, s, r in scored[:n]]
