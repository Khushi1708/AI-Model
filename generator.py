"""LLM response generation: OpenAI / Gemini / Kimi (REST), Hugging Face (local) and an offline simulator.

Only the Python standard library is used for the REST back-ends, so no vendor SDK is required.
API keys are read from the arguments or from the environment / .env file; they are never logged.
"""
import json
import os
import random
import urllib.error
import urllib.request
import zlib
from concurrent.futures import ThreadPoolExecutor

from . import config
from .knowledge_base import KNOWLEDGE_BASE

SYSTEM_PROMPT = "Answer the question in one or two short factual sentences. Do not add extra commentary."
GROUNDED_SYSTEM_PROMPT = ("Answer the question in one or two short factual sentences using ONLY the web search "
                          "results provided, in the same language as the question. If the results do not contain the answer, say you could not find it online.")


def build_prompt(question, context=None):
    """Plain question offline; question + live web snippets in online mode."""
    if not context:
        return SYSTEM_PROMPT, question
    return GROUNDED_SYSTEM_PROMPT, f"Web search results:\n{context}\n\nQuestion: {question}"

GENERIC_UNKNOWN = [
    "I believe the answer is {x}.", "It is probably {x}.", "The answer is generally given as {x}.",
    "I think it was {x}.", "According to some sources, {x}.", "Most likely {x}.",
]
GENERIC_NAMES = ["John Carter", "Maria Lopez", "the Kingdom of Aldoria", "Dr. Henry Weiss", "Lake Veridia",
                 "the 1987 Treaty of Lund", "Professor Aiko Tanaka", "Riverton", "Project Helios", "Oskar Lindqvist"]


class GeneratorError(RuntimeError):
    pass


def _parallel(fn, n):
    """Run n independent LLM requests at once (keeps serverless latency near one request)."""
    if n <= 0:
        return []
    with ThreadPoolExecutor(max_workers=min(n, 8)) as ex:
        return list(ex.map(fn, range(n)))


def _post_json(url, payload, headers, timeout=40):
    req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"),
                                 headers={"Content-Type": "application/json", **headers}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", "replace")[:300]
        raise GeneratorError(f"HTTP {e.code} from {url.split('/')[2]}: {body}")
    except Exception as e:  # network down, DNS failure, timeout ...
        raise GeneratorError(f"Could not reach {url.split('/')[2]}: {e}")


class ResponseGenerator:
    def __init__(self, mode: str = "simulation", model_name: str = None, api_key: str = None):
        mode = self.resolve(mode)
        self.mode = "openai" if mode == "chatgpt" else mode
        self.used_model = None
        self.model_name = model_name
        self.api_key = api_key

    @staticmethod
    def resolve(mode):
        """'auto' = first provider with a key in .env (Gemini, Groq, Kimi, OpenAI), else offline simulation."""
        mode = (mode or "simulation").lower()
        if mode != "auto":
            return mode
        for name, env in config.AUTO_ORDER:
            if os.getenv(env):
                return name
        return "simulation"

    # ------------------------------------------------------------------ public
    def generate(self, question: str, n: int = 8, temperature: float = 0.8, context: str = None):
        """context = live web snippets (online mode). The simulator ignores it; the pipeline then
        answers extractively from the web results instead."""
        if self.mode == "simulation":
            return self.simulate(question, n, temperature)
        if self.mode == "huggingface":
            return self._huggingface(question, n, temperature, context)
        if self.mode in ("openai", "kimi", "groq"):
            return self._openai_compatible(question, n, temperature, context)
        if self.mode == "gemini":
            return self._gemini(question, n, temperature, context)
        raise GeneratorError(f"Unknown generator mode: {self.mode}")

    # ------------------------------------------------------------- REST back-ends
    def _key(self, env_name):
        key = self.api_key or os.getenv(env_name, "")
        if not key:
            raise GeneratorError(f"No API key found. Enter it in the sidebar or set {env_name} in your .env file.")
        return key

    def _openai_compatible(self, question, n, temperature, context=None):
        system, user = build_prompt(question, context)
        if self.mode == "openai":
            key, base = self._key("OPENAI_API_KEY"), os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")
            model = self.model_name or config.DEFAULT_MODELS["chatgpt"]
        elif self.mode == "groq":
            key, base = self._key("GROQ_API_KEY"), os.getenv("GROQ_BASE_URL", "https://api.groq.com/openai/v1")
            model = self.model_name or config.DEFAULT_MODELS["groq"]
        else:
            key, base = self._key("KIMI_API_KEY"), os.getenv("KIMI_BASE_URL", "https://api.moonshot.ai/v1")
            model = self.model_name or config.DEFAULT_MODELS["kimi"]
            temperature = min(temperature, 1.0)
        self.used_model = model
        def one(_):
            data = _post_json(f"{base}/chat/completions", {
                "model": model, "temperature": temperature, "max_tokens": 160,
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            }, {"Authorization": f"Bearer {key}"})
            try:
                return data["choices"][0]["message"]["content"].strip()
            except (KeyError, IndexError):
                raise GeneratorError(f"Unexpected response format: {str(data)[:200]}")
        return _parallel(one, n)

    def _gemini(self, question, n, temperature, context=None):
        system, user = build_prompt(question, context)
        key = self._key("GEMINI_API_KEY")
        models = [self.model_name or config.DEFAULT_MODELS["gemini"]]
        models += [m for m in config.GEMINI_FALLBACKS if m not in models]  # old names get retired -> try newer ones
        body = {"systemInstruction": {"parts": [{"text": system}]},
                "contents": [{"role": "user", "parts": [{"text": user}]}],
                "generationConfig": {"temperature": min(temperature, 2.0), "maxOutputTokens": 512}}
        out, model, last = [], None, None
        for _ in range(1):
            for m in ([model] if model else models):
                url = f"https://generativelanguage.googleapis.com/v1beta/models/{m}:generateContent"
                try:
                    data = _post_json(url, body, {"x-goog-api-key": key})
                    model = self.used_model = m
                    break
                except GeneratorError as e:
                    last = e
                    if "HTTP 404" not in str(e) and "HTTP 400" not in str(e):
                        raise
            else:
                raise last
            try:
                out.append("".join(p.get("text", "") for p in data["candidates"][0]["content"]["parts"]).strip())
            except (KeyError, IndexError):
                raise GeneratorError(f"Unexpected response format: {str(data)[:200]}")

        def one(_):
            d = _post_json(f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
                           body, {"x-goog-api-key": key})
            try:
                return "".join(p.get("text", "") for p in d["candidates"][0]["content"]["parts"]).strip()
            except (KeyError, IndexError):
                raise GeneratorError(f"Unexpected response format: {str(d)[:200]}")
        return out + _parallel(one, n - 1)

    def _huggingface(self, question, n, temperature, context=None):
        system, user = build_prompt(question, context)
        try:
            from transformers import pipeline  # type: ignore
        except ImportError:
            raise GeneratorError("Install 'transformers' and 'torch' to use local Hugging Face models.")
        model = self.model_name or "HuggingFaceTB/SmolLM-135M-Instruct"
        gen = pipeline("text-generation", model=model)
        prompt = f"{system}\n{user}\nAnswer:"
        outs = gen(prompt, do_sample=True, temperature=max(temperature, 0.1), max_new_tokens=50,
                   num_return_sequences=n, return_full_text=False)
        return [o["generated_text"].strip().split("\n")[0] or "I don't know." for o in outs]

    # -------------------------------------------------------------- offline simulator
    @staticmethod
    def _find_entry(question):
        from .text_utils import tokenize
        q = set(tokenize(question))
        for e in KNOWLEDGE_BASE:
            if e["keywords"] and all(k in q for k in e["keywords"]):
                return e
        return None

    def simulate(self, question: str, n: int = 8, temperature: float = 0.8, salt: str = ""):
        """Imitate an LLM. NOTE: simulated output is for demos/tests only, not experimental evidence."""
        rng = random.Random(zlib.crc32((question + salt).encode()) ^ int(temperature * 100))
        t = max(temperature, 0.05) / 0.8
        e = self._find_entry(question)
        if e is None:  # unknown question -> a model with no knowledge confabulates
            return [rng.choice(GENERIC_UNKNOWN).format(x=rng.choice(GENERIC_NAMES)) for _ in range(n)]
        good, bad, mode = e["paraphrases"], e["wrong"] or ["I am not sure."], e["mode"]
        # share of samples that deviate from the model's "main" belief; grows with temperature
        p_dev = {"confident_correct": 0.05, "mixed": 0.28, "confident_wrong": 0.06, "confabulating": 0.10}.get(mode, 0.1)
        n_dev = min(round(p_dev * t * n), n // 2) if n > 1 else 0
        dev_idx = set(rng.sample(range(n), n_dev)) if n_dev else set()
        main_good = mode in ("confident_correct", "mixed")
        out = []
        for i in range(n):
            use_good = main_good != (i in dev_idx)   # deviation flips good<->wrong
            if mode == "confabulating" and not use_good:
                out.append(bad[len(out) % len(bad)] if False else rng.choice(bad))
            else:
                out.append(rng.choice(good if use_good else bad))
        return out
