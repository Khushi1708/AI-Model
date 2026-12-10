"""7-step pipeline:
1 question -> 2 sample answers -> 3 embeddings -> 4 clustering -> 5 semantic entropy
-> 6 verification (retrieval + rules) -> 7 final report.
"""
import os
import re
from collections import Counter

from . import config
from .clustering import SemanticClusterer
from .embedder import TextEmbedder
from .entropy import semantic_entropy
from .generator import ResponseGenerator, GeneratorError
from .clustering import NUMERIC_Q
from .text_utils import extract_entities, extract_numbers
from .verifier import Verifier
from .web_search import WebSearcher, best_sentences

try:  # optional .env support
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

MODEL_LABELS = {"chatgpt": "openai", "gemini": "gemini", "kimi": "kimi"}
PRETTY = {"openai": "ChatGPT", "gemini": "Gemini", "kimi": "Kimi", "groq": "Groq", "huggingface": "Hugging Face", "simulation": "Offline demo"}


class SemanticEntropyPipeline:
    def __init__(self, generator_mode="simulation", model_name=None, api_key=None, similarity_threshold=0.75,
                 use_wikipedia=True, prefer_neural_embedder=True, online_mode=False, web_provider="auto", compare_models=True):
        self.compare_models = compare_models
        generator_mode = ResponseGenerator.resolve(generator_mode)
        self.online_mode = online_mode
        self.searcher = WebSearcher(web_provider)
        self.generator_mode = generator_mode
        self.model_name = model_name
        self.api_key = api_key
        self.embedder = TextEmbedder(prefer_neural=prefer_neural_embedder)
        if self.embedder.model is None:   # hashing embedder scores real paraphrases ~0.3-0.6, not 0.75+
            similarity_threshold = min(similarity_threshold, 0.5)
        self.clusterer = SemanticClusterer(self.embedder, similarity_threshold)
        self.verifier = Verifier(self.embedder, use_wikipedia=use_wikipedia)
        self.generator = ResponseGenerator(generator_mode, model_name, api_key)

    # ------------------------------------------------------------ helpers
    @staticmethod
    def _dominant(responses, question):
        """Most common answer by (entities, numbers) signature; shortest representative wins."""
        sig = lambda r: (frozenset(extract_entities(r, question)), frozenset(extract_numbers(r) - extract_numbers(question)))
        groups = Counter(sig(r) for r in responses)
        top = groups.most_common(1)[0][0]
        return sorted([r for r in responses if sig(r) == top], key=len)[0]

    def _web_consensus(self, question, pairs):
        """Extractive mode: each sample is a sentence from a *different* web page, so the sentences are
        never worded alike and plain clustering would put every one in its own cluster (entropy 1.0 -> 0%).
        Instead group the sources by the key fact they state (a name / number the question did not contain);
        sources that state the top fact form one cluster, the rest stay separate."""
        numeric_q = bool(NUMERIC_Q.search(question))
        facts = []
        for sent, _ in pairs:
            f = set(extract_entities(sent, question))
            if numeric_q:
                f |= extract_numbers(sent) - extract_numbers(question)
            facts.append(f)
        count = Counter(x for f in facts for x in f)
        if not count:
            return None
        top, support = max(count.items(), key=lambda kv: (kv[1], -len(kv[0])))
        if support < 2 and len(pairs) > 1:   # no two sources agree on anything
            return None
        members = [i for i, f in enumerate(facts) if top in f]
        rest = [i for i in range(len(pairs)) if i not in members]
        return [members] + [[i] for i in rest]

    def _all_models(self, question, temperature, context=None):
        out = {}
        for name in ("chatgpt", "gemini", "kimi"):
            default_model = config.DEFAULT_MODELS[name]
            if self.generator_mode == "simulation":
                resp = self.generator.simulate(question, 5, temperature, salt=name)
                out[name] = {"model": default_model + " (simulated)", "dominant": self._dominant(resp, question)}
                continue
            env = config.ENV_KEYS[name]
            selected = (MODEL_LABELS[name] == self.generator_mode)
            key = self.api_key if selected else os.getenv(env, "")
            if not key and not os.getenv(env):
                out[name] = {"model": default_model, "dominant": f"(No API key configured \u2013 set {env} to compare this model.)"}
                continue
            try:
                gen = ResponseGenerator(MODEL_LABELS[name], self.model_name if selected else default_model, key or None)
                out[name] = {"model": self.model_name if selected and self.model_name else default_model,
                             "dominant": gen.generate(question, 1, 0.2, context=context)[0]}
            except GeneratorError as e:
                out[name] = {"model": default_model, "dominant": f"(Error: {e})"}
        return out

    # --------------------------------------------------------------- run
    def run(self, question, n_samples=8, temperature=0.8, custom_samples=None):
        warnings = []
        # Step 1b - online mode: search the live web for this question
        web, context = [], None
        online = {"enabled": bool(self.online_mode), "used": False, "sources": [], "provider": None,
                  "answer_mode": "offline"}
        if self.online_mode:
            web = self.searcher.search(question, k=5)
            if web:
                context = "\n".join(f"[{i + 1}] {r['title']}: {r['snippet']}" for i, r in enumerate(web))
                online.update(used=True, sources=web, provider=self.searcher.last_provider)
            else:
                warnings.append("Online mode is on, but no web results could be fetched"
                                + (f" ({self.searcher.last_error})" if self.searcher.last_error else "")
                                + ". Check your internet connection. Continuing in offline mode.")

        # Step 2 - sample answers
        def extractive():
            pairs = best_sentences(question, web, n=n_samples)
            online["answer_mode"] = "extractive"
            warnings.append("No LLM answer was available, so the reply was extracted word-for-word from live web "
                            "results. Here the entropy measures agreement between web sources, not model sampling.")
            return [s for s, _ in pairs]

        if custom_samples:
            responses = list(custom_samples)
        elif web and self.generator_mode == "simulation":
            responses = extractive()
        else:
            try:
                responses = self.generator.generate(question, n_samples, temperature, context=context)
                if web:
                    online["answer_mode"] = "llm_grounded"
            except GeneratorError as e:
                if web:
                    warnings.append(f"Live generation failed ({e}).")
                    responses = extractive()
                else:
                    warnings.append(f"Live generation failed ({e}). Fell back to the offline simulator.")
                    responses = ResponseGenerator("simulation").simulate(question, n_samples, temperature)
        responses = [r for r in responses if r and r.strip()]   # an empty reply is not an answer
        if not responses:
            warnings.append("The model returned empty answers. Fell back to the offline simulator.")
            responses = ResponseGenerator("simulation").simulate(question, n_samples, temperature)
        n = len(responses)
        if n < 2:
            warnings.append("Fewer than 2 samples: semantic entropy is not meaningful.")

        # Steps 3-4 - embeddings + clustering
        clustering = self.clusterer.cluster(responses, question)
        if online["answer_mode"] == "extractive" and n >= 2:
            groups = self._web_consensus(question, [(r, None) for r in responses])
            if groups:
                members = {i: g for i, g in enumerate(groups)}
                sim = clustering["similarity_matrix"]
                clustering.update(
                    clusters=members,
                    cluster_probabilities={c: len(g) / n for c, g in members.items()},
                    cluster_representatives={c: responses[g[0]] for c, g in members.items()},   # best-ranked source first
                    cluster_labels=[next(c for c, g in members.items() if i in g) for i in range(n)])
        # Step 5 - semantic entropy
        entropy = semantic_entropy(clustering["cluster_probabilities"], n, config.SE_SUSPECT_THRESHOLD)

        # Step 6 - verification of the dominant answer
        probs = clustering["cluster_probabilities"]
        top_cid = max(probs, key=lambda c: (probs[c], -c))
        answer = clustering["cluster_representatives"][top_cid]
        verification = self.verifier.verify(question, answer, entropy["normalized_entropy"], web_results=web or None)

        # Step 7 - final report
        ent_flag, ver_flag = entropy["is_hallucination_suspect"], verification["is_hallucination"]
        if verification["has_contradiction"]:
            status = "\u26a0 Hallucination Detected \u2013 answer contradicts retrieved evidence"
        elif ent_flag or ver_flag:
            status = "\u26a0 Hallucination Risk \u2013 sampled answers disagree in meaning (high semantic entropy)"
        elif not verification["evidence_found"] or verification["claims"][0]["label"] == "unverified":
            status = "\u25d0 Consistent but Unverified"
        else:
            status = "\u2713 Verified Factual"
        overall = {
            "answer": answer, "confidence": f"{entropy['confidence_score']}%",
            "semantic_entropy": f"{entropy['raw_entropy']} (normalized {entropy['normalized_entropy']})",
            "status": status,
            "verified_answer": verification["verified_answer"] or "N/A (no verified evidence available)",
            "baseline_flag_se_only": bool(ent_flag), "sev_flag_combined": bool(ver_flag or ent_flag),
        }
        return {
            "question": question, "responses": responses, "n_samples": n, "clustering": clustering,
            "entropy": entropy, "verification": verification, "overall_status": overall,
            "all_models": self._all_models(question, temperature, context) if self.compare_models else {}, "warnings": warnings, "online": online,
            "backend": {"mode": PRETTY.get(self.generator.mode, self.generator.mode),
                        "model": self.generator.used_model or self.model_name or config.DEFAULT_MODELS.get({"openai": "chatgpt"}.get(self.generator.mode, self.generator.mode))},
            "embedding_backend": clustering["embedding_backend"],
        }
