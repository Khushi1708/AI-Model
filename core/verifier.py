"""Retrieval-based + rule-based verification and the combined SE-EV score."""
import re
from . import config
from .embedder import TextEmbedder
from .retriever import EvidenceRetriever
from .rules import run_rules
from .text_utils import (split_sentences, extract_entities, extract_numbers, rejects_premise)

HEDGE = re.compile(r"\b(not sure|don'?t know|do not know|unsure|cannot verify|no idea|not certain|i'?m not certain)\b", re.I)


def _word_set(text):
    return set(re.findall(r"[a-z0-9\.]+", (text or "").lower()))


def matches_accepted(claim: str, accepted):
    words = _word_set(claim) | extract_numbers(claim)
    low = (claim or "").lower()
    for a in accepted:
        if a in words or re.search(r"(?<![a-z0-9])" + re.escape(a) + r"(?![a-z0-9])", low):
            return True
    return False


def label_claim(claim: str, question: str, ev):
    """Return (label, reason) with label in {supported, contradicted, unverified}."""
    if ev is None:
        return "unverified", "No evidence passage could be retrieved."
    if HEDGE.search(claim):
        return "unverified", "The claim is non-committal, so it cannot be checked."
    if ev["false_premise"]:
        if rejects_premise(claim):
            return "supported", "The claim correctly rejects the false premise of the question."
        return "contradicted", "Evidence shows the question's premise is false, but the claim answers as if it were true."

    nums = extract_numbers(claim) - extract_numbers(question)
    ents = extract_entities(claim, question)

    if ev["source"] in ("wikipedia", "web"):
        key = {e for e in ents} | nums
        if not key:
            return "unverified", "No checkable entity or number in the claim."
        ev_words = _word_set(ev["extract"]) | extract_numbers(ev["extract"])
        found = {k for k in key if k in ev_words}
        if len(found) / len(key) >= 0.6:
            return "supported", f"{len(found)}/{len(key)} key facts of the claim appear in the retrieved passage."
        return "unverified", "Retrieved passage does not clearly confirm the claim (lexical check only, no NLI model)."

    if matches_accepted(claim, ev["accepted"]):
        gold_nums = ev["gold_numbers"]
        if nums and gold_nums and nums.isdisjoint(gold_nums):
            return "contradicted", f"The entity is right but the number(s) {sorted(nums)} conflict with the evidence {sorted(gold_nums)}."
        return "supported", "The claim matches the evidence."
    if ents or nums:
        return "contradicted", f"The claim asserts {sorted(ents | nums)} which does not match the evidence."
    return "unverified", "The claim contains no checkable entity or number."


class Verifier:
    def __init__(self, embedder: TextEmbedder, use_wikipedia: bool = True,
                 lam=config.LAMBDA_UNVERIFIED, alpha=config.ALPHA, beta=config.BETA, gamma=config.GAMMA,
                 tau_h=config.TAU_H):
        self.embedder = embedder
        self.retriever = EvidenceRetriever(embedder, use_wikipedia=use_wikipedia)
        self.lam, self.alpha, self.beta, self.gamma, self.tau_h = lam, alpha, beta, gamma, tau_h

    def verify(self, question: str, answer: str, se_norm: float, web_results=None):
        ev = self.retriever.retrieve(question, web_results=web_results)
        claims = split_sentences(answer) or [answer]
        results = []
        for c in claims:
            label, reason = label_claim(c, question, ev)
            results.append({"claim": c, "label": label, "reason": reason})
        n = len(results)
        n_con = sum(r["label"] == "contradicted" for r in results)
        n_unv = sum(r["label"] == "unverified" for r in results)
        n_sup = n - n_con - n_unv
        v_ret = (n_con + self.lam * n_unv) / n if n else 0.0
        v_rule, rules = run_rules(question, answer, ev)
        h = self.alpha * se_norm + self.beta * v_ret + self.gamma * v_rule
        is_h = h > self.tau_h

        if ev is None:
            status = "\u2753 Unverified \u2013 no evidence retrieved"
            source, title, extract, url, gold = "None (no evidence available)", "No evidence found", \
                "No relevant passage was found in the knowledge base, on Wikipedia or on the web.", "", None
            explanation = ("No evidence passage was retrieved, so only the semantic-entropy signal is available. "
                           "An unverified claim is not necessarily false.")
        else:
            if n_con:
                status = "\u274c Contradicted by retrieved evidence"
            elif n_unv:
                status = "\u2753 Unverified \u2013 evidence inconclusive"
            else:
                status = "\u2705 Supported by retrieved evidence"
            source, title, extract, url, gold = ev["source_label"], ev["title"], ev["extract"], ev["url"], ev["gold_answer"]
            fired = [r["name"] for r in rules if r["triggered"]]
            explanation = (f"{n_sup} supported, {n_con} contradicted, {n_unv} unverified of {n} claim(s). "
                           + (f"Rule checks fired: {', '.join(fired)}. " if fired else "No rule check fired. ")
                           + (results[0]["reason"] if n == 1 else ""))
        evidence_similarity = max(0.0, min(1.0, 1.0 - v_ret)) if ev is not None else 0.0

        return {
            "verification_source": source, "verification_status": status,
            "evidence_found": ev is not None, "evidence_title": title, "evidence_extract": extract,
            "evidence_url": url, "evidence_similarity": round(evidence_similarity, 4),
            "verified_answer": gold, "explanation": explanation, "claims": results,
            "v_retrieval": round(v_ret, 4), "v_rule": round(v_rule, 4), "rules": rules,
            "combined_score": round(h, 4), "combined_threshold": self.tau_h,
            "weights": {"alpha": self.alpha, "beta": self.beta, "gamma": self.gamma, "lambda": self.lam},
            "has_contradiction": n_con > 0, "is_hallucination": bool(is_h),
        }
