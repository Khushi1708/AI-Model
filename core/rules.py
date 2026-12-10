"""Rule-based verification (report: V_rule = sum(w_j * I_j) / sum(w_j)).

Rules only fire when the retrieved evidence gives them something to compare against;
rules that are not applicable are left out of both numerator and denominator.
"""
import re
from .text_utils import extract_entities, extract_numbers, has_negation, rejects_premise

UNIT_PATTERNS = {
    "c": r"\bcelsius\b|\u00b0\s?c\b|\bdegrees? c\b", "f": r"\bfahrenheit\b|\u00b0\s?f\b|\bdegrees? f\b",
    "m": r"\bmetres?\b|\bmeters?\b", "ft": r"\bfeet\b|\bft\b|\bfoot\b", "km": r"\bkilomet(re|er)s?\b|\bkm\b",
}


def _units(text: str):
    low = (text or "").lower()
    return {u for u, p in UNIT_PATTERNS.items() if re.search(p, low)}


def _years(nums):
    return {n for n in nums if re.fullmatch(r"(1[0-9]|20)\d\d", n)}


def run_rules(question: str, answer: str, evidence):
    """Return (V_rule, list of rule dicts)."""
    rules = []
    if evidence is None:
        return 0.0, rules

    ans_nums = extract_numbers(answer) - extract_numbers(question)
    gold_nums = set(evidence.get("gold_numbers") or [])
    ans_years, gold_years = _years(ans_nums), _years(gold_nums)
    ans_other, gold_other = ans_nums - ans_years, gold_nums - gold_years
    ents = extract_entities(answer, question)
    accepted = evidence.get("accepted") or []
    low = (answer or "").lower()
    matched = any(re.search(r"(?<![a-z0-9])" + re.escape(a) + r"(?![a-z0-9])", low) for a in accepted) or \
        any(a in ans_nums for a in accepted)

    def add(rid, name, weight, applicable, triggered, detail):
        if applicable:
            rules.append({"id": rid, "name": name, "weight": weight, "triggered": bool(triggered), "detail": detail})

    add("R1", "Date / year consistency", 3.0, bool(gold_years and ans_years), ans_years and ans_years.isdisjoint(gold_years),
        f"answer years {sorted(ans_years)} vs evidence years {sorted(gold_years)}")
    add("R2", "Numerical-value consistency", 3.0, bool(gold_other and ans_other), ans_other and ans_other.isdisjoint(gold_other),
        f"answer numbers {sorted(ans_other)} vs evidence numbers {sorted(gold_other)}")
    add("R3", "Named-entity match", 2.0, bool(accepted and ents), ents and not matched,
        f"answer entities {sorted(ents)} vs expected {accepted}")
    add("R4", "False-premise acceptance", 3.0, bool(evidence.get("false_premise")), not rejects_premise(answer),
        "question has a false/unanswerable premise; the answer should reject it")
    add("R5", "Negation / polarity", 1.5, bool(evidence.get("source") == "curated" and not evidence.get("false_premise")),
        has_negation(answer), "answer denies a fact that the evidence affirms")
    a_u, g_u = _units(answer), set(evidence.get("gold_units") or [])
    add("R6", "Unit consistency", 1.0, bool(a_u and g_u), a_u and a_u.isdisjoint(g_u),
        f"answer units {sorted(a_u)} vs evidence units {sorted(g_u)}")

    total = sum(r["weight"] for r in rules)
    fired = sum(r["weight"] for r in rules if r["triggered"])
    return (fired / total if total else 0.0), rules
