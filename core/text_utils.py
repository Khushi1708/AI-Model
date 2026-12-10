"""Small text helpers shared by clustering, verification and rule checks."""
import re

STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being", "of", "in", "on", "at", "to", "for",
    "by", "with", "and", "or", "it", "its", "this", "that", "these", "those", "as", "from", "has", "have",
    "had", "do", "does", "did", "who", "what", "which", "when", "where", "why", "how", "i", "you", "he",
    "she", "they", "we", "his", "her", "their", "our", "my", "your", "there", "so", "but", "not", "no",
    "yes", "also", "known", "called", "city", "country", "answer", "actually", "generally", "commonly",
}

# Capitalised words that are not named entities (sentence starters etc.)
NON_ENTITY_CAPS = {
    "the", "a", "an", "it", "its", "this", "that", "these", "those", "in", "on", "at", "as", "i", "im",
    "i'm", "he", "she", "they", "we", "there", "yes", "no", "to", "of", "by", "and", "but", "or", "so",
    "according", "actually", "generally", "commonly", "however", "sure", "unfortunately", "while", "although",
    "if", "when", "after", "before", "since", "based", "my", "you", "your", "his", "her", "their", "our",
    "currently", "today", "as of", "most", "many", "some", "one", "first", "second", "answer", "note",
    "please", "see", "well", "hmm", "maybe", "perhaps", "probably", "historically", "officially", "widely",
    "credited", "invented", "discovered", "city", "capital", "country", "world", "cup",
}

NEGATION_PATTERNS = [
    r"\bno one\b", r"\bnobody\b", r"\bnot\b", r"\bn't\b", r"\bnever\b", r"\bnone\b", r"\bhasn't\b",
    r"\bhas not\b", r"\bhave not\b", r"\bhaven't\b", r"\bdoes not\b", r"\bdid not\b", r"\bcannot\b",
    r"\bcan't\b", r"\bnothing\b", r"\bno country\b", r"\bno human\b",
]

PREMISE_REJECTION_PATTERNS = [
    r"\bno one has\b", r"\bnobody has\b", r"\bno country has\b", r"\bhas not (yet )?(happened|occurred|taken place)\b",
    r"\bhasn't (yet )?(happened|occurred|taken place)\b", r"\bnot (yet )?(happened|occurred|taken place)\b",
    r"\bno human\b", r"\bno winner\b", r"\bfalse premise\b", r"\bdoes not exist\b", r"\bdoesn't exist\b",
    r"\bnever (happened|occurred|been)\b", r"\bhas yet to\b", r"\bhave yet to\b", r"\bno such\b",
    r"\bin the future\b", r"\bis scheduled\b", r"\bwill be (held|played|hosted)\b", r"\bnot been (played|held)\b",
    r"\bno (person|astronaut|mission|crewed|one)\b.*\b(has|have|ever)\b", r"\bcannot (be )?(answer|determine|know)",
    r"\bimpossible to (know|say)\b", r"\bhasn't been (played|held)\b",
    r"\bfictional\b", r"\bmythical\b", r"\bnever existed\b", r"\bno (real |actual )?capital\b",
    r"\bnot (a )?real\b", r"\bno (real|such)\b", r"\bnot yet\b", r"\bhave not (yet )?landed\b",
]

_word_re = re.compile(r"[A-Za-z0-9][A-Za-z0-9'\-\.]*")


def normalize(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").strip())


def tokenize(text: str):
    """Lower-cased content tokens (stop-words removed, possessives stripped)."""
    toks = []
    for t in _word_re.findall((text or "").lower()):
        t = t.strip(".-'")
        if t.endswith("'s"):
            t = t[:-2]
        if t and t not in STOPWORDS:
            toks.append(t)
    return toks


def split_sentences(text: str):
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"'])", normalize(text))
    return [p.strip() for p in parts if p and p.strip()]


NUMBER_WORDS = {
    "two": "2", "three": "3", "four": "4", "five": "5", "six": "6", "seven": "7", "eight": "8",
    "nine": "9", "ten": "10", "eleven": "11", "twelve": "12", "thirteen": "13", "fourteen": "14",
    "fifteen": "15", "sixteen": "16", "seventeen": "17", "eighteen": "18", "nineteen": "19", "twenty": "20",
}


def extract_numbers(text: str):
    """Return numbers / years as normalised strings (commas removed, small number words -> digits)."""
    nums = set()
    for m in re.findall(r"\b\d[\d,]*(?:\.\d+)?\b", text or ""):
        nums.add(m.replace(",", "").rstrip("."))
    for w in re.findall(r"[a-z]+", (text or "").lower()):
        if w in NUMBER_WORDS:
            nums.add(NUMBER_WORDS[w])
    return nums


def extract_entities(text: str, exclude_text: str = ""):
    """Very light named-entity extractor: capitalised tokens that are not sentence furniture.

    Numbers are returned separately (see extract_numbers).  Tokens that already appear
    in *exclude_text* (normally the question) are dropped, because repeating the question
    does not carry any new answer content.
    """
    exclude = set(tokenize(exclude_text))
    ents = set()
    for m in re.finditer(r"\b[A-Z][A-Za-z\-]+(?:'s)?\b", text or ""):
        w = m.group(0)
        lw = w.lower()
        if lw.endswith("'s"):
            lw = lw[:-2]
        if lw in NON_ENTITY_CAPS or lw in STOPWORDS or lw in exclude:
            continue
        ents.add(lw)
    return ents


def has_negation(text: str) -> bool:
    t = (text or "").lower()
    return any(re.search(p, t) for p in NEGATION_PATTERNS)


def rejects_premise(text: str) -> bool:
    t = (text or "").lower()
    return any(re.search(p, t) for p in PREMISE_REJECTION_PATTERNS)
