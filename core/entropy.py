"""Discrete semantic entropy (Farquhar et al.) over cluster probabilities."""
import math


def semantic_entropy(cluster_probabilities: dict, n_samples: int, suspect_threshold: float = 0.5) -> dict:
    """SE = -sum p_k ln p_k ;  SE_norm = SE / ln(N) ;  confidence = (1 - SE_norm) * 100."""
    raw = 0.0
    for p in cluster_probabilities.values():
        if p > 0:
            raw -= p * math.log(p)
    max_e = math.log(n_samples) if n_samples > 1 else 0.0
    norm = raw / max_e if max_e > 0 else 0.0
    norm = min(max(norm, 0.0), 1.0)
    conf = round((1 - norm) * 100, 1)
    if norm < 0.25:
        level = "Low"
    elif norm < 0.55:
        level = "Medium"
    else:
        level = "High"
    suspect = norm > suspect_threshold
    return {
        "raw_entropy": round(raw, 4),
        "max_possible_entropy": round(max_e, 4),
        "normalized_entropy": round(norm, 4),
        "confidence_score": conf,
        "uncertainty_level": level,
        "is_hallucination_suspect": bool(suspect),
        "risk_status": "High risk of confabulation (answers disagree in meaning)" if suspect
        else "Low risk of confabulation (answers agree in meaning)",
        "threshold": suspect_threshold,
    }
