"""Evaluation metrics implemented with numpy only (no sklearn needed)."""
import numpy as np


def auroc(y_true, scores):
    """Rank-based AUROC (Mann-Whitney U) with tie handling. Returns nan if only one class is present."""
    y = np.asarray(y_true, dtype=int)
    s = np.asarray(scores, dtype=float)
    pos, neg = s[y == 1], s[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty(len(s))
    sorted_s = s[order]
    i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and sorted_s[j + 1] == sorted_s[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    r_pos = ranks[y == 1].sum()
    return float((r_pos - len(pos) * (len(pos) + 1) / 2.0) / (len(pos) * len(neg)))


def classification_metrics(y_true, y_pred):
    y, p = np.asarray(y_true, dtype=int), np.asarray(y_pred, dtype=int)
    tp = int(((y == 1) & (p == 1)).sum()); fp = int(((y == 0) & (p == 1)).sum())
    fn = int(((y == 1) & (p == 0)).sum()); tn = int(((y == 0) & (p == 0)).sum())
    acc = (tp + tn) / max(len(y), 1)
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return {"accuracy": acc, "precision": prec, "recall": rec, "f1": f1, "tp": tp, "fp": fp, "fn": fn, "tn": tn}


def best_threshold(y_true, scores):
    """Pick the threshold that maximises F1 on a development set (ties -> higher accuracy)."""
    s = np.asarray(scores, dtype=float)
    cands = np.unique(np.concatenate([s, [s.min() - 1e-9, s.max() + 1e-9]]))
    best, best_key = cands[0], (-1, -1)
    for t in cands:
        m = classification_metrics(y_true, (s > t).astype(int))
        key = (m["f1"], m["accuracy"])
        if key > best_key:
            best, best_key = t, key
    return float(best)
